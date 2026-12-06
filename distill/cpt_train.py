"""Continued pretraining of K2-Horizon on the zh-TW mix from distill/cpt_prep.py.

Full fine-tune, fp32 master weights under bf16 autocast, DDP on both GPUs. Each source is a uint16 token
stream; blocks of --seq tokens are drawn from the sources in proportion to their size, and the last
--val-blocks blocks of every source are held out to watch both zh-TW gain and English forgetting.
    python3 -m torch.distributed.run --nproc_per_node 2 distill/cpt_train.py \
        --base runs/base/k2-llama --data ~/data_cpt/bin --out runs/cpt/k2-zhtw
"""
import argparse, glob, math, os, random, time
import numpy as np
import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seq", type=int, default=4096)
ap.add_argument("--micro", type=int, default=2, help="blocks per GPU per micro-step")
ap.add_argument("--accum", type=int, default=32)
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--min-lr-ratio", type=float, default=0.1)
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--val-blocks", type=int, default=24)
ap.add_argument("--eval-every", type=int, default=100)
ap.add_argument("--save-every", type=int, default=250)
ap.add_argument("--train", default="all", choices=["all", "embed"],
                help="embed: only the input embeddings and lm_head (stage 1 after a vocabulary extension)")
a = ap.parse_args()

world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
if world > 1:
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
torch.manual_seed(0)

src = {os.path.basename(f).split(".")[0]: np.memmap(f, dtype=np.uint32 if f.endswith(".u32") else np.uint16, mode="r")
       for f in sorted(glob.glob(f"{a.data}/*.bin") + glob.glob(f"{a.data}/*.u32"))}
blocks, val = [], {}
for name, arr in src.items():
    n = len(arr) // a.seq
    val[name] = [(name, i) for i in range(n - a.val_blocks, n)]
    blocks += [(name, i) for i in range(n - a.val_blocks)]
random.Random(0).shuffle(blocks)
blocks = blocks[:int(len(blocks) * a.epochs)] if a.epochs <= 1 else blocks * int(a.epochs)
per_step = a.micro * a.accum * world
steps = len(blocks) // per_step
if rank == 0:
    print({k: f"{len(v) / 1e6:.1f}M" for k, v in src.items()}, f"blocks {len(blocks)} steps {steps} "
          f"tokens/step {per_step * a.seq}", flush=True)


def batch(items):
    x = np.stack([src[n][i * a.seq:(i + 1) * a.seq] for n, i in items]).astype(np.int64)
    return torch.from_numpy(x).cuda()


model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32, attn_implementation="sdpa").cuda()
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
if a.train == "embed":
    for n, p in model.named_parameters():
        p.requires_grad = "embed_tokens" in n or "lm_head" in n
ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[torch.cuda.current_device()]) if world > 1 else model
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
warm = max(10, steps // 50)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
    a.min_lr_ratio + (1 - a.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))


def loss_on(x):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return ddp(input_ids=x, labels=x).loss


def evaluate():
    model.eval()
    out = {}
    with torch.no_grad():
        for name, items in val.items():
            t = torch.zeros(2, device="cuda", dtype=torch.float64)
            for it in items[rank::world]:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    t[0] += model(input_ids=batch([it]), labels=batch([it])).loss.item()
                t[1] += 1
            if world > 1:
                dist.all_reduce(t)
            out[name] = round((t[0] / t[1]).item(), 4)
    model.train()
    return out


def save(tag):
    if rank == 0:
        d = os.path.join(a.out, tag)
        model.save_pretrained(d)
        AutoTokenizer.from_pretrained(a.base).save_pretrained(d)


if rank == 0:
    print("step 0 val", evaluate(), flush=True)
else:
    evaluate()
model.train()
t0 = time.time()
for step in range(steps):
    chunk = blocks[step * per_step:(step + 1) * per_step][rank::world]
    run = 0.0
    for m in range(a.accum):
        x = batch(chunk[m * a.micro:(m + 1) * a.micro])
        sync = m == a.accum - 1 or world == 1
        ctx = ddp.no_sync() if (world > 1 and not sync) else torch.enable_grad()
        with ctx:
            l = loss_on(x) / a.accum
            l.backward()
        run += l.item()
    gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    if rank == 0 and (step + 1) % 5 == 0:
        el = time.time() - t0
        print(f"step {step + 1}/{steps} loss {run:.4f} gn {gn:.2f} lr {sched.get_last_lr()[0]:.2e} "
              f"tok/s {(step + 1) * per_step * a.seq / el:.0f} eta {el / (step + 1) * (steps - step - 1) / 3600:.1f}h", flush=True)
    if (step + 1) % a.eval_every == 0:
        v = evaluate()
        if rank == 0:
            print(f"step {step + 1} val", v, flush=True)
    if (step + 1) % a.save_every == 0:
        save(f"step{step + 1}")
v = evaluate()
if rank == 0:
    print("final val", v, flush=True)
save("final")
if world > 1:
    dist.destroy_process_group()
