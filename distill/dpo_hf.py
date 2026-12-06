"""DPO (RPO + label smoothing) with peft LoRA on a large HF model split across GPUs (device_map="auto", one process).
2026-11-02 for Gemma-4-26B-A4B (BF16 ~52 GB does not fit one 32 GB GPU, so no data parallel): the reference is the
base model (adapter disabled), so no second copy is kept. Rows: distill/edit_plan_dpo_pairs.py output
{"session", "prompt", "chosen", "rejected", "weight"}. Loss as distill/sft_mobile_qat.py --dpo.
"""
import argparse, json, math, os, random, sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from distill.lfm3_sft import heldout_sessions  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--rows", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--rank", type=int, default=16); ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--beta", type=float, default=0.1); ap.add_argument("--nll", type=float, default=0.2)
    ap.add_argument("--label-smooth", type=float, default=0.1); ap.add_argument("--val-sessions", type=int, default=4)
    ap.add_argument("--targets", default=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj)$")
    ap.add_argument("--max-mem", default="25500MiB", help="per-GPU weight budget for device_map")
    ap.add_argument("--lfm3", action="store_true", help="LFM3 chat template (reply + <|im_end|>), trust_remote_code")
    ap.add_argument("--unsloth", action="store_true", help="Unsloth 4-bit QLoRA, attention-only LoRA, one GPU per rank (torchrun)")
    ap.add_argument("--max-mem0", default="23500MiB", help="GPU0 budget (also holds embeddings and activations)")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
    from peft import LoraConfig, get_peft_model
    random.seed(0); torch.manual_seed(0)
    rows = [json.loads(l) for l in open(a.rows)]
    bad = heldout_sessions(os.path.join(os.path.dirname(__file__), ".."))
    assert not {r["session"] for r in rows} & bad, "held-out session in DPO rows"
    tok = AutoTokenizer.from_pretrained(a.base, trust_remote_code=a.lfm3)

    def enc(r, reply):   # Gemma-4: generation prompt (with the empty thought channel llama-server sends) + reply + <turn|>
        p = tok(tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=False),
                add_special_tokens=False)["input_ids"]
        c = tok(reply + ("<|im_end|>" if a.lfm3 else "<turn|>"), add_special_tokens=False)["input_ids"]
        return p + c, [-100] * len(p) + c
    sessions = sorted({r["session"] for r in rows})
    val_s = set(random.Random(0).sample(sessions, min(a.val_sessions, max(1, len(sessions) // 4))))
    data = [(r["session"], (*enc(r, r["chosen"]), *enc(r, r["rejected"]), r.get("weight", 1.0))) for r in rows]
    train = [x for s, x in data if s not in val_s]; val = [x for s, x in data if s in val_s]
    W = int(os.environ.get("WORLD_SIZE", 1)); RK = int(os.environ.get("RANK", 0))
    if a.unsloth:
        import torch.distributed as dist
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        if W > 1:
            dist.init_process_group("nccl")
        from unsloth import FastModel
        model, _ = FastModel.from_pretrained(a.base, max_seq_length=8192, load_in_4bit=True, full_finetuning=False,
                                             device_map={"": torch.cuda.current_device()})
        model = FastModel.get_peft_model(model, finetune_vision_layers=False, finetune_language_layers=True,
                                         finetune_attention_modules=True, finetune_mlp_modules=False, r=a.rank,
                                         lora_alpha=2 * a.rank, lora_dropout=0, bias="none", random_state=0,
                                         use_gradient_checkpointing="unsloth")
        main_dp(a, model, train, val, W, RK)
        return
    n = torch.cuda.device_count()
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, device_map="auto", trust_remote_code=a.lfm3,
                                                 max_memory={i: (a.max_mem0 if i == 0 else a.max_mem) for i in range(n)})
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, target_modules="all-linear" if a.targets == "all-linear" else a.targets, lora_dropout=0.0))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"train pairs {len(train)}, val {len(val)}, trainable {sum(p.numel() for p in params) / 1e6:.1f} M", flush=True)
    dev = model.get_input_embeddings().weight.device

    def logp(ids, labels):
        x = torch.tensor([ids], device=dev); y = torch.tensor([labels], device=dev)
        k = len(ids) - labels.index(next(v for v in labels if v != -100)) + 1   # completion is the suffix: logits only there
        lg = model(input_ids=x, logits_to_keep=k).logits[0, :-1].float(); t = y[0, -k + 1:]
        m = t != -100
        return -F.cross_entropy(lg[m], t[m], reduction="sum"), int(m.sum())

    with torch.no_grad(), model.disable_adapter():
        model.eval()
        ref = {id(x): (logp(x[0], x[1])[0].item(), logp(x[2], x[3])[0].item()) for x in train + val}
    model.train()

    def terms(x):
        pc, kc = logp(x[0], x[1]); pr, _ = logp(x[2], x[3])
        mg = (pc - ref[id(x)][0]) - (pr - ref[id(x)][1]); ls = F.logsigmoid
        loss = -((1 - a.label_smooth) * ls(a.beta * mg) + a.label_smooth * ls(-a.beta * mg)) * x[4] + a.nll * (-pc) / max(1, kc)
        return loss, mg

    def evaluate():
        model.eval(); m = acc = 0.0
        with torch.no_grad():
            for x in val:
                g = terms(x)[1].item(); m += g; acc += g > 0
        model.train()
        print(f"  val margin {m / max(1, len(val)):.3f} acc {acc / max(1, len(val)):.3f}", flush=True)

    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps = math.ceil(len(train) / a.accum) * a.epochs
    sched = get_cosine_schedule_with_warmup(opt, max(1, steps // 10), steps)
    evaluate(); step = 0
    for ep in range(a.epochs):
        random.shuffle(train)
        for b in range(0, len(train), a.accum):
            run = 0.0
            for x in train[b:b + a.accum]:
                loss, _ = terms(x); (loss / a.accum).backward(); run += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(); step += 1
            print(f"ep {ep} step {step}/{steps} loss {run / len(train[b:b + a.accum]):.4f}", flush=True)
        evaluate()
    model.save_pretrained(a.out); print("saved", a.out)


def main_dp(a, model, train, val, W, RK):
    """Unsloth path: each rank holds a full 4-bit copy, takes pairs [RK::W], gradients all-reduced."""
    import torch.distributed as dist
    params = [p for p in model.parameters() if p.requires_grad]
    dev = torch.device("cuda", torch.cuda.current_device())

    def logp(ids, labels):
        k = len(ids) - labels.index(next(v for v in labels if v != -100)) + 1
        x = torch.tensor([ids], device=dev); t = torch.tensor(labels[-k + 1:], device=dev)
        lg = model(input_ids=x, logits_to_keep=k).logits[0, :-1].float(); m = t != -100
        return -F.cross_entropy(lg[m], t[m], reduction="sum"), int(m.sum())

    # reference = the LoRA model at init (B = 0), same code path as the policy: both disable_adapter and the
    # pre-LoRA base gave init margins of +3.2 / -3.3 under Unsloth. Every rank scores every pair.
    model.eval(); ref = {}
    with torch.no_grad():
        for x in train + val:
            ref[id(x)] = (logp(x[0], x[1])[0].item(), logp(x[2], x[3])[0].item())
    model.train()

    def terms(x):
        pc, kc = logp(x[0], x[1]); pr, _ = logp(x[2], x[3])
        mg = (pc - ref[id(x)][0]) - (pr - ref[id(x)][1]); ls = F.logsigmoid
        return -((1 - a.label_smooth) * ls(a.beta * mg) + a.label_smooth * ls(-a.beta * mg)) * x[4] + a.nll * (-pc) / max(1, kc), mg

    def allsum(v):
        t = torch.tensor(v, device=dev, dtype=torch.float64)
        if W > 1:
            dist.all_reduce(t)
        return t.tolist()

    def evaluate():
        model.eval(); m = acc = 0.0
        with torch.no_grad():
            for x in val[RK::W]:
                g = terms(x)[1].item(); m += g; acc += g > 0
        model.train(); m, acc, n = allsum([m, acc, len(val[RK::W])])
        if RK == 0:
            print(f"  val margin {m / max(1, n):.3f} acc {acc / max(1, n):.3f}", flush=True)

    random.seed(0)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps = math.ceil(len(train) / a.accum) * a.epochs
    from transformers import get_cosine_schedule_with_warmup
    sched = get_cosine_schedule_with_warmup(opt, max(1, steps // 10), steps)
    evaluate(); step = 0
    for ep in range(a.epochs):
        order = list(range(len(train))); random.shuffle(order)   # same seed on every rank
        for b in range(0, len(order), a.accum):
            batch = [train[i] for i in order[b:b + a.accum]]; run = 0.0
            for x in batch[RK::W]:
                loss, _ = terms(x); (loss / len(batch)).backward(); run += loss.item()
            for p in params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                if W > 1:
                    dist.all_reduce(p.grad)
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(); step += 1
            run = allsum([run])[0]
            if RK == 0:
                print(f"ep {ep} step {step}/{steps} loss {run / len(batch):.4f}", flush=True)
        evaluate()
    if RK == 0:
        model.save_pretrained(a.out); print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
