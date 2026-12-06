"""Masked, length-normalized DPO for LFM3 long prompts (2026-11-05). Rows: distill/masked_pairs.py. Loss only on edited
sentences; margin = mean per-token log-prob gain of chosen minus rejected, relative to the reference (LoRA at init).
Memory: chosen and rejected never share a graph (2 x 98k would not fit 32 GB): rejected no_grad -> chosen with grad gives the
margin -> backward each side with dL/dmargin. 3 forwards per row. torchrun data parallel, ranks split rows.
Run with ~/.venvs/lfm3. Usage: torchrun --nproc_per_node 2 distill/dpo_masked.py --base MERGED --rows R.jsonl --out DIR"""
import argparse, json, math, os, random, sys

import torch
import torch.distributed as dist
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from distill.lfm3_sft import heldout_sessions  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--rows", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=1); ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--accum", type=int, default=8); ap.add_argument("--beta", type=float, default=5.0, help="per-token margin scale")
    ap.add_argument("--eos-hinge", type=float, default=0.0, help="2026-11-10: EOS term only while log p(EOS) < -this (dpo5a: unclamped --eos-w 1 made the model stop after ~120 chars). 0 = unclamped")
    ap.add_argument("--noeos-w", type=float, default=0.0, help="2026-11-10: weight of -log(1 - p(EOS)) averaged over the labelled non-final positions of the chosen (no early stop)")
    ap.add_argument("--full-nll", type=float, default=0.0, help="2026-11-10: weight of the mean NLL over EVERY token of the chosen incl. EOS (rows with c_eos=1). dpo5a/5b: span-masked loss + 1 EOS token does not hold the stop decision")
    ap.add_argument("--nll", type=float, default=0.2); ap.add_argument("--label-smooth", type=float, default=0.1)
    ap.add_argument("--val-sessions", type=int, default=8); ap.add_argument("--max-len", type=int, default=98304)
    ap.add_argument("--eos-w", type=float, default=0.0, help="2026-11-10: weight of -log p(EOS) after the chosen for rows with c_eos=1 (dpo3 stopped emitting EOS: 36/42 dev outputs hit the token cap). 0 = old behaviour")
    ap.add_argument("--check", action="store_true", help="CPU: print the loss spans of one row, then exit")
    a = ap.parse_args()
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
    from peft import LoraConfig, get_peft_model
    tok = AutoTokenizer.from_pretrained(a.base, trust_remote_code=True)
    rows = [json.loads(l) for l in open(a.rows, encoding="utf-8")]
    assert not {r["session"] for r in rows} & heldout_sessions(root), "held-out session in rows"

    EOSON = a.eos_w > 0 or a.full_nll > 0

    def enc(r, parts, eos=False):
        ids = tok(tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)["input_ids"]
        lab = [-100] * len(ids); start = len(ids)
        for text, in_loss in parts + [[tok.eos_token, int(eos)]]:
            t = tok(text, add_special_tokens=False)["input_ids"]
            ids += t; lab += t if in_loss else [-100] * len(t)
        return torch.tensor(ids), torch.tensor(lab), eos, start   # eos: the last labelled position is EOS, kept out of the margin

    if a.check:
        r = rows[0]
        for name, parts in (("chosen", r["c_parts"]), ("rejected", r["r_parts"])):
            ids, lab, _, _ = enc(r, parts, EOSON and name == "chosen" and bool(r.get("c_eos")))
            print(name, len(ids), "loss tokens", int((lab != -100).sum()), repr(tok.decode(ids[lab != -100])[:300]))
        return
    W = int(os.environ.get("WORLD_SIZE", 1)); RK = int(os.environ.get("RANK", 0))
    if W > 1:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"])); dist.init_process_group("nccl")
    random.seed(0); torch.manual_seed(0)
    sessions = sorted({r["session"] for r in rows})
    val_s = set(random.Random(0).sample(sessions, a.val_sessions))
    data = []; drop = 0
    for r in rows:
        c, r_ = enc(r, r["c_parts"], EOSON and bool(r.get("c_eos"))), enc(r, r["r_parts"])
        if max(len(c[0]), len(r_[0])) > a.max_len:
            drop += 1; continue
        data.append((r["session"], c, r_))
    train = [(c, r) for s, c, r in data if s not in val_s]; val = [(c, r) for s, c, r in data if s in val_s]
    if RK == 0:
        print(f"train {len(train)} val {len(val)} dropped over {a.max_len}: {drop}", flush=True)
    import distill.memeff_attn as ME
    spark = "spark" in a.base.lower()
    if spark:
        ME.fix_spark_class(a.base)
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, trust_remote_code=True, **({} if spark else {"attn_implementation": "memeff"})).cuda()
    (ME.patch_spark if spark else ME.patch_mlp)(model)
    tm = sorted({n.rsplit(".", 1)[-1] for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)} - {"lm_head"})
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, target_modules=tm))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]

    def mean_lp(side, with_eos=False):
        ids, lab = side[0].cuda(), side[1].cuda()
        if side[2] and with_eos and a.full_nll > 0:   # one forward over the whole completion
            pos = torch.arange(side[3] - 1, len(ids) - 1, device=ids.device)
            lg = model(input_ids=ids[None], logits_to_keep=pos).logits[0].float()
            lp = -F.cross_entropy(lg, ids[pos + 1], reduction="none"); m = lab[pos + 1] != -100
            early = -torch.log1p(-F.softmax(lg[:-1], -1)[:, ids[-1]].clamp(max=0.999)).mean()
            return lp[m][:-1].mean(), lp[-1], early, lp.mean()
        pos = (lab[1:] != -100).nonzero().squeeze(-1)
        if side[2] and not with_eos:
            pos = pos[:-1]
        lg = model(input_ids=ids[None], logits_to_keep=pos).logits[0].float()
        if side[2] and with_eos:   # (mean log-prob of the loss spans, log-prob of EOS)
            lp = -F.cross_entropy(lg, lab[pos + 1], reduction="none")
            early = -torch.log1p(-F.softmax(lg[:-1], -1)[:, lab[pos[-1] + 1]].clamp(max=0.999)).mean()
            return lp[:-1].mean(), lp[-1], early, None
        return -F.cross_entropy(lg, lab[pos + 1], reduction="mean")

    def allsum(v):
        t = torch.tensor(v, device="cuda", dtype=torch.float64)
        if W > 1:
            dist.all_reduce(t)
        return t

    # Reference at init: each rank scores its share, then shares it, so every rank knows every row.
    every = train + val; ref = [[0.0, 0.0] for _ in every]; model.eval()
    with torch.no_grad():
        for i in range(RK, len(every), W):
            ref[i] = [mean_lp(every[i][0]).item(), mean_lp(every[i][1]).item()]
    ref = allsum(ref).tolist(); model.train()
    train = [(c, r, ref[i]) for i, (c, r) in enumerate(train)]
    val = [(c, r, ref[len(train) + i]) for i, (c, r) in enumerate(val)]

    def evaluate():
        model.eval(); m = acc = 0.0
        with torch.no_grad():
            for c, r, rf in val[RK::W]:
                g = (mean_lp(c).item() - rf[0]) - (mean_lp(r).item() - rf[1]); m += g; acc += g > 0
        model.train(); m, acc = allsum([m, acc]).tolist()
        if RK == 0:
            print(f"  val margin/token {m / max(1, len(val)):.4f} acc {acc / max(1, len(val)):.3f}", flush=True)

    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps = math.ceil(len(train) / a.accum) * a.epochs
    sched = get_cosine_schedule_with_warmup(opt, max(1, steps // 10), steps)
    evaluate(); step = 0; s = a.label_smooth; b = a.beta
    for ep in range(a.epochs):
        order = list(range(len(train))); random.Random(ep).shuffle(order)   # same order on every rank
        for k in range(0, len(order), a.accum):
            batch = [train[i] for i in order[k:k + a.accum]]; run = 0.0; eos_run = [0.0, 0, 0.0]
            for c, r, rf in batch[RK::W]:
                with torch.no_grad():
                    pr = mean_lp(r).item()
                pe = None
                if c[2]:
                    pc, pe, early, fn = mean_lp(c, True)
                else:
                    pc = mean_lp(c)
                mg = (pc.item() - rf[0]) - (pr - rf[1]); t = torch.tensor(b * mg)
                dL = (-b * ((1 - s) * torch.sigmoid(-t) - s * torch.sigmoid(t))).item()   # dL/dmargin
                run += (-((1 - s) * F.logsigmoid(t) + s * F.logsigmoid(-t))).item() - a.nll * pc.item()
                (((dL - a.nll) * pc - (a.eos_w * pe.clamp(max=-a.eos_hinge) - a.noeos_w * early + (a.full_nll * fn if fn is not None else 0.0) if pe is not None else 0.0)) / len(batch)).backward()
                if pe is not None:
                    eos_run[0] += pe.item(); eos_run[1] += 1; eos_run[2] += early.item()
                (-dL * mean_lp(r) / len(batch)).backward()
            for p in params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                if W > 1:
                    dist.all_reduce(p.grad)
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            run = allsum([run]).tolist()[0]
            if RK == 0:
                print(f"ep {ep} step {step}/{steps} loss {run / len(batch):.4f}" + (f" eos_lp {eos_run[0] / eos_run[1]:.3f} early {eos_run[2] / eos_run[1]:.4f}" if eos_run[1] else ""), flush=True)
        evaluate()
        if RK == 0 and a.epochs > 1:
            model.save_pretrained(f"{a.out}/epoch{ep}"); print("saved", f"{a.out}/epoch{ep}", flush=True)
    if RK == 0:
        model.save_pretrained(a.out); print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
