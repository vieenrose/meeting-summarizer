"""LFM3-1.7B LoRA SFT (peft) on the E2B agent rows. Run with ~/.venvs/lfm3 (transformers >= 5.12, trust_remote_code).

Template: LFM3's own chat template with enable_thinking=False renders EVERY assistant turn as
"<|im_start|>assistant\n<think></think>{content}<|im_end|>\n" (history and generation prompt alike), so it is
prefix-stable and the llama-server --jinja prompt (realtime_agent sends enable_thinking False) equals the
training prompt. Loss = only the loss_turns' assistant content + <|im_end|> (+ "\n"), checked by --check.

Data: --rows files are concatenated; any session in a held-out split aborts the run (assert).
"""
import argparse
import json
import math
import os
import random
import sys

import torch
import torch.nn.functional as F

HELDOUT = ["data/split_rt_quick12.json", "data/split_ali20.json", "data/split_msdev.json",
           "data/split_rt_heldout38.json", "data/split_v2.json", "data/split_moneyshow.json",
           "reports/p500sel/sel_ms.json", "reports/p500sel/sel_ali.json", "reports/p500sel/sel_ivod.json", "data/split_synthdev.json", "data/split_coscup4.json"]


def heldout_sessions(root):
    bad = set()
    for f in HELDOUT:
        bad |= set(json.load(open(os.path.join(root, f)))["heldout"])
    return bad


def encode(tok, row):
    msgs = row["messages"]
    kw = {"tokenize": False, "enable_thinking": False}
    full = tok.apply_chat_template(msgs, **kw)
    ids = tok(full, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(ids)
    for i in row["loss_turns"]:
        assert msgs[i]["role"] == "assistant"
        p = tok.apply_chat_template(msgs[:i], add_generation_prompt=True, **kw)
        e = tok.apply_chat_template(msgs[:i + 1], **kw)
        assert full.startswith(e) and e.startswith(p), "template is not prefix-stable"
        s = len(tok(p, add_special_tokens=False)["input_ids"])
        t = len(tok(e, add_special_tokens=False)["input_ids"])
        assert ids[:t] == tok(e, add_special_tokens=False)["input_ids"]
        labels[s:t] = ids[s:t]
    return ids, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/media/big-disk-2/lfm3/LFM3-1.7B")
    ap.add_argument("--rows", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--val-sessions", type=int, default=8)
    ap.add_argument("--alpha", type=int, help="default 2*rank")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--targets", help="comma list; default all Linear except lm_head")
    ap.add_argument("--warmup-ratio", type=float, help="default min(20, steps/10) steps")
    ap.add_argument("--memeff", action="store_true", help="linear-memory attention + chunked MLP (distill/memeff_attn.py) for >65k rows")
    ap.add_argument("--drop-long", action="store_true", help="drop rows over max-len instead of keeping the tail")
    ap.add_argument("--init-lora", help="peft adapter dir to continue from")
    ap.add_argument("--check", action="store_true", help="CPU: print the masked/unmasked text of one row, then exit")
    a = ap.parse_args()
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
    tok = AutoTokenizer.from_pretrained(a.base, trust_remote_code=True)
    rows = [json.loads(l) for f in a.rows for l in open(f, encoding="utf-8")]
    bad = heldout_sessions(root)
    leak = {r["session"] for r in rows} & bad
    assert not leak, f"held-out sessions in training rows: {sorted(leak)[:10]}"
    print(f"rows {len(rows)}, sessions {len({r['session'] for r in rows})}, held-out leak 0 (checked {len(bad)})", flush=True)
    if a.check:
        r = next(r for r in rows if len(r["loss_turns"]) >= 2)
        ids, lab = encode(tok, r)
        print("=== FULL (tail) ===\n" + tok.decode(ids)[-1200:])
        spans, cur = [], []
        for i, l in zip(ids, lab):
            if l != -100:
                cur.append(i)
            elif cur:
                spans.append(cur); cur = []
        if cur:
            spans.append(cur)
        print(f"=== {len(spans)} LOSS SPANS (loss_turns {r['loss_turns']}) ===")
        for s in spans:
            print(repr(tok.decode(s)[:160]), "...", repr(tok.decode(s)[-40:]))
        n = sum(1 for r in rows[:400] if len(encode(tok, r)[0]) > a.max_len)
        print(f"rows over max-len {a.max_len} among first 400: {n}")
        return
    random.seed(0); torch.manual_seed(0)
    sessions = sorted({r["session"] for r in rows})
    val_s = set(random.Random(0).sample(sessions, a.val_sessions))
    data = []; ndrop = ntrunc = 0
    for r in rows:
        ids, lab = encode(tok, r)
        if len(ids) > a.max_len:
            if a.drop_long:
                ndrop += 1; continue
            ntrunc += 1
            ids, lab = ids[-a.max_len:], lab[-a.max_len:]
        if any(l != -100 for l in lab):
            data.append((r["session"], torch.tensor(ids), torch.tensor(lab)))
    print(f"over max-len {a.max_len}: dropped {ndrop}, tail-truncated {ntrunc}", flush=True)
    train = [(i, l) for s, i, l in data if s not in val_s]
    val = [(i, l) for s, i, l in data if s in val_s]
    from peft import LoraConfig, PeftModel, get_peft_model
    W = int(os.environ.get("WORLD_SIZE", 1)); RK = int(os.environ.get("RANK", 0))   # torchrun: manual data parallel
    if W > 1:
        import torch.distributed as dist
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"])); dist.init_process_group("nccl")

    def allsum(x):
        if W > 1:
            t = torch.tensor(float(x), device="cuda"); dist.all_reduce(t); return t.item()
        return x
    if a.memeff:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        import distill.memeff_attn as ME
    if "spark" in a.base.lower():
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        import distill.memeff_attn as ME
        ME.fix_spark_class(a.base)
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, trust_remote_code=True,
                                                 **({"attn_implementation": "memeff"} if a.memeff and "spark" not in a.base.lower() else {})).cuda()
    if a.memeff:
        (ME.patch_spark if "spark" in a.base.lower() else ME.patch_mlp)(model)
    if a.init_lora:
        model = PeftModel.from_pretrained(model, a.init_lora, is_trainable=True)
    else:
        tm = (a.targets[3:] if a.targets.startswith("re:") else a.targets.split(",")) if a.targets else sorted({n.rsplit(".", 1)[-1] for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)} - {"lm_head"})
        print("lora targets", tm, flush=True)
        model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha or 2 * a.rank, lora_dropout=a.dropout, target_modules=tm))
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)
    steps = math.ceil(len(train) / a.accum) * a.epochs
    sched = get_cosine_schedule_with_warmup(
        opt, max(1, round(a.warmup_ratio * steps)) if a.warmup_ratio else min(20, max(1, steps // 10)), steps)
    print(f"train {len(train)} val {len(val)} steps {steps}", flush=True)

    def loss_of(ids, lab):
        ids, lab = ids.cuda(), lab.cuda()
        pos = (lab[1:] != -100).nonzero().squeeze(-1)          # positions whose next token is in the loss
        logits = model(input_ids=ids[None], logits_to_keep=pos).logits[0].float()
        return F.cross_entropy(logits, lab[pos + 1], reduction="sum"), pos.numel()

    def evaluate():
        model.eval(); tot = n = 0
        with torch.no_grad():
            for ids, lab in val[RK::W]:
                l, k = loss_of(ids, lab); tot += l.item(); n += int(k)
        model.train(); return allsum(tot) / max(allsum(n), 1)

    print(f"epoch -1 val loss {evaluate():.4f}", flush=True)
    model.train(); step = 0
    for ep in range(a.epochs):
        random.shuffle(train)
        for b in range(0, len(train), a.accum):
            batch = train[b:b + a.accum]
            ntok = sum((l[1:] != -100).sum().item() for _, l in batch)
            run = 0.0
            for ids, lab in batch[RK::W]:
                l, _ = loss_of(ids, lab)
                (l / ntok).backward(); run += l.item()
            if W > 1:
                for p_ in params:
                    if p_.grad is None:
                        p_.grad = torch.zeros_like(p_)
                    dist.all_reduce(p_.grad)
                run = allsum(run)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 10 == 0 and RK == 0:
                print(f"step {step}/{steps} loss {run / ntok:.4f}", flush=True)
        v = evaluate()
        if RK == 0:
            print(f"epoch {ep} val loss {v:.4f}", flush=True)
            model.save_pretrained(os.path.join(a.out, f"epoch{ep}"))


if __name__ == "__main__":
    sys.exit(main())
