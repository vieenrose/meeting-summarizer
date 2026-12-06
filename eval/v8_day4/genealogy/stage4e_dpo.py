#!/usr/bin/env python3
"""v8 Day 4e: SMALL exact-fact DPO/LoRA on GPU 0. Start from stage4d ckpt_end.

13 DPO pairs (9 dev20-derived CONTAMINATED — flagged, not generalization;
4 train analogues hors dev20) + 5 abstention-boundary SFT rows (3 dev20 + 2 analogues).
Loss = DPO (beta) + alpha * NLL(chosen) [RPO-style]; SFT rows = NLL only.
Single GPU. Saves ckpt_mid (ep1) + ckpt_end (ep2) with tokenizer.
"""
from __future__ import annotations
import argparse, json, math, pathlib, random, shutil, sys, time

REPO_ROOT = pathlib.Path("/home/luigi/orca/workspaces/meeting-summarizer/v8-day1-eval-scrubber")
sys.path.insert(0, str(REPO_ROOT))

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "/media/big-disk-2/bolt/bf16"
START_ADAPTER = "/home/luigi/.cache/v8_day4d/stage4d_ckpts/ckpt_end"
CACHE_DIR = pathlib.Path.home() / ".cache" / "v8_day4e"

def seq_ids(tok, messages, reply):
    p = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    full = tok.apply_chat_template(messages + [{"role": "assistant", "content": reply}],
                                   tokenize=False, add_generation_prompt=False, enable_thinking=False)
    assert full.startswith(p), f"prompt mismatch for {messages[-1].get('content','')[:40]}"
    p_ids = tok(p, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    assert f_ids[:len(p_ids)] == p_ids, "tokenized prefix mismatch"
    assert len(f_ids) <= 20480, len(f_ids)
    return torch.tensor(f_ids), len(p_ids)

def logp(model, ids, start):
    ids = ids.unsqueeze(0).cuda()
    pos = torch.arange(start - 1, ids.shape[1] - 1, device=ids.device)
    out = model(input_ids=ids, logits_to_keep=pos, use_cache=False)
    lp = torch.log_softmax(out.logits[0].float(), -1)
    tgt = ids[0, start:]
    return lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum(), tgt.numel()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=6)
    ap.add_argument("--seed", type=int, default=405)
    args = ap.parse_args()

    assert torch.cuda.device_count() == 1, f"Expected 1 visible GPU, got {torch.cuda.device_count()}"
    assert pathlib.Path(START_ADAPTER).exists()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    pairs = json.load(open(CACHE_DIR / "dpo_pairs.jsonl", encoding="utf-8"))
    assert isinstance(pairs, list)
    sft_rows = json.load(open(CACHE_DIR / "sft_boundary.json", encoding="utf-8"))

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    data = []
    for p in pairs:
        c, sc = seq_ids(tok, p["messages"], p["chosen"])
        r, sr = seq_ids(tok, p["messages"], p["rejected"])
        data.append({"id": p["id"], "c": c, "sc": sc, "r": r, "sr": sr})
    sft = []
    for s in sft_rows:
        c, sc = seq_ids(tok, s["messages"], s["completion"])
        sft.append({"id": s["id"], "c": c, "sc": sc, "r": None, "sr": 0})
    all_items = data + sft
    print(f"pairs={len(data)} sft_rows={len(sft)} longest={max(max(x['c'].numel(), (x['r'].numel() if x['r'] is not None else 0)) for x in all_items)} tokens", flush=True)

    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16,
        attn_implementation={"text_config": "sdpa", "audio_config": "eager", "vision_config": "sdpa"})
    for tn in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
        tw = getattr(getattr(model, "model", model), tn, None)
        if tw is not None:
            tw.to("cpu"); setattr(getattr(model, "model", model), tn, None)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = PeftModel.from_pretrained(model, START_ADAPTER, adapter_name="policy", is_trainable=True)
    model.load_adapter(START_ADAPTER, adapter_name="ref", is_trainable=False)
    model.set_adapter("policy")
    model.to("cuda")
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    model.train()
    params = [p for n, p in model.named_parameters() if p.requires_grad]
    print(f"trainable params: {sum(p.numel() for p in params)/1e6:.1f}M", flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    rng = random.Random(args.seed)
    ckpt_dir = CACHE_DIR / "stage4e_ckpts"; ckpt_dir.mkdir(parents=True, exist_ok=True)
    step = 0
    t0 = time.time()
    n_steps = math.ceil(len(all_items) / args.accum) * args.epochs
    for ep in range(args.epochs):
        order = list(all_items); rng.shuffle(order)
        for b in range(0, len(order), args.accum):
            batch = order[b:b+args.accum]
            stats = {"loss": 0.0, "margin": 0.0, "acc": 0, "nll": 0.0, "ndpo": 0}
            for it in batch:
                with torch.no_grad():
                    model.set_adapter("ref")
                    rc, _ = logp(model, it["c"], it["sc"])
                    if it["r"] is not None:
                        rr, _ = logp(model, it["r"], it["sr"])
                    model.set_adapter("policy")
                    pc0, nc = logp(model, it["c"], it["sc"])
                    if it["r"] is not None:
                        pr0, _ = logp(model, it["r"], it["sr"])
                        margin = args.beta * ((pc0 - rc) - (pr0 - rr))
                        sig = torch.sigmoid(-margin).item()
                    else:
                        margin = None; sig = 0.0
                model.set_adapter("policy")
                pc, _ = logp(model, it["c"], it["sc"])
                if it["r"] is not None:
                    ((-args.beta * sig - args.alpha / nc) * pc / len(batch)).backward()
                    pr, _ = logp(model, it["r"], it["sr"])
                    ((args.beta * sig) * pr / len(batch)).backward()
                    loss = -torch.nn.functional.logsigmoid(margin).item() + args.alpha * (-pc0.item() / nc)
                    stats["loss"] += loss / len(batch)
                    stats["margin"] += margin.item() / len(batch)
                    stats["acc"] += int(margin.item() > 0)
                    stats["ndpo"] += 1
                else:
                    ((-args.alpha / nc) * pc / len(batch)).backward()
                    loss = args.alpha * (-pc0.item() / nc)
                    stats["loss"] += loss / len(batch)
                    stats["nll"] += (-pc0.item() / nc) / len(batch)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
            step += 1
            peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            print(f"  [4e-dpo] step {step}/{n_steps} ep{ep} loss={stats['loss']:.4f} margin={stats['margin']:.3f} acc={stats['acc']}/{stats['ndpo']} nll_c={stats['nll']:.3f} peak={peak_mb:.0f}MB elapsed={time.time()-t0:.1f}s", flush=True)
        dst = ckpt_dir / ("ckpt_mid" if ep == 0 else "ckpt_end")
        if dst.exists(): shutil.rmtree(dst)
        dst.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(dst), selected_adapters=["policy"]); tok.save_pretrained(str(dst))
        print(f"  [4e-dpo] Saved {dst}", flush=True)
    print("STAGE 4e-DPO COMPLETE", flush=True)

if __name__ == "__main__":
    main()
