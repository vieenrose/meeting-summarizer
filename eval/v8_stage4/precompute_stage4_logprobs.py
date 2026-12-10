#!/usr/bin/env python3
"""Prime8 g2_stage4 step 4.4: precompute per-token log-probs of y_w / y_l on disk.

Produces, for the 288 Span-LN-DPO pairs, ``ref_logprobs.pt`` (reference policy r5_sft) and
``g1_v4_logprobs.pt`` (KL anchor g1_v4) so the trainer needs no second model in VRAM.

File format (torch.save):
    {"meta": {"kind", "ckpt", "pairs_sha256", "n_pairs", "tokenizer_len"},
     "items": {pair_id: {"p_len", "w_ids", "l_ids", "ids_sha", "w_lp", "l_lp"}}}
``w_lp`` / ``l_lp`` are float32 per-token log-probs of the response tokens ids[p_len:].

The real run loads the base model on ONE GPU (the operator picks it with CUDA_VISIBLE_DEVICES);
``--dry-run`` and the helpers below are CPU-only.
"""
import argparse
import hashlib
import json
import os
import pathlib
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

STAGE4_DIR = "/media/big-disk-2/bolt/tmp/v8_brief_g2_stage4"
STEP_DIR = os.path.join(STAGE4_DIR, "step44_45")
DEFAULT_PAIRS = os.path.join(STEP_DIR, "g2_span_lndpo_288_v4.jsonl")
CKPTS = {
    "ref": os.path.join(STAGE4_DIR, "r5_sft_ckpt", "step_100"),
    "g1": "/media/big-disk-2/bolt/tmp/v8_brief_v4/ckpts/step_end",
}
DEFAULT_OUT = {"ref": os.path.join(STEP_DIR, "ref_logprobs.pt"),
               "g1": os.path.join(STEP_DIR, "g1_v4_logprobs.pt")}


def pairs_sha256(rows):
    """Stable digest of everything that determines tokenisation (ids, messages, chosen, rejected)."""
    h = hashlib.sha256()
    for r in rows:
        h.update(json.dumps([r["id"], r["messages"], r["chosen"], r["rejected"]],
                            ensure_ascii=False, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


def ids_sha(w_ids, l_ids):
    h = hashlib.sha256()
    h.update(torch.as_tensor(w_ids, dtype=torch.long).numpy().tobytes())
    h.update(b"|")
    h.update(torch.as_tensor(l_ids, dtype=torch.long).numpy().tobytes())
    return h.hexdigest()


class CharTokenizerStub:
    """Char-level stand-in for the Gemma tokenizer (CPU unit tests / dry runs). Vocab = 64."""
    vocab = 64

    def __len__(self):
        return self.vocab

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
        s = "".join(f"<{m['role'][0]}>{m['content']}</>\n" for m in messages)
        return s + ("<a>" if add_generation_prompt else "")

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % self.vocab for c in text]

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        out = {"input_ids": self.encode(text)}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return out


def encode_pair(tok, messages, chosen, rejected):
    """Tokenise one pair exactly like train_g2_lndpo_160_v3 (chat template, enable_thinking=False).

    Returns dict(p_len, w_ids, l_ids, l_offsets) where l_offsets are (start, end) char offsets of the
    rejected *response* tokens relative to the start of ``rejected`` (template suffix tokens map past
    ``len(rejected)``). Asserts that both sequences share the prompt prefix.
    """
    p_str = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    p_ids = tok.encode(p_str, add_special_tokens=False)
    w_str = tok.apply_chat_template(messages + [{"role": "assistant", "content": chosen}],
                                    tokenize=False, add_generation_prompt=False, enable_thinking=False)
    l_str = tok.apply_chat_template(messages + [{"role": "assistant", "content": rejected}],
                                    tokenize=False, add_generation_prompt=False, enable_thinking=False)
    if not (w_str.startswith(p_str) and l_str.startswith(p_str)):
        raise ValueError('chat template does not extend the prompt')
    w_ids = tok.encode(w_str, add_special_tokens=False)
    l_enc = tok(l_str, add_special_tokens=False, return_offsets_mapping=True)
    l_ids = list(l_enc["input_ids"])
    if not (l_ids == tok.encode(l_str, add_special_tokens=False)):
        raise ValueError("validation failed: l_ids == tok.encode(l_str, add_special_tokens=False)")
    p_len = len(p_ids)
    if not (w_ids[:p_len] == p_ids and l_ids[:p_len] == p_ids):
        raise ValueError('prompt prefix is not token-stable')
    base = len(p_str)
    l_offsets = [(max(0, a - base), max(0, b - base)) for (a, b) in l_enc["offset_mapping"][p_len:]]
    if not (len(w_ids) > p_len and len(l_ids) > p_len):
        raise ValueError("validation failed: len(w_ids) > p_len and len(l_ids) > p_len")
    return {"p_len": p_len, "w_ids": torch.tensor(w_ids, dtype=torch.long),
            "l_ids": torch.tensor(l_ids, dtype=torch.long), "l_offsets": l_offsets}


def compute_items(model, tok, rows, device, log=print):
    from train_span_lndpo_v4 import response_logprobs
    model.eval()
    items = {}
    with torch.no_grad():
        for i, r in enumerate(rows, 1):
            e = encode_pair(tok, r["messages"], r["chosen"], r["rejected"])
            p = e["p_len"]
            items[r["id"]] = {
                "p_len": p, "w_ids": e["w_ids"], "l_ids": e["l_ids"],
                "ids_sha": ids_sha(e["w_ids"], e["l_ids"]),
                "w_lp": response_logprobs(model, e["w_ids"], p, device).cpu(),
                "l_lp": response_logprobs(model, e["l_ids"], p, device).cpu(),
            }
            if i % 20 == 0 or i == len(rows):
                log(f"  {i}/{len(rows)}")
    return items


def build_file(kind, ckpt, rows, items, tokenizer_len):
    return {"meta": {"kind": kind, "ckpt": ckpt, "pairs_sha256": pairs_sha256(rows),
                     "n_pairs": len(rows), "tokenizer_len": tokenizer_len}, "items": items}


def dry_run():
    from train_span_lndpo_v4 import ToyLM, synthetic_pairs
    rows = synthetic_pairs()
    tok = CharTokenizerStub()
    out = {}
    for kind, seed in (("ref", 1), ("g1", 2)):
        items = compute_items(ToyLM(seed=seed), tok, rows, "cpu", log=lambda s: None)
        out[kind] = build_file(kind, f"toy{seed}", rows, items, len(tok))
    if not (out['ref']['meta']['pairs_sha256'] == out['g1']['meta']['pairs_sha256']):
        raise ValueError("validation failed: out['ref']['meta']['pairs_sha256'] == out['g1']['meta']['pairs_sha256']")
    for pid, it in out["ref"]["items"].items():
        g = out["g1"]["items"][pid]
        if not (it['ids_sha'] == g['ids_sha']):
            raise ValueError("validation failed: it['ids_sha'] == g['ids_sha']")
        if not (it['w_lp'].numel() == it['w_ids'].numel() - it['p_len']):
            raise ValueError("validation failed: it['w_lp'].numel() == it['w_ids'].numel() - it['p_len']")
        if not (it['l_lp'].numel() == it['l_ids'].numel() - it['p_len']):
            raise ValueError("validation failed: it['l_lp'].numel() == it['l_ids'].numel() - it['p_len']")
        if not (bool((it['w_lp'] <= 0).all()) and bool((it['l_lp'] <= 0).all())):
            raise ValueError("validation failed: bool((it['w_lp'] <= 0).all()) and bool((it['l_lp'] <= 0).all())")
    print(f"PRECOMPUTE_DRY_RUN_OK: n={len(rows)} sha={out['ref']['meta']['pairs_sha256'][:12]}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["ref", "g1"], help="ref = r5_sft, g1 = g1_v4")
    ap.add_argument("--pairs", default=DEFAULT_PAIRS)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true", help="CPU-only synthetic check")
    args = ap.parse_args()
    if args.dry_run:
        dry_run()
        return
    if not (args.kind):
        raise ValueError('--kind is required')
    if not (torch.cuda.device_count() == 1):
        raise ValueError(f'expected exactly 1 visible GPU, got {torch.cuda.device_count()}')
    for _p in [os.environ.get("DRY_MFA_V3_DIR"), str(pathlib.Path(HERE).resolve().parents[2] / "tools/litert_fused/mfa5_v8/parity/reference")] + [x for x in os.environ.get("STAGE4_SCRATCH_PATHS", "").split(os.pathsep) if x]:
        if _p:
            sys.path.insert(0, _p)
    from load_day4e_32k import load_day4e_32k
    from peft import PeftModel
    ckpt = args.ckpt or CKPTS[args.kind]
    out = args.out or DEFAULT_OUT[args.kind]
    rows = [json.loads(l) for l in open(args.pairs, encoding="utf-8")]
    if not (len(rows) == 288):
        raise ValueError(f'expected 288 pairs, got {len(rows)}')
    base, tok = load_day4e_32k(weight=1.0, device="cuda:0")
    model = PeftModel.from_pretrained(base, ckpt, is_trainable=False)
    items = compute_items(model, tok, rows, "cuda:0")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(build_file(args.kind, ckpt, rows, items, len(tok)), out)
    print(f"saved {out} ({len(items)} pairs)", flush=True)


if __name__ == "__main__":
    main()
