"""Training mix for on-policy distillation: teacher-scored student reading calls (opd_clean output) + a seeded
replay of plain SFT rows (e.g. the RC conversion lists) given one-hot "teacher" targets, i.e. ordinary CE, so the
same --kd run keeps the conversion behaviour. Held-out sessions are refused. Writes <out>.jsonl and <out>.kd.pt.
"""
import argparse
import json
import os
import random
import sys

import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from distill.haiku_list_targets import heldout  # noqa: E402
from distill.sft_mobile_qat import encode  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kd", nargs="+", required=True, help="*.clean.kd.pt")
    ap.add_argument("--replay", required=True)
    ap.add_argument("--replay-kind", default="list")
    ap.add_argument("--replay-n", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0, help="replay sample seed")
    ap.add_argument("--out", required=True, help="prefix")
    a = ap.parse_args()
    bad = heldout()
    tok = AutoTokenizer.from_pretrained("unsloth/gemma-4-E2B-it-qat-mobile")
    rows, items = [], []
    for f in a.kd:
        kd = torch.load(f)
        r = [json.loads(l) for l in open(kd["rows"], encoding="utf-8")]
        rows += r
        items += kd["items"]
    n_opd = len(rows)
    rep = [json.loads(l) for l in open(a.replay, encoding="utf-8")]
    rep = [r for r in rep if r.get("kind") == a.replay_kind and r["session"] not in bad]
    rep = random.Random(a.seed).sample(rep, min(a.replay_n, len(rep)))
    for r in rep:
        ids, labels = encode(tok, r)
        pos = (labels[1:] != -100).nonzero().squeeze(-1)
        items.append({"pos": pos.to(torch.int32), "ids": ids[pos + 1].to(torch.int32).unsqueeze(1),
                      "lp": torch.zeros(len(pos), 1, dtype=torch.float16), "teacher_nll": 0.0})
        rows.append(r)
    assert not {r["session"] for r in rows} & bad
    order = list(range(len(rows)))
    random.Random(1).shuffle(order)
    with open(a.out + ".jsonl", "w", encoding="utf-8") as fo:
        for i in order:
            fo.write(json.dumps(rows[i], ensure_ascii=False) + "\n")
    torch.save({"rows": a.out + ".jsonl", "teacher": "mix", "items": [items[i] for i in order]}, a.out + ".kd.pt")
    print(f"{a.out}: {n_opd} on-policy rows + {len(rep)} replay {a.replay_kind} rows = {len(rows)}")


if __name__ == "__main__":
    main()
