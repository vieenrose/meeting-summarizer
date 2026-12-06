#!/usr/bin/env python3
"""2026-11-16 S2: delete sentences with P(否) >= THR from the dev runs (pbq seeds) using sv_sft dev_probs (same order as sv_build rows).
usage: sv_apply.py PROBS THR OUT_PREFIX ; writes runs/v5parts/OUT_PREFIX-{d}-s{s}/ with pruned prose."""
import json, os, sys, shutil
sys.path.insert(0, os.path.dirname(__file__)); from sv_build import build
probs, thr, pre = json.load(open(sys.argv[1])), float(sys.argv[2]), sys.argv[3]; k = 0; tot = cut = 0
for s in (1, 2, 3, 4):
    for d in ("msdev", "q12", "ali20"):
        run = f"runs/v5parts/pbq-n32k-{d}-s{s}"; out = f"runs/v5parts/{pre}-{d}-s{s}"
        shutil.copytree(run, out, dirs_exist_ok=True)
        for r in build(run, f"reports/v5_contr/pbq-n32k-{d}-s{s}.json", f"data/v5/prompts32/{d}"):
            f = os.path.join(out, r["part"] + ".json"); o = json.load(open(f))
            for sent in r["sentences"]:
                p = probs[k]; k += 1; tot += 1
                if p["p_no"] >= thr:
                    o["prose"] = o["prose"].replace(sent, "", 1); cut += 1
            json.dump(o, open(f, "w"), ensure_ascii=False)
assert k == len(probs), (k, len(probs))
print(f"deleted {cut}/{tot} sentences")
