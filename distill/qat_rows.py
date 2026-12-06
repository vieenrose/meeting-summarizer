"""2026-11-16 rows of the mobile-grid QAT (docs/v5-qat-plan.md): exact deployment prompt (dumped by eval/onepass_summary.py,
DUMP_PROMPT_DIR) + the float candidate's own raw output (plan line + blank line + summary), per pool part and seed.
Dropped: outputs cut by the token cap, without the closing lists, or with a repeated sentence (runaway).
Usage: qat_rows.py PROMPT_DIR OUT.jsonl SEED [SEED ...]     (reads runs/v5parts/qatT-<set>-s<seed>)
"""
import collections, glob, json, os, re, sys

pd, out, seeds = sys.argv[1], sys.argv[2], sys.argv[3:]
n = collections.Counter()
with open(out, "w", encoding="utf-8") as f:
    for d in ("moneyshow", "aishell4", "alimeeting", "ivod", "ivodL60k"):
        for s in seeds:
            for p in sorted(glob.glob(f"runs/v5parts/qatT-{d}-s{s}/*.json")):
                sid = os.path.basename(p)[:-5]; r = json.load(open(p, encoding="utf-8")); pf = f"{pd}/{d}/{sid}.txt"
                if not os.path.exists(pf): n["no prompt"] += 1; continue
                sents = re.findall(r"[^。\n]{8,}?\[[\d:]+\]", r["prose"])
                if not r.get("plan") or (r.get("usage") or {}).get("completion_tokens", 0) >= 2950: n["cut"] += 1; continue
                if not re.search(r"## 待辦\n\n- .+$", r["prose"], re.S): n["no lists"] += 1; continue
                if len(sents) != len(set(sents)): n["repeat"] += 1; continue
                f.write(json.dumps({"session": sid, "set": d, "seed": int(s), "prompt": [{"role": "user", "content": open(pf, encoding="utf-8").read()}],
                                    "answer": r["plan"] + "\n\n" + r["prose"]}, ensure_ascii=False) + "\n"); n["kept"] += 1; n["kept " + d] += 1
print(dict(n))
