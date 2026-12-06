#!/usr/bin/env bash
# 2026-11-11 after pool_cal40b: IVOD sessions whose q38 sample A or B was missing at scoring time (long sessions) are scored and calibrated apart, then the 8 Spark seeds on them.
cd ~/meeting-summarizer; R=reports/pool_cal40L.txt; while kill -0 4061549 2>/dev/null; do sleep 60; done
export QA_EFFORT=high QA_KEY_FILE=~/.secrets/opencode_key; Q=data/qa_s40_fixL/ivod; mkdir -p $Q
python3 - <<'P'
import json, os
m = set()
for X in "AB":
    for r in json.load(open(f"reports/pool_cal40/q38rd{X}-pool-ivod.json"))["rows"]:
        if r.get("missing") or r.get("unparsed"): m.add(r["id"])
for i in m:
    d = f"data/qa_s40_fixL/ivod/{i}.json"
    if not os.path.lexists(d): os.symlink(os.path.abspath(f"data/qa_s40_mcq2/ivod/{i}.json"), d)
print("redo", sorted(m))
P
sc() { python3 eval/qa_score_mcq.py $1 runs/student/$2 $3 --url https://opencode.ai/inference/go/openai/v1 --model deepseek-v4.1-flash --parallel 8 2>&1 | tail -n 1 | cut -c1-250 >> $R; }
for X in A B; do sc $Q q38rd$X-pool-ivod reports/pool_cal40/L-q38rd$X-pool-ivod.json; done
python3 eval/qa_cal.py $Q reports/pool_cal40/L-q38rdA-pool-ivod.json reports/pool_cal40/L-q38rdB-pool-ivod.json data/qa_s40_calL/ivod >> $R 2>&1
for s in 1 2 3 4 5 6 7 8; do sc data/qa_s40_calL/ivod pool-rdsft1p1t9s$s-ivod reports/pool_cal40/L-pool-rdsft1p1t9s$s-ivod.json; done
echo "POOLCALL DONE $(date +%H:%M)" >> $R
