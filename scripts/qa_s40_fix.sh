#!/usr/bin/env bash
# 2026-11-11 40-question questionnaire: sessions that lost MCQ batches (q38 reply not parsed) are redone with batches of 10 on a second q38 (GPU0, port 8792);
# then the dev scoring runs without waiting for the pool build. Pool sets get the same repair once the main chain has built them.
cd ~/meeting-summarizer; R=reports/qa_s40_fix.txt; mkdir -p reports/qa_s40
CUDA_VISIBLE_DEVICES=0 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8792 --max-context 98304 --kv-capacity auto --max-concurrency 8 --max-pending-requests 64 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/q38_gpu0.log 2>&1 & G=$!
until curl -sf localhost:8792/v1/models >/dev/null; do sleep 5; kill -0 $G 2>/dev/null || { echo "server died" >> $R; exit 1; }; done
fix() { D=$1; python3 - $D <<'E'
import json, os, sys
D = sys.argv[1]; n = 0
for f in os.listdir(f"data/qa_s40/{D}"):
    o = len(json.load(open(f"data/qa_s40/{D}/{f}"))["questions"]); p = f"data/qa_s40_mcq2/{D}/{f}"
    m = sum(not x.get("trap") for x in json.load(open(p))["questions"]) if os.path.exists(p) else 0
    if o and m < 0.8 * o:
        for q in (p, f"data/qa_s40_mcq/{D}/{f}"):
            if os.path.exists(q): os.remove(q)
        n += 1
print(D, "sessions redone", n)
E
  QA_B=10 QA_URL=http://127.0.0.1:8792/v1 python3 eval/qa_mcq.py data/qa_s40/$D data/qa_s40_mcq/$D 2>&1 | tail -n 1 | cut -c1-300 >> $R
  QA_B=10 QA_URL=http://127.0.0.1:8792/v1 python3 eval/qa_mcq_refill.py data/qa_s40/$D data/qa_s40_mcq/$D data/qa_s40_mcq2/$D 2>&1 | tail -n 1 | cut -c1-300 >> $R; }
sc() { QA_EFFORT=high QA_KEY_FILE=~/.secrets/opencode_key python3 eval/qa_score_mcq.py data/qa_s40_mcq2/$1 runs/student/$2 reports/qa_s40/$2.json --url https://opencode.ai/inference/go/openai/v1 --model deepseek-v4.1-flash --parallel 8 2>&1 | tail -n 1 | cut -c1-250 >> $R; }
for P in msdev q12 ali20; do fix $P >> $R; done; echo "FIX DEV DONE $(date +%H:%M)" >> $R
for P in msdev q12 ali20; do for C in q38rd-$P q38rdB-$P q38rd2x-$P rd0-$P sparkf1.7B-$P sparkf4B-$P bolt4gb-$P-s1 rdsft1p1-$P; do [ -d runs/student/$C ] && sc $P $C || echo "missing $C" >> $R; done; done
echo "DEV SCORED $(date +%H:%M)" >> $R
until grep -q "S40 BUILT" reports/qa_s40.txt; do sleep 60; done
for D in moneyshow ivod alimeeting aishell4; do fix $D >> $R; done
kill $G; wait $G 2>/dev/null; echo "FIX ALL DONE $(date +%H:%M)" >> $R
