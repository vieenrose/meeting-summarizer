#!/usr/bin/env bash
# 2026-11-11 Go allowance ran out at 20:02 ("Insufficient balance") in the middle of the pool calibration → every later score is empty.
# Fallback judge: local q38 with thinking (GPU0, port 8792), summary only. It (1) scores q38 samples A and B on the sessions the Go judge missed
# (5 long IVOD, 16 AISHELL-4) and calibrates them, (2) scores the 8 Spark seeds on the calibrated sets. One judge for all seeds → the per-meeting ranking is consistent.
cd ~/meeting-summarizer; R=reports/pool_cal40q.txt; mkdir -p reports/pool_cal40q
CUDA_VISIBLE_DEVICES=0 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8792 --max-context 65536 --kv-capacity auto --max-concurrency 8 --max-pending-requests 64 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/q38_gpu0.log 2>&1 & G=$!
until curl -sf localhost:8792/v1/models >/dev/null; do sleep 5; kill -0 $G 2>/dev/null || { echo "server died" >> $R; exit 1; }; done
export QA_THINK=1; unset QA_EFFORT QA_KEY_FILE
sc() { python3 eval/qa_score_mcq.py $1 runs/student/$2 $3 --url http://127.0.0.1:8792/v1 --model q38 --parallel 8 2>&1 | tail -n 1 | cut -c1-250 >> $R; }
for D in ivod aishell4; do Q=data/qa_s40_fixq/$D; mkdir -p $Q
  python3 - $D <<'P'
import json, os, sys
D = sys.argv[1]; m = set()
for X in "AB":
    for r in json.load(open(f"reports/pool_cal40/q38rd{X}-pool-{D}.json"))["rows"]:
        if r.get("missing") or r.get("unparsed"): m.add(r["id"])
for i in m:
    d = f"data/qa_s40_fixq/{D}/{i}.json"
    if not os.path.lexists(d): os.symlink(os.path.abspath(f"data/qa_s40_mcq2/{D}/{i}.json"), d)
P
  for X in A B; do sc $Q q38rd$X-pool-$D reports/pool_cal40q/fix-q38rd$X-pool-$D.json; done
  python3 eval/qa_cal.py $Q reports/pool_cal40q/fix-q38rdA-pool-$D.json reports/pool_cal40q/fix-q38rdB-pool-$D.json data/qa_s40_cal/$D >> $R 2>&1
done; echo "FIXCAL DONE $(date +%H:%M)" >> $R
for D in moneyshow ivod alimeeting aishell4; do for s in 1 2 3 4 5 6 7 8; do C=pool-rdsft1p1t9s$s-$D; sc data/qa_s40_cal/$D $C reports/pool_cal40q/$C.json; done; echo "$D $(date +%H:%M)" >> $R; done
kill $G; wait $G 2>/dev/null; echo "POOLCAL40Q DONE $(date +%H:%M)" >> $R
