#!/usr/bin/env bash
# 2026-11-11 user: "use q38 instead" (Go allowance exhausted). After pool_cal40q: re-score the dev references on the calibrated dev sets with the local q38 thinking judge,
# so the control, zero-shot and q38 numbers are on the same judge as the pool and the coming FT rounds.
cd ~/meeting-summarizer; R=reports/dev_q38judge.txt; mkdir -p reports/dev_q38judge; while kill -0 4093786 2>/dev/null; do sleep 60; done
CUDA_VISIBLE_DEVICES=0 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8792 --max-context 65536 --kv-capacity auto --max-concurrency 8 --max-pending-requests 64 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/q38_gpu0.log 2>&1 & G=$!
until curl -sf localhost:8792/v1/models >/dev/null; do sleep 5; kill -0 $G 2>/dev/null || { echo "server died" >> $R; exit 1; }; done
export QA_THINK=1; unset QA_EFFORT QA_KEY_FILE
for C in rdsft1p1 q38rd2x rd0 q38rd sparkf1.7B; do for D in msdev q12 ali20; do [ -d runs/student/$C-$D ] || continue
  python3 eval/qa_score_mcq.py data/qa_s40_cal/$D runs/student/$C-$D reports/dev_q38judge/$C-$D.json --url http://127.0.0.1:8792/v1 --model q38 --parallel 8 2>&1 | tail -n 1 | cut -c1-250 >> $R; done; done
kill $G; wait $G 2>/dev/null; echo "DEVQ38 DONE $(date +%H:%M)" >> $R
