#!/usr/bin/env bash
# 2026-11-02 Qwen3.8-27B NVFP4 (ninfer) one-pass teacher screen, 3 dev domains (model id q38).
cd /home/luigi/meeting-summarizer; R=reports/bonsai2b_onepass.txt
CUDA_VISIBLE_DEVICES=0,1 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8636 \
  --max-context 98304 --kv-capacity auto --max-concurrency 2 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/q38_onepass_server.log 2>&1 & SV=$!
until curl -sf localhost:8636/v1/models >/dev/null; do sleep 5; kill -0 $SV || exit 1; done
for S in "msdev data/split_msdev.json data/moneyshow/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts" \
         "ali20 data/split_ali20.json data/alimeeting/transcripts"; do read P SP TR <<< "$S"
  python3 eval/onepass_summary.py --url http://127.0.0.1:8636/v1 --model q38 --split $SP --transcripts $TR --out runs/student/s5-$P-q38 2>&1 | tee -a $R
done
kill $SV
