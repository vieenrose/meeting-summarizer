#!/usr/bin/env bash
# 2026-11-03 corrected teacher prompt (PROMPT_PROSE_500B) on the 12 selection sessions, k=1 T0.2, then Haiku judge; compare with selq_*.
cd /home/luigi/meeting-summarizer; R=reports/q38_p500b_sel.txt
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
CUDA_VISIBLE_DEVICES=0,1 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8636 \
  --max-context 98304 --kv-capacity auto --max-concurrency 2 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/q38_p500b_server.log 2>&1 & SV=$!
until curl -sf localhost:8636/v1/models >/dev/null; do sleep 5; kill -0 $SV 2>/dev/null || { echo "server died" >> $R; exit 1; }; done
for S in "ms data/moneyshow/transcripts" "ali data/alimeeting/transcripts" "ivod data/v2/transcripts"; do read P TR <<< "$S"
  python3 eval/onepass_summary.py --url http://127.0.0.1:8636/v1 --model q38 --prose500b --max-tokens 1000 --parallel 2 \
    --split reports/p500sel/sel_$P.json --transcripts $TR --out runs/teacher/q38-p500b-sel-$P >> logs/q38_p500b_gen.log 2>&1
done
kill $SV; sleep 5
for S in "ms data/moneyshow/transcripts" "ali data/alimeeting/transcripts" "ivod data/v2/transcripts"; do read P TR <<< "$S"
  python3 eval/judge_prose_tx.py --candidate runs/teacher/q38-p500b-sel-$P --judge-url haiku --judge-model haiku --parallel 6 \
    --split reports/p500sel/sel_$P.json --transcripts $TR --out reports/p500sel/selqb_$P.json 2>&1 | tail -n 1 | tee -a $R
done
echo "$(date +%m-%d\ %H:%M) Q38 P500B DONE" | tee -a $R
