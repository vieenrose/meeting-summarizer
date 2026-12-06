#!/usr/bin/env bash
# 2026-11-04 decoding A/B (plan §10.8): p500c0 Q4_0 greedy (T0) on dev, GPU1, then Haiku --retrieve-uncited. Baseline = dev-p500c0 (T0.2).
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
BIN=$HOME/llama.cpp-lfm3/build-cuda/bin; R=reports/dev_judge_ret/README.txt
SPL=("msdev data/split_msdev.json data/moneyshow/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts")
CUDA_VISIBLE_DEVICES=1 $BIN/llama-server -m runs/lfm3/p500c0-Q4_0.gguf --jinja -ngl 99 -c 196608 -fa on -ctk q4_0 -ctv q4_0 --port 8691 > logs/lfm3_c0g_server.log 2>&1 & SV=$!
until curl -sf localhost:8691/v1/models >/dev/null; do sleep 3; kill -0 $SV 2>/dev/null || { echo "c0g server died" >> $R; exit 1; }; done
for S in "${SPL[@]}"; do read P SP TR <<< "$S"
  python3 eval/onepass_summary.py --url http://127.0.0.1:8691/v1 --model lfm3 --prose500 --max-tokens 1000 --temperature 0 --split $SP --transcripts $TR --out runs/student/dev-p500c0g-$P
done; kill $SV; wait $SV
for S in "${SPL[@]}"; do read P SP TR <<< "$S"
  python3 eval/judge_prose_tx.py --candidate runs/student/dev-p500c0g-$P --judge-url haiku --judge-model haiku --parallel 4 --retrieve-uncited --split $SP --transcripts $TR --out reports/dev_judge_ret/tx_p500c0g-$P.json 2>&1 | tail -1 >> $R
done; echo "$(date +%m-%d\ %H:%M) C0 GREEDY DONE" >> $R
