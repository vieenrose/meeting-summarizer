#!/usr/bin/env bash
# 2026-11-04 (user approved): dev outputs for SFT p500c/p500c0 (Q4_0), then Haiku with --retrieve-uncited (ALL sentences judged) on 4 arms x 3 dev splits.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
BIN=$HOME/llama.cpp-lfm3/build-cuda/bin; R=reports/dev_judge_ret/README.txt
SPL=("msdev data/split_msdev.json data/moneyshow/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts")
run() {  # tag gguf gpu port
  CUDA_VISIBLE_DEVICES=$3 $BIN/llama-server -m $2 --jinja -ngl 99 -c 196608 -fa on -ctk q4_0 -ctv q4_0 --port $4 > logs/lfm3_devret_$1_server.log 2>&1 & SV=$!
  until curl -sf localhost:$4/v1/models >/dev/null; do sleep 3; kill -0 $SV 2>/dev/null || { echo "$1 server died" >> $R; return 1; }; done
  for S in "${SPL[@]}"; do read P SP TR <<< "$S"
    python3 eval/onepass_summary.py --url http://127.0.0.1:$4/v1 --model lfm3 --prose500 --max-tokens 1000 --split $SP --transcripts $TR --out runs/student/dev-$1-$P
  done; kill $SV; sleep 5; echo "GEN DONE $1" >> $R
}
run p500c runs/lfm3/p500c-Q4_0.gguf 0 8671 &
run p500c0 runs/lfm3/p500c0-Q4_0.gguf 1 8672 &
wait
for M in p500c p500c0 zs dpozs1; do for S in "${SPL[@]}"; do read P SP TR <<< "$S"
  python3 eval/judge_prose_tx.py --candidate runs/student/dev-$M-$P --judge-url haiku --judge-model haiku --parallel 4 --retrieve-uncited --split $SP --transcripts $TR --out reports/dev_judge_ret/tx_$M-$P.json 2>&1 | tail -1 >> $R
done; done
echo "$(date +%m-%d\ %H:%M) DEV RET DONE" >> $R
