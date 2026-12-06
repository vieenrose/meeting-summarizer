#!/usr/bin/env bash
# 2026-11-04 Q4 fidelity check: same p500c arms in BF16 GGUF on the selection split.
# Same recipe as post2.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
PY=~/.venvs/lfm3/bin/python; B=/media/big-disk-2/lfm3/LFM3-1.7B; W=/media/big-disk-2/lfm3; LC=$HOME/llama.cpp-lfm3; BIN=$LC/build-cuda/bin; R=reports/lfm3_p500_post4.txt
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
mkdir -p runs/lfm3
gen() {  # tag gguf gpu port
  CUDA_VISIBLE_DEVICES=$3 $BIN/llama-server -m $2 --jinja -ngl 99 -c 196608 -fa on -ctk q4_0 -ctv q4_0 --port $4 > logs/lfm3_post2_$1.log 2>&1 & SV=$!
  until curl -sf localhost:$4/v1/models >/dev/null; do sleep 3; kill -0 $SV 2>/dev/null || { log "$1 server died"; return 1; }; done
  for S in "ms data/moneyshow/transcripts" "ali data/alimeeting/transcripts" "ivod data/v2/transcripts"; do read P TR <<< "$S"
    python3 eval/onepass_summary.py --url http://127.0.0.1:$4/v1 --model lfm3 --prose500 --max-tokens 1000 --split reports/p500sel/sel_$P.json --transcripts $TR --out runs/student/s6-sel-$P-$1
  done; kill $SV; sleep 5
  for S in "ms data/moneyshow/transcripts" "ali data/alimeeting/transcripts" "ivod data/v2/transcripts"; do read P TR <<< "$S"
    python3 eval/judge_prose_tx.py --candidate runs/student/s6-sel-$P-$1 --judge-url haiku --judge-model haiku --parallel 8 \
      --split reports/p500sel/sel_$P.json --transcripts $TR --out reports/p500sel/selres_$P-$1.json 2>&1 | tail -1 | tee -a $R
  done; log "EVAL DONE $1"
}
gen p500c-bf16 $W/p500c-bf16.gguf 0 8651 &
gen p500c0-bf16 $W/p500c0-bf16.gguf 1 8652 &
wait $(jobs -p)
log "POST4 DONE"
