#!/usr/bin/env bash
# 2026-11-05 step 0 of plans/lfm3_onepass_p500.md §14: 500F on the 3 dev domains, k=3 seeds, zero-shot QAD Q4_0 vs p500f1 Q4_0,
# same judge; one arm judged twice for test-retest. Report: reports/lfm3_dev500f.txt, verdicts: reports/dev_500f/.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
BIN=$HOME/llama.cpp-lfm3/build-cuda/bin; R=reports/lfm3_dev500f.txt; mkdir -p reports/dev_500f
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
SPL=("msdev data/split_msdev.json data/moneyshow/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts")
gen() {  # tag gguf gpu port
  CUDA_VISIBLE_DEVICES=$3 $BIN/llama-server -m $2 --jinja -ngl 99 -c 196608 -fa on -ctk q4_0 -ctv q4_0 --parallel 2 --port $4 > logs/lfm3_dev500f_$1.log 2>&1 & local SV=$!
  until curl -sf localhost:$4/v1/models >/dev/null; do sleep 3; kill -0 $SV 2>/dev/null || { log "$1 server died"; return 1; }; done
  for s in 1 2 3; do for S in "${SPL[@]}"; do read P SP TR <<< "$S"
    python3 eval/onepass_summary.py --url http://127.0.0.1:$4/v1 --model lfm3 --prose500f --max-tokens 1000 --parallel 2 --seed $s \
      --split $SP --transcripts $TR --out runs/student/d5f-$1-$P-s$s > /dev/null 2>&1
  done; done; kill $SV; wait $SV; log "GEN DONE $1"
}
gen zs runs/lfm3_screen/models/LFM3-1.7B-QAD-Q4_0.gguf 0 8681 & A=$!
gen p500f1 runs/lfm3/p500f1-Q4_0.gguf 1 8682 & B=$!
wait $A $B
judge() {  # candidate split transcripts out
  python3 eval/judge_prose_tx.py --candidate $1 --judge-url haiku --judge-model haiku --parallel 4 --retrieve-uncited \
    --split $2 --transcripts $3 --out $4 2>&1 | tail -n 1 >> $R
}
for M in zs p500f1; do for s in 1 2 3; do for S in "${SPL[@]}"; do read P SP TR <<< "$S"
  judge runs/student/d5f-$M-$P-s$s $SP $TR reports/dev_500f/tx_$M-$P-s$s.json
done; done; done
for S in "${SPL[@]}"; do read P SP TR <<< "$S"
  judge runs/student/d5f-p500f1-$P-s1 $SP $TR reports/dev_500f/retest_p500f1-$P-s1.json
done
log "DEV500F DONE"
