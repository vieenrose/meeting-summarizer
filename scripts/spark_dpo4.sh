#!/usr/bin/env bash
# 2026-11-09 dpo4 (round 4 of iterative on-policy DPO, same recipe as dpo3, from dpo3): 8 on-policy samples per training session from dpo2, judged by q38; pairs with coverage bonus 60 + chosen coverage >= rejected; DPO 2 epochs from dpo2 (peak val margin was epoch 1).
# Was: Spark self-distillation (RFT): 4 own samples per real training session with the spl2000 prompt, local 27B judge, best kept, SFT, eval on the 3 dev sets vs spl2000 (18/14/26 %, .78/.69/.89) and E4B OPD (11/12/12 %, .83/.98/.98).
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub PYTORCH_ALLOC_CONF=expandable_segments:True
PY=~/.venvs/lfm3/bin/python; W=/media/big-disk-2/spark; B=${2:?base HF dir}; BG=${3:?base gguf}; LC=$HOME/llama.cpp-lfm3; BIN=$LC/build-cuda/bin; R=reports/spark_rft.txt; T=${1:?tag}; LR="1500 至 2000"
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
q38() { CUDA_VISIBLE_DEVICES=1 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8791 --max-context 16384 --kv-capacity auto --max-concurrency 8 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/rft_q38.log 2>&1 & Q=$!
  until curl -sf localhost:8791/v1/models >/dev/null; do sleep 5; kill -0 $Q 2>/dev/null || { log "q38 died"; exit 1; }; done; }
spk() { CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m $1 --jinja -ngl 999 -c 262144 --parallel 4 --no-context-shift --reasoning off --port 8792 > logs/rft_srv.log 2>&1 & G=$!
  until curl -sf localhost:8792/v1/models >/dev/null; do sleep 3; kill -0 $G 2>/dev/null || { log "spark server died"; exit 1; }; done; }
if [ ! -s data/spark_dpo4_pairs.jsonl ]; then
  log "$T sampling + judging"; q38; spk $BG; SPECS=""
  for S in "moneyshow data/moneyshow/transcripts" "ivod data/v2/transcripts" "alimeeting data/alimeeting/transcripts" "aishell4 data/aishell4/transcripts"; do read D TR <<< "$S"
    for k in 0 1 2 3 4 5 6 7; do C=$T-$D-s$k
      python3 eval/onepass_summary.py --url http://127.0.0.1:8792/v1 --model spark --prose500f --len-range "$LR" --max-tokens 3000 --parallel 4 --temperature 0.7 --seed $((k+11)) --split data/split_rft_$D.json --transcripts $TR --out runs/student/${C}raw > logs/$C.out 2>&1
      python3 eval/trim_summary.py runs/student/${C}raw runs/student/$C --strip
      # judge on GPU1 while GPU0 samples the next set
      # one judge job at a time (rft1: up to 4 parallel jobs x 8 threads timed out the judge, sets left 0-50 % judged)
      [ -n "$JP" ] && wait $JP
      [ -s reports/spark/$C.json ] || { python3 eval/judge_prose_tx.py --candidate runs/student/$C --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 8 --retrieve-uncited --split data/split_rft_$D.json --transcripts $TR --out reports/spark/$C.json 2>&1 | tail -n 1 >> $R; } &
      JP=$!; J="$J $!"
    done; SPECS="$SPECS $D:$TR"
  done; kill $G; for j in $J; do wait $j; done; kill $Q; wait $Q 2>/dev/null
fi
python3 distill/spark_dpo_pairs.py data/spark_dpo4_pairs.jsonl --k 8 --prefix $T --cov-bonus 60 --cov-gate 0 $SPECS >> $R 2>&1 || { log "pairs failed"; exit 1; }
DB=$W/merged-dpo3 DE=2 bash scripts/spark_dpo2.sh dpo4 > logs/spark_dpo4.out 2>&1
log "dpo4 chain DONE"
