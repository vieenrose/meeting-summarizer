#!/usr/bin/env bash
# 2026-11-12 dev evaluation of a Bolt LoRA: adapter -> GGUF LoRA on the Q4_K_M base (llama-server --lora), same sampling as the
# bolt4gb-* baseline, d3-turbo score (fast, paired with the baseline's d3 score). q38 thinking stays the final evaluation.
# Usage: bolt_dpo_eval.sh TAG ADAPTER_DIR "msdev ali20 q12" "1 2 3 4" [PORT]
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500
TAG=$1; AD=$2; DOMS=$3; SEEDS=$4; PORT=${5:-8797}; R=reports/bolt_dpo_eval.txt
LL=$HOME/llama.cpp-lfm3; M=/media/big-disk-2/bolt4gb/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf; G=$AD/lora.gguf
[ -s $G ] || ~/.venvs/vllm/bin/python $LL/convert_lora_to_gguf.py --base /home/luigi/models/bolt-bf16 --outtype f16 --outfile $G $AD > logs/lora_gguf_$TAG.log 2>&1 || { echo "$TAG lora gguf failed" >> $R; exit 1; }
CUDA_VISIBLE_DEVICES=0 $LL/build-cuda/bin/llama-server -m $M --lora $G --jinja -ngl 999 -c 0 --parallel 1 --no-context-shift --reasoning off --port $PORT > logs/rdb/srv_$TAG.log 2>&1 & S=$!
until curl -sf localhost:$PORT/v1/models >/dev/null; do sleep 3; kill -0 $S 2>/dev/null || { echo "$TAG server died" >> $R; exit 1; }; done
A=""
for s in $SEEDS; do for d in $DOMS; do
  case $d in msdev) SP=data/split_msdev.json; TR=data/moneyshow/transcripts;; q12) SP=data/split_rt_quick12.json; TR=data/v2/transcripts;; ali20) SP=data/split_ali20.json; TR=data/alimeeting/transcripts;; esac
  C=$TAG-$d-s$s
  python3 eval/onepass_summary.py --url http://127.0.0.1:$PORT/v1 --model bolt --prose-rd --rd-plan --rd-grammar --max-tokens 3000 --parallel 1 --seed $s --split $SP --transcripts $TR --out runs/student/$C > logs/rdb/$C.out 2>&1
  echo "$(date +%H:%M) $(python3 eval/rd_shape.py $TR $C)" >> $R
  A="$A data/qa_s40_cal/$d runs/student/$C reports/dev_d3/$C.json"
done; done; kill $S; wait $S 2>/dev/null
mkdir -p reports/dev_d3
CUDA_VISIBLE_DEVICES=0 ~/.venvs/d3/bin/python eval/qa_score_d3.py $A >> $R 2>&1
echo "$TAG EVAL DONE $(date +%H:%M)" >> $R
