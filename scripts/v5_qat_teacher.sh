#!/usr/bin/env bash
# 2026-11-16 QAT round (LiteRT-LM + ML Drift target): the float candidate g0m (Q4_K_M, the evaluated build) writes its own
# summaries on the training pool, frozen compact format, T 0.2 = the deployment distribution. These are the self-distillation
# targets of the mobile-grid QAT (teacher logits come from the float HF weights). No dev / test set is read here.
# usage: scripts/v5_qat_teacher.sh SEED [PORT] [GPU]
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
export RD_SENT_CHARS=36 RD_LO_FLOOR=2 RD_MEET_TOPICS=3,6 RD_LEN_A=500 RD_LEN_B=250 RD_PART_FLOOR=300 RD_LEN_CAP=1200
unset RD_CARRY RD_PLAN_TOPICS RD_PLAN_RANGE RD_HEAD_RANGE RD_SPREAD RD_SPREAD_TOPICS RD_PLAN_SPREAD RD_LEN_FILE RD_LEN_SCALE
s=$1; PORT=${2:-8785}; GPU=${3:-0}; M=/media/big-disk-2/v5g0/g0m-q4km.gguf; R=reports/v5_qat.txt; LL=$HOME/llama.cpp-lfm3
CUDA_VISIBLE_DEVICES=$GPU $LL/build-cuda/bin/llama-server -m $M --jinja -ngl 999 -c 0 --parallel 1 --no-context-shift --reasoning off --port $PORT > logs/rdb/srv_v5qat_t$s.log 2>&1 & S=$!
until curl -sf localhost:$PORT/v1/models >/dev/null; do sleep 3; kill -0 $S 2>/dev/null || { echo "qat teacher s$s server died" >> $R; exit 1; }; done
for d in moneyshow aishell4 alimeeting ivod ivodL60k; do
  case $d in moneyshow) TR=data/moneyshow/transcripts;; aishell4) TR=data/aishell4/transcripts;; alimeeting) TR=data/alimeeting/transcripts;; ivod) TR=data/v2/transcripts;; ivodL60k) TR=data/v2/transcripts_t60k;; esac
  P=data/v5/n32k/$d; B=$P/budget_qat.json; C=qatT-$d-s$s
  [ -f $B ] || python3 distill/v5_budget_merge.py budget $P $TR $B > /dev/null
  RD_LEN_FILE=$B python3 eval/onepass_summary.py --url http://127.0.0.1:$PORT/v1 --model bolt --prose-rd --rd-plan --rd-grammar --max-tokens 3000 --parallel 1 --seed $s --split $P/split.json --transcripts $P/transcripts --out runs/v5parts/$C > logs/rdb/$C.out 2>&1
  echo "$(date +%H:%M) $C done $(ls runs/v5parts/$C | wc -l) parts" >> $R
done; kill $S; wait $S 2>/dev/null
echo "QAT TEACHER s$s DONE $(date +%H:%M)" >> $R
