#!/usr/bin/env bash
# 2026-11-17 QAT gate G3 (docs/v5-qat-plan.md §5): one mobile checkpoint on dev+ through the int8 path = eval/sim_int8_server.py
# (PyTorch simulator of the phone graph, G0 parity 89 % vs the host engine) instead of llama-server. Same client, format, budgets,
# merge and shape report as scripts/v5_dp_eval.sh; generation only: judge afterwards with scripts/v5_dp_contr.sh TAG.
# usage: PLMP=in,out [BTAG=x] scripts/v5_dp_sim.sh TAG MOBILE_CKPT_DIR [SEEDS="1 2"] [PORT=8797] [GPU=0] [SETS="dpivod dpali dpa4"] [N=32]
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
export RD_SENT_CHARS=36 RD_LO_FLOOR=2 RD_MEET_TOPICS=3,6 RD_LEN_A=500 RD_LEN_B=250 RD_PART_FLOOR=300 RD_LEN_CAP=1200
unset RD_CARRY RD_PLAN_TOPICS RD_PLAN_RANGE RD_HEAD_RANGE RD_SPREAD RD_SPREAD_TOPICS RD_PLAN_SPREAD RD_LEN_FILE RD_LEN_SCALE
TAG=$1; M=$2; SEEDS=${3:-1 2}; PORT=${4:-8797}; GPU=${5:-0}; SETS=${6:-dpivod dpali dpa4}; N=${7:-32}; R=reports/v5_dp.txt
[ -n "$PLMP" ] || { echo "PLMP=in,out required (PLMP calib line of the injector log)" >&2; exit 1; }
. scripts/v5_dp_sets.sh; mkdir -p logs/rdb; U=${BTAG:-$TAG}
echo "$(date +%H:%M) $TAG start (int8 simulator): ckpt $M plmp $PLMP seeds $SEEDS sets $SETS n${N}k gpu $GPU" >> $R
PYTHONPATH= PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$GPU ~/.venvs/vllm/bin/python eval/sim_int8_server.py --ckpt $M --plmp $PLMP --port $PORT ${SIMOPT:-} > logs/rdb/srv_v5sim_$U.log 2>&1 & S=$!
until curl -sf localhost:$PORT/v1/models >/dev/null; do sleep 3; kill -0 $S 2>/dev/null || { echo "$TAG server died" >> $R; exit 1; }; done
for s in $SEEDS; do for d in $SETS; do
  dp_set $d; P=data/v5/n${N}k/$d; B=$P/budget_$U.json; C=$TAG-n${N}k-$d-s$s
  python3 distill/v5_budget_merge.py budget $P $TR $B > /dev/null
  RD_LEN_FILE=$B python3 eval/onepass_summary.py --url http://127.0.0.1:$PORT/v1 --model bolt --prose-rd --rd-plan --rd-grammar --max-tokens 3000 --parallel 1 --seed $s --split ${SPLIT:-$P/split.json} --transcripts $P/transcripts --out runs/v5parts/$C > logs/rdb/$C.out
  python3 distill/v5_budget_merge.py merge $P runs/v5parts/$C runs/student/$C > /dev/null
  echo "$(date +%H:%M) $(python3 eval/rd_shape.py $TR $C)" >> $R
done; done; kill $S; wait $S 2>/dev/null
echo "$U SIM GEN DONE $(date +%H:%M)" >> $R
# v5_dp_contr.sh TAG stops on "^TAG GEN DONE": written here for a single instance; with BTAG (several instances of one TAG, one per GPU)
# the caller writes it once every instance has logged its "BTAG SIM GEN DONE"
[ -n "$BTAG" ] || echo "$TAG GEN DONE $(date +%H:%M)" >> $R
