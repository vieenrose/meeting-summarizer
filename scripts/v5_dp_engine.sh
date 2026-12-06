#!/usr/bin/env bash
# 2026-11-17 deployment reading of a mobile checkpoint (docs/v5-qat-plan.md §6): dev+ through the real int8 engine
# (tools/litert_fused mfa_engine, fused graph, CPU) = what the phone runs: NO grammar (the "grammar" field of the client is ignored by
# eval/mfa_server.py) and the engine's own sampler (temperature, top-k 64, top-p 0.95; no DRY / repeat penalty).
# Same client, prompt, format, budgets, merge and shape report as scripts/v5_dp_sim.sh; generation only: judge with scripts/v5_dp_contr.sh TAG.
# usage: scripts/v5_dp_engine.sh TAG UNPACKED_DIR FUSED_M65537_TFLITE WCACHE TOKENIZER [SEEDS="1"] [PORT=8799] [SETS="dpali dpa4 dpivod"] [N=32]
# env: WORKERS (3), THREADS (9), CTX (36864), ENGINE (64k build)
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub KMP_BLOCKTIME=0
export RD_SENT_CHARS=36 RD_LO_FLOOR=2 RD_MEET_TOPICS=3,6 RD_LEN_A=500 RD_LEN_B=250 RD_PART_FLOOR=300 RD_LEN_CAP=1200
unset RD_CARRY RD_PLAN_TOPICS RD_PLAN_RANGE RD_HEAD_RANGE RD_SPREAD RD_SPREAD_TOPICS RD_PLAN_SPREAD RD_LEN_FILE RD_LEN_SCALE
TAG=$1; DIR=$2; MAIN=$3; WC=$4; TOK=$5; SEEDS=${6:-1}; PORT=${7:-8799}; SETS=${8:-dpali dpa4 dpivod}; N=${9:-32}; R=reports/v5_dp.txt
W=${WORKERS:-3}; ENGINE=${ENGINE:-/home/luigi/.claude/jobs/c489e4e2/tmp/mfa64k/build/mfa_engine}
. scripts/v5_dp_sets.sh; mkdir -p logs/rdb
echo "$(date +%H:%M) $TAG start (int8 engine, no grammar): main $MAIN seeds $SEEDS sets $SETS n${N}k workers $W x ${THREADS:-9} threads" >> $R
python3 eval/mfa_server.py --engine $ENGINE --dir $DIR --main $MAIN --fused --weight-cache $WC --magic 65537 --ctx ${CTX:-36864} \
  --workers $W --threads ${THREADS:-9} --tokenizer $TOK --port $PORT --log-prefix logs/rdb/srv_v5eng_$TAG > logs/rdb/srv_v5eng_$TAG.log 2>&1 & S=$!
until curl -sf localhost:$PORT/v1/models >/dev/null; do sleep 3; kill -0 $S 2>/dev/null || { echo "$TAG server died" >> $R; exit 1; }; done
for s in $SEEDS; do for d in $SETS; do
  dp_set $d; P=data/v5/n${N}k/$d; B=$P/budget_$TAG.json; C=$TAG-n${N}k-$d-s$s
  python3 distill/v5_budget_merge.py budget $P $TR $B > /dev/null
  RD_LEN_FILE=$B python3 eval/onepass_summary.py --url http://127.0.0.1:$PORT/v1 --model bolt --prose-rd --rd-plan --rd-grammar --max-tokens 3000 --parallel $W --seed $s --split ${SPLIT:-$P/split.json} --transcripts $P/transcripts --out runs/v5parts/$C > logs/rdb/$C.out 2>&1
  python3 distill/v5_budget_merge.py merge $P runs/v5parts/$C runs/student/$C > /dev/null
  echo "$(date +%H:%M) $(python3 eval/rd_shape.py $TR $C)" >> $R
done; done
for c in $(pgrep -P $S); do kill $c 2>/dev/null; done; kill $S; wait $S 2>/dev/null
echo "$TAG GEN DONE $(date +%H:%M)" >> $R
