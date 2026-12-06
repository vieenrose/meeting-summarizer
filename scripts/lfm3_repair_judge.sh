#!/bin/bash
# After scripts/lfm3_repair.sh: Haiku re-checks each repaired draft, then builds the masked DPO rows and prints their loss spans.
cd "$(dirname "$0")/.."; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub; T=${T:-p500f1}; S=${S:-s1}; L=logs/lfm3_repair.out
until grep -q "REPAIR DONE" $L; do sleep 60; done
J() { python3 eval/judge_prose_tx.py --candidate runs/student/rep-$T-$1-$S --judge-url haiku --judge-model haiku --parallel 4 \
      --retrieve-uncited --split $2 --transcripts $3 --out reports/onpol_$T/rep_$1-$S.json; }
J ms data/split_1ptrain_ms.json data/moneyshow/transcripts & a=$!
J ali data/split_1ptrain_ali.json data/alimeeting/transcripts & b=$!
J a4a data/split_a4train_a.json data/aishell4/transcripts & c=$!
J a4b data/split_a4train_b.json data/aishell4/transcripts & d=$!
J ivod data/split_1ptrain_ivod.json data/v2/transcripts & e=$!
wait $a; A=$?; wait $b; B=$?; wait $c; C=$?; wait $d; D=$?; wait $e; E=$?; [ $((A+B+C+D+E)) = 0 ] || { echo "REPAIR JUDGE FAILED"; exit 1; }; echo "REPAIR JUDGE DONE"
python3 distill/masked_pairs.py data/masked_$T.jsonl --tag $T --seeds $S
~/.venvs/lfm3/bin/python distill/dpo_masked.py --base "${BASE:?}" --rows data/masked_$T.jsonl --out /dev/null --check
[ -s data/masked_$T.jsonl ] && echo "MASKED READY" || echo "MASKED FAILED"
