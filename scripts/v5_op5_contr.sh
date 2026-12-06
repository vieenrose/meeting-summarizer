#!/usr/bin/env bash
# 2026-11-16 round 5: q38 per-sentence verdicts (GPU1, port 8791) on each finished on-policy pool run, against its part transcript.
# Line-bounded units, titles not judged (--strip-titles) -> reports/v5_contr_lu, as every evaluation since the 2026-11-16 review.
# usage: [TAG=op5] [N=32] [NGEN=1] scripts/v5_op5_contr.sh      (NGEN = number of v5_op5_gen.sh instances to wait for)
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
TAG=${TAG:-op5}; N=${N:-32}; NGEN=${NGEN:-1}; G=reports/v5_$TAG.txt; R=reports/v5_${TAG}_contr.txt; D=reports/v5_contr_lu; JURL=${JURL:-http://127.0.0.1:8791/v1}; mkdir -p $D
while :; do
  for C in $(grep -o "$TAG-[a-zA-Z0-9]*-s[0-9]* done" $G 2>/dev/null | cut -d' ' -f1); do
    O=$D/$C.json; [ -f $O ] && continue
    d=$(echo $C | cut -d- -f2); P=data/v5/n${N}k/$d
    python3 eval/judge_prose_tx.py --candidate runs/v5parts/$C --judge-url $JURL --judge-model q38 --parallel ${PAR:-4} --retrieve-uncited --split $P/split.json --transcripts $P/transcripts --strip-titles --out $O 2>&1 | tail -1 >> $R
  done
  [ "$(grep -c "$TAG GEN DONE" $G 2>/dev/null)" -ge $NGEN ] && [ -z "$(for C in $(grep -o "$TAG-[a-zA-Z0-9]*-s[0-9]* done" $G | cut -d' ' -f1); do [ -f $D/$C.json ] || echo x; done)" ] && break
  sleep 120
done; echo "$TAG CONTR DONE $(date +%H:%M)" >> $R
