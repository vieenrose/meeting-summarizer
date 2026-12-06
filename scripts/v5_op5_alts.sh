#!/usr/bin/env bash
# 2026-11-16 round 5 (docs/v5-round5-plan.md §3.3): alternatives for the contradicted / unsupported units of every judged on-policy
# rollout, as the reports of scripts/v5_op5_contr.sh arrive. Per report: 10 units WITHOUT prefilter (gate G1 sample, ~200 units over
# the 20 reports), then the rest with --prefilter (only the alternatives the pair filters could keep are judged: q38 is the bottleneck).
# Uses the second q38 (port 8792) as soon as it answers. Resumable (v5_op5_alts.py skips written keys; a report is done once logged).
# usage: [BOLT=http://127.0.0.1:8798] [OUT=data/v5/op5_alts.jsonl] [NREP=20] scripts/v5_op5_alts.sh
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
TAG=op5; D=reports/v5_contr_lu; OUT=${OUT:-data/v5/op5_alts.jsonl}; R=reports/v5_${TAG}_alts.txt; BOLT=${BOLT:-http://127.0.0.1:8798}; NREP=${NREP:-20}; JR=reports/v5_${TAG}_contr.txt
echo "$(date +%H:%M) op5 ALTS start bolt $BOLT" >> $R
while :; do
  for C in $(grep -o "runs/v5parts/$TAG-[a-zA-Z0-9]*-s[0-9]*:" $JR 2>/dev/null | sed 's|runs/v5parts/||; s|:$||'); do
    grep -q "^$C alts done" $R && continue; [ -f $D/$C.json ] || continue
    d=$(echo $C | cut -d- -f2); s=${C##*-s}; J=http://127.0.0.1:8791/v1; curl -sf -m 5 http://127.0.0.1:8792/v1/models > /dev/null && J=http://127.0.0.1:8792/v1
    A="$OUT --doms $d --seeds $s --bolt $BOLT --judge $J --verdict contradicted,unsupported"
    python3 distill/v5_op5_alts.py $A --limit 10 2>&1 | tail -n 1 | cut -c1-220 >> $R
    python3 distill/v5_op5_alts.py $A --prefilter 2>&1 | tail -n 1 | cut -c1-220 >> $R
    echo "$C alts done $(date +%H:%M) judge $J rows $(wc -l < $OUT)" >> $R
  done
  [ "$(grep -c " alts done" $R)" -ge $NREP ] && break
  sleep 120
done; echo "$TAG ALTS DONE $(date +%H:%M)" >> $R
