#!/usr/bin/env bash
# 2026-11-16 q38 contradiction (port 8791) of every merged dev+ run of TAG listed in reports/v5_dp.txt, until "TAG GEN DONE".
# Line-bounded units, titles not judged (--strip-titles, 2026-11-16 review finding 1) -> reports/v5_contr_lu (read with CONTR=reports/v5_contr_lu).
# usage: scripts/v5_dp_contr.sh TAG   (started by v5_dp_eval.sh; safe to restart: judged runs are skipped)
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
JURL=${JURL:-http://127.0.0.1:8791/v1}; TAG=$1; G=reports/v5_dp.txt; R=reports/v5_dp_contr.txt; D=reports/v5_contr_lu; mkdir -p $D; . scripts/v5_dp_sets.sh
runs() { grep -o "shape $TAG-n[0-9]*k-[a-z0-9]*-s[0-9]*" $G 2>/dev/null | cut -d' ' -f2 | sort -u; }
while :; do
  for C in $(runs); do
    O=$D/$C.json; [ -f $O ] && continue
    x=${C%-s*}; dp_set ${x##*-} || continue
    python3 eval/judge_prose_tx.py --candidate runs/student/$C --judge-url $JURL --judge-model q38 --parallel ${PAR:-4} --retrieve-uncited --split $SP --transcripts $TR --strip-titles --out $O 2>&1 | tail -n 1 >> $R
  done
  grep -q "^$TAG GEN DONE\|^$TAG server died" $G 2>/dev/null && [ -z "$(for C in $(runs); do [ -f $D/$C.json ] || echo x; done)" ] && break
  sleep 60
done; echo "$TAG CONTR DONE $(date +%H:%M)" >> $R
