#!/usr/bin/env bash
# 2026-11-16 step 0 of round 5 (independent review, finding 1): contradiction judged on LINE-BOUNDED units, titles not judged.
# eval/judge_prose_tx.py removed the line breaks before splitting on 。: each "## title" was glued to the first sentence of its topic
# (28-33 % of the units of the compact format) and judged against the excerpt of that sentence alone; the 決定 / 待辦 items (no final 。)
# were glued into ONE unit of up to 7 claims; mobile-v2 had its list header and 3-11 % of its lines (no final 。) glued the same way.
# Here every report reports/v5_contr/NAME.json is redone as reports/v5_contr_lu/NAME.json with --strip-titles; a unit that does not
# change keeps its verdict (--reuse), only the changed units are judged (q38, port 8791, same prompt, same excerpt rule).
# Read with CONTR=reports/v5_contr_lu eval/arm_boot.py / eval/dp_boot.py. Restartable. usage: scripts/v5_nt_rejudge.sh "NAME-GLOB" ...
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/v5_nt.txt; D=reports/v5_contr_lu; mkdir -p $D; . scripts/v5_dp_sets.sh
set_of() { case $1 in
  ivlong|mslong|alilong) SP=data/v5long/split_$1.json; TR=data/v5long/transcripts;;
  *) dp_set $1;; esac; }
for pat in "$@"; do for f in reports/v5_contr/$pat.json; do [ -f "$f" ] || continue
  C=$(basename $f .json); O=$D/$C.json; [ -f $O ] && continue
  S=$(echo $C | grep -o "msdev\|q12\|ali20\|ivlong\|mslong\|alilong\|dpivod\|dpali\|dpa4" | head -n 1); set_of "$S" || { echo "$C: unknown set" >> $R; continue; }
  CAND=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['candidate'])" $f)
  python3 eval/judge_prose_tx.py --candidate $CAND --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel ${PAR:-4} --retrieve-uncited \
    --split $SP --transcripts $TR --strip-titles --reuse $f $(ls reports/v5_contr_nt/$C.json 2>/dev/null) --out $O 2>&1 | tail -n 1 | cut -c1-330 >> $R
done; done; echo "NT DONE $* $(date +%H:%M)" >> $R
