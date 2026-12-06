#!/usr/bin/env bash
# 2026-11-16 Arm 2 (best-of-8): judge pool32 seeds 5-8 as they finish (copy of v5_pool32_contr.sh, ends on 2nd POOL32 DONE).
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/v5_pool32_contr.txt
while :; do
  for C in $(grep -o "pool32-[a-zA-Z0-9]*-s[5-8] done" reports/v5_pool32.txt | cut -d' ' -f1); do
    O=reports/v5_contr/$C.json; [ -f $O ] && continue
    d=$(echo $C | cut -d- -f2); P=data/v5/n32k/$d
    python3 eval/judge_prose_tx.py --candidate runs/v5parts/$C --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --retrieve-uncited --split $P/split.json --transcripts $P/transcripts --out $O 2>&1 | tail -1 >> $R
  done
  [ $(grep -c "POOL32 DONE" reports/v5_pool32.txt) -ge 2 ] && [ $(ls reports/v5_contr/pool32-*-s[5-8].json 2>/dev/null | wc -l) -ge 20 ] && break
  sleep 120
done; echo "POOL32 S58 CONTR DONE $(date +%H:%M)" >> $R
