#!/usr/bin/env bash
# 2026-11-13 v5 step 4: q38 per-sentence contradiction (GPU1, port 8791) on each finished pool32 run, judged against its part transcript.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/v5_pool32_contr.txt; mkdir -p reports/v5_contr
while :; do
  for C in $(grep -o "pool32-[a-zA-Z0-9]*-s[0-9]* done" reports/v5_pool32.txt | cut -d' ' -f1); do
    O=reports/v5_contr/$C.json; [ -f $O ] && continue
    d=$(echo $C | cut -d- -f2); P=data/v5/n32k/$d
    python3 eval/judge_prose_tx.py --candidate runs/v5parts/$C --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --retrieve-uncited --split $P/split.json --transcripts $P/transcripts --out $O 2>&1 | tail -1 >> $R
  done
  grep -q "POOL32 DONE" reports/v5_pool32.txt && [ $(ls reports/v5_contr/pool32-*.json 2>/dev/null | wc -l) -ge $(grep -c "pool32-.* done" reports/v5_pool32.txt) ] && break
  sleep 120
done; echo "POOL32 CONTR DONE" >> $R
