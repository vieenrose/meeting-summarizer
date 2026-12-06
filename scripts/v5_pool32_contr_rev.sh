#!/usr/bin/env bash
# 2026-11-13 second q38 judge (GPU0, port 8792): pool32 runs in reverse order, skipping runs already judged or taken.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/v5_pool32_contr.txt
until curl -sf localhost:8792/v1/models >/dev/null; do sleep 5; done
for C in $(grep -o "pool32-[a-zA-Z0-9]*-s[0-9]* done" reports/v5_pool32.txt | cut -d' ' -f1 | tac); do
  O=reports/v5_contr/$C.json; [ -f $O ] && continue
  pgrep -af "judge_prose_tx.py --candidate runs/v5parts/$C " >/dev/null && break   # met the other judge
  d=$(echo $C | cut -d- -f2); P=data/v5/n32k/$d
  python3 eval/judge_prose_tx.py --candidate runs/v5parts/$C --judge-url http://127.0.0.1:8792/v1 --judge-model q38 --parallel 4 --retrieve-uncited --split $P/split.json --transcripts $P/transcripts --out $O 2>&1 | tail -1 >> $R
done; echo "REV JUDGE DONE" >> $R
