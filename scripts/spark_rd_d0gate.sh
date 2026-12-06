#!/usr/bin/env bash
# 2026-11-10 stage D0 groundability gate: q38 contradiction judge on the raw rdt4 (notes-first) / rdt4c (student-only) targets, to compare with rdt2 (reports/spark/rdt2-*-q.json).
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub; R=reports/spark_rdd.txt
for X in "rdt4 ivod data/v2/transcripts" "rdt4 moneyshow data/moneyshow/transcripts" "rdt4c moneyshow data/moneyshow/transcripts"; do read T t tr <<< "$X"; D=runs/student/$T-$t; S=reports/spark/$T-$t
python3 -c "import json,os;json.dump({'heldout':[f[:-5] for f in os.listdir('$D')]},open('$S-split.json','w'))"
rm -rf $D-flat; python3 eval/flatten_sections.py $D $D-flat
python3 eval/judge_prose_tx.py --candidate $D-flat --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --retrieve-uncited --split $S-split.json --transcripts $tr --out $S-q.json 2>&1 | tail -n 1 | sed "s/^/$T-$t q38 /" >> $R
done; echo "D0GATE DONE" >> $R
