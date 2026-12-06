#!/usr/bin/env bash
# 2026-11-09 issue #1: RD training targets from the dpo3s pool (dpo2 samples): q38 regroups the union of supported sentences, then q38 and Haiku delete flagged sentences. Output runs/student/rdt1-DOMAIN-c2; verdicts reports/spark/rdt1-*.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub; T=${T:-rdt2}; LIM=${LIM:-0}
python3 distill/rd_regroup.py --union --limit $LIM --out-prefix $T --specs moneyshow:data/moneyshow/transcripts ivod:data/v2/transcripts alimeeting:data/alimeeting/transcripts aishell4:data/aishell4/transcripts | grep -v REJECT
for s in moneyshow:data/moneyshow/transcripts ivod:data/v2/transcripts alimeeting:data/alimeeting/transcripts aishell4:data/aishell4/transcripts; do t=${s%%:*}; tr=${s#*:}; D=runs/student/$T-$t; S=reports/spark/$T-$t
python3 -c "import json,os;json.dump({'heldout':[f[:-5] for f in os.listdir('$D')]},open('$S-split.json','w'))"
python3 eval/flatten_sections.py $D $D-flat
python3 eval/judge_prose_tx.py --candidate $D-flat --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --retrieve-uncited --split $S-split.json --transcripts $tr --out $S-q.json 2>&1 | tail -n 1
python3 distill/rd_filter.py $D $S-q.json $D-clean --max-drop 0.5 --transcripts $tr
python3 -c "import json,os;json.dump({'heldout':[f[:-5] for f in os.listdir('$D-clean')]},open('$S-csplit.json','w'))"
python3 eval/flatten_sections.py $D-clean $D-cf
python3 eval/judge_prose_tx.py --candidate $D-cf --judge-url haiku --judge-model haiku --parallel 4 --retrieve-uncited --split $S-csplit.json --transcripts $tr --out $S-h.json 2>&1 | tail -n 1
python3 distill/rd_filter.py $D-clean $S-h.json $D-c2 --max-drop 0.5
done; echo RDT1_DONE
