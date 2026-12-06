#!/usr/bin/env bash
# 2026-11-16 mobile-v2 on ivlong (ready 14:00, after scripts/v5_nt_queue2.sh had passed): q38 judgement in line-bounded units,
# mobile-v2 cut to Bolt's length (with / without lists) + d3 = coverage at equal length. usage: scripts/v5_ivlong_mv2.sh [GPU=0]
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub; G=${1:-0}; S=runs/student; D=reports/dev_d3; d=ivlong
t() { for s in 1 2 3 4; do echo -n "$S/$1-$d-s$s "; done; }
python3 eval/len_equal.py $S/s5-$d-e4bOPD $S/mv2eqL-$d $(t ps3ncL-n32k) | tail -n 1
python3 eval/len_equal.py $S/s5-$d-e4bOPD $S/mv2eqNLL-$d $(t ps3ncNLL-n32k) | tail -n 1
A=""; for v in u r1 r2; do for p in mv2eqL mv2eqNLL; do A="$A data/v5long/qa_$d $S/$p-$d-$v $D/$p-$d-$v.json"; done; done
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$G ~/.venvs/d3/bin/python eval/qa_score_d3.py $A --qchunk 5 2>&1 | grep "^d3\|out of memory"
O=reports/v5_contr_lu/q38-s5-$d-e4bOPD.json
[ -f $O ] || python3 eval/judge_prose_tx.py --candidate $S/s5-$d-e4bOPD --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --retrieve-uncited \
    --split data/v5long/split_$d.json --transcripts data/v5long/transcripts --strip-titles --out $O 2>&1 | tail -n 1
echo "IVLONG MV2 DONE $(date +%H:%M)"
