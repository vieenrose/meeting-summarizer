#!/usr/bin/env bash
# 2026-11-16 #80 FROZEN final test, mobile-v2 side (docs/v5-final-test.md). Each domain is judged by q38 (port 8791, same command as Bolt) as soon as
# scripts/mv2_test.sh has written it; after the Bolt side is done: mobile-v2 cut to the length of Bolt (eval/len_equal.py) and d3 coverage (GPU0).
# Metrics go to logs/v5_final_mv2.log; the report has only counts.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
S=runs/student; D=reports/dev_d3; C=reports/v5_contr_lu; R=reports/v5_final.txt; L=logs/v5_final_mv2.log; . scripts/v5_dp_sets.sh
for x in ms a4 ali ivod; do d=t$x; dp_set $d
  until grep -q " $d DONE\|serve failed" reports/mv2_test.txt; do sleep 120; done
  [ -f $C/q38-s5-$d-e4bOPD.json ] || python3 eval/judge_prose_tx.py --candidate $S/s5-$d-e4bOPD --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --retrieve-uncited \
    --split $SP --transcripts $TR --strip-titles --out $C/q38-s5-$d-e4bOPD.json >> $L 2>&1
  echo "$(date +%H:%M) mv2 $d files $(ls $S/s5-$d-e4bOPD/*.json 2>/dev/null | wc -l) judged $([ -f $C/q38-s5-$d-e4bOPD.json ] && echo yes || echo no)" >> $R
done
until grep -q "BOLT FINAL DONE" $R; do sleep 120; done
until grep -q "^TEST QA DONE" reports/v5_test_qa.txt; do sleep 60; done
A=""; B=""; for x in ms a4 ali ivod; do d=t$x; dp_set $d; [ -d $S/s5-$d-e4bOPD ] || continue
  python3 eval/len_equal.py $S/s5-$d-e4bOPD $S/mv2eqT-$d $(for s in 1 2 3 4; do echo -n "$S/g0mcTNL-n32k-$d-s$s "; done) | tail -n 1 >> $L
  for v in u r1 r2; do A="$A $TQD $S/mv2eqT-$d-$v $D/mv2eqT-$d-$v.json"; done; B="$B $TQD $S/s5-$d-e4bOPD $D/s5-$d-e4bOPD.json"
done
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 ~/.venvs/d3/bin/python eval/qa_score_d3.py $A --qchunk 5 >> $L 2>&1
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 ~/.venvs/d3/bin/python eval/qa_score_d3.py $B --qchunk 5 >> $L 2>&1
echo "$(date +%H:%M) MV2 FINAL DONE eq d3 $(ls $D/mv2eqT-t*.json 2>/dev/null | wc -l)/12 full d3 $(ls $D/s5-t*-e4bOPD.json 2>/dev/null | wc -l)/4" >> $R
