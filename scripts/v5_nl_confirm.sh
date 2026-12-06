#!/usr/bin/env bash
# 2026-11-16 confirmation of the "no lists" variant (docs/review-2026-11-16.md §7.8): d3 coverage of
#   g0mcNL-n32k (dev), ps3ncNLL-n32k (long sets), mobile-v2 cut to the same lengths (eval/len_equal.py), mobile-v2 long (full length, last: may OOM).
# usage: scripts/v5_nl_confirm.sh [GPU=0]   -> reports/dev_d3/*.json, log lines "d3 ..." on stdout
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub; G=${1:-0}; S=runs/student; D=reports/dev_d3
t() { for s in 1 2 3 4; do echo -n "$S/$1-$2-s$s "; done; }
A=""; for d in msdev q12 ali20; do
  python3 eval/len_equal.py $S/s5-$d-e4bOPD $S/mv2eqG0-$d $(t g0mc-n32k $d) | tail -n 1
  python3 eval/len_equal.py $S/s5-$d-e4bOPD $S/mv2eqG0NL-$d $(t g0mcNL-n32k $d) | tail -n 1
  for s in 1 2 3 4; do A="$A data/qa_s40_cal/$d $S/g0mcNL-n32k-$d-s$s $D/g0mcNL-n32k-$d-s$s.json"; done
  for v in u r1 r2; do for p in mv2eqG0 mv2eqG0NL; do A="$A data/qa_s40_cal/$d $S/$p-$d-$v $D/$p-$d-$v.json"; done; done
done
echo "== dev"; CUDA_VISIBLE_DEVICES=$G ~/.venvs/d3/bin/python eval/qa_score_d3.py $A 2>&1 | grep "^d3\|out of memory"
A=""; for d in mslong alilong ivlong; do
  for s in 1 2 3 4; do A="$A data/v5long/qa_$d $S/ps3ncNLL-n32k-$d-s$s $D/ps3ncNLL-n32k-$d-s$s.json"; done
  [ -d $S/s5-$d-e4bOPD ] || continue
  python3 eval/len_equal.py $S/s5-$d-e4bOPD $S/mv2eqL-$d $(t ps3ncL-n32k $d) | tail -n 1
  python3 eval/len_equal.py $S/s5-$d-e4bOPD $S/mv2eqNLL-$d $(t ps3ncNLL-n32k $d) | tail -n 1
  for v in u r1 r2; do for p in mv2eqL mv2eqNLL; do A="$A data/v5long/qa_$d $S/$p-$d-$v $D/$p-$d-$v.json"; done; done
done
echo "== long"; PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$G ~/.venvs/d3/bin/python eval/qa_score_d3.py $A --qchunk 5 2>&1 | grep "^d3\|out of memory"
A=""; for d in mslong alilong ivlong; do [ -d $S/s5-$d-e4bOPD ] && A="$A data/v5long/qa_$d $S/s5-$d-e4bOPD $D/s5-$d-e4bOPD.json"; done
echo "== mobile-v2 long, full length"; PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$G ~/.venvs/d3/bin/python eval/qa_score_d3.py $A --qchunk 5 2>&1 | grep "^d3\|out of memory"
echo "NL CONFIRM DONE $(date +%H:%M)"
