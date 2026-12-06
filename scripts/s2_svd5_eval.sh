#!/usr/bin/env bash
# 2026-11-16 S2: pruned dev runs svd5 (a1 step148, thr 0.5): merge, d3 coverage (GPU0 after b1), q38 re-judge (GPU1 server).
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/s2/svd5.txt; A=""
while kill -0 2268110 2>/dev/null; do sleep 60; done
for d in msdev q12 ali20; do
  case $d in msdev) TR=data/moneyshow/transcripts; S=data/split_msdev.json;; q12) TR=data/v2/transcripts; S=data/split_rt_quick12.json;; ali20) TR=data/alimeeting/transcripts; S=data/split_ali20.json;; esac
  P=data/v5/n32k/$d
  for s in 1 2 3 4; do C=svd5-n32k-$d-s$s; [ -d runs/v5parts/svd5-$d-s$s ] && mv runs/v5parts/svd5-$d-s$s runs/v5parts/$C
    python3 distill/v5_budget_merge.py merge $P runs/v5parts/$C runs/student/$C >> $R
    A="$A data/qa_s40_cal/$d runs/student/$C reports/dev_d3/$C.json"
    J="$J $C:$S:$TR"
    # --candidate runs/student/$C --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --retrieve-uncited --split $S --transcripts $TR --out reports/v5_contr/$C.json 2>&1 | tail -1 >> $R
  done
done
( for j in $J; do IFS=: read C S TR <<< "$j"; python3 eval/judge_prose_tx.py --candidate runs/student/$C --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --retrieve-uncited --split $S --transcripts $TR --out reports/v5_contr/$C.json 2>&1 | tail -1 >> $R; done ) &
CUDA_VISIBLE_DEVICES=0 ~/.venvs/d3/bin/python eval/qa_score_d3.py $A >> $R 2>&1
wait; echo "SVD5 DONE $(date +%H:%M)" >> $R
