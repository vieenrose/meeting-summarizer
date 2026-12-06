#!/usr/bin/env bash
# 2026-11-12 GPU0 is free once Bolt sampling ends: second q38 judge (port 8792, GPU0) works through the pool backlog
# in REVERSE order (aishell4 s4 → ivod s1) while bolt_pool_score.sh / bolt_pool_contr.sh go forward on 8791.
# Skips any set whose result file exists. Stops its own q38 at the end (GPU0 is needed for training).
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/bolt_pool_judge_rev.txt; U=http://127.0.0.1:8792/v1
until grep -q "shape pool-bolt4gbt5s4-ivodL60k" reports/bolt_pool_t60k.txt 2>/dev/null; do sleep 20; done; sleep 15
CUDA_VISIBLE_DEVICES=0 $HOME/ninfer/build/apps/ninfer-serve $HOME/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8792 --max-context 98304 --kv-capacity auto --max-concurrency 8 --max-pending-requests 64 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/rdb/srv_q38_gpu0.log 2>&1 & G=$!
until curl -sf localhost:8792/v1/models >/dev/null; do sleep 5; kill -0 $G 2>/dev/null || { echo "q38 gpu0 died" >> $R; exit 1; }; done
for X in "aishell4 data/aishell4/transcripts" "alimeeting data/alimeeting/transcripts" "ivod data/v2/transcripts"; do read D TR <<< "$X"; for N in 4 3 2 1; do C=pool-bolt4gbt5s$N-$D
  if [ ! -e reports/pool_mcq/$C.json ] && ! grep -q "$C" <(ps -eo args | grep qa_score_mcq); then
    QA_THINK=1 python3 eval/qa_score_mcq.py data/qa_salpool_mcq2/$D runs/student/$C reports/pool_mcq/$C.json --url $U --model q38 --parallel 6 > logs/rdb/mcqrev-$C.out 2>&1
    QA_THINK=1 python3 eval/mcq_fix_unparsed.py reports/pool_mcq/$C.json data/qa_salpool_mcq2/$D >> logs/rdb/mcqrev-$C.out 2>&1
    echo "$(date +%H:%M) $(grep -a '^mcq' logs/rdb/mcqrev-$C.out | tail -n 1 | cut -c1-220)" >> $R; fi
  if [ ! -e reports/pool_contr/$C.json ] && ! grep -q "$C-flat" <(ps -eo args | grep judge_prose_tx); then
    python3 eval/flatten_sections.py runs/student/$C runs/student/$C-flat > /dev/null 2>&1
    python3 eval/judge_prose_tx.py --candidate runs/student/$C-flat --judge-url $U --judge-model q38 --parallel 6 --retrieve-uncited --split data/split_rdb_$D.json --transcripts $TR --out reports/pool_contr/$C.json > logs/rdb/contrrev-$C.out 2>&1
    echo "$(date +%H:%M) $(tail -n 1 logs/rdb/contrrev-$C.out | cut -c1-220)" >> $R; fi
done; done
kill $G; wait $G 2>/dev/null
echo "BOLT POOL JUDGE REV DONE $(date +%H:%M)" >> $R
