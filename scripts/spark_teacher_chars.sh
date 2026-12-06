#!/usr/bin/env bash
# 2026-11-07 Upper bound of the balanced targets on the dev sets. No training data here. Waits for spark_quarters.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub; R=reports/spark_teacher_chars.txt

CUDA_VISIBLE_DEVICES=1 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8791 --max-context 16384 --kv-capacity auto --max-concurrency 8 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/tbc_q38.log 2>&1 & Q=$!
until curl -sf localhost:8791/v1/models >/dev/null; do sleep 5; kill -0 $Q 2>/dev/null || { echo q38 died >> $R; exit 1; }; done
for S in "msdev data/split_msdev.json data/moneyshow/transcripts runs/v2/ms-gold-dev" "q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000" "ali20 data/split_ali20.json data/alimeeting/transcripts runs/v2/ali-gold"; do read P SP TR GO <<< "$S"; C=tbc-$P
  python3 distill/balanced_teacher.py --split $SP --transcripts $TR --chars-per 500 --out runs/student/$C > logs/$C.out 2>&1
  python3 eval/judge_prose_tx.py --candidate runs/student/$C --judge-url haiku --judge-model haiku --parallel 4 --retrieve-uncited --split $SP --transcripts $TR --out reports/spark/$C.json 2>&1 | tail -n 1 >> $R
  python3 eval/judge_prose.py --units --candidate runs/student/$C --split $SP --gold $GO --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 8 --out reports/coverage/$C.json 2>&1 | tail -n 1 >> $R
done; kill $Q; python3 eval/anchor_balance.py tbc >> $R; echo BOUND DONE >> $R
