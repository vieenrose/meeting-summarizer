#!/usr/bin/env bash
# Stage 1 of Haiku judging for prose500b train samples: s1 only (quota check before s2).
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
J() { python3 eval/judge_prose_tx.py --candidate runs/teacher/q38-p500b-train-$1-$5 --judge-url haiku --judge-model haiku --parallel 4 --split $2 --transcripts $3 --out reports/p500b_train/tx_$1-$5.json 2>&1 | tail -n 1 >> reports/q38_p500b_train.txt; }
mkdir -p reports/p500b_train; s=${S:-s1}
J ms data/split_1ptrain_ms.json data/moneyshow/transcripts x $s &
J ali data/split_1ptrain_ali.json data/alimeeting/transcripts x $s &
J a4a data/split_a4train_a.json data/aishell4/transcripts x $s &
J a4b data/split_a4train_b.json data/aishell4/transcripts x $s &
J ivod data/split_1ptrain_ivod.json data/v2/transcripts x $s &
wait $(jobs -p)
echo "$(date +%m-%d\ %H:%M) JUDGE $s DONE" >> reports/q38_p500b_train.txt
