#!/usr/bin/env bash
# a4a rejudge after transcript line-join fix; a4b judged by judge3's last python (still running). Marker when all 6 files exist.
cd /home/luigi/meeting-summarizer; R=reports/lfm3_p500_select.txt
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
for S in "" -s1 -s2; do
  python3 eval/judge_prose_tx.py --candidate runs/teacher/q38-p500-train-a4a$S --judge-url haiku --judge-model haiku --parallel 6 \
    --split data/split_a4train_a.json --transcripts data/aishell4/transcripts --out reports/p500sel/tx_a4a$S.json 2>&1 | tail -1 | tee -a $R &
done
wait
until [ $(ls reports/p500sel/tx_a4[ab]*.json | wc -l) -ge 6 ]; do sleep 30; done
echo "$(date +%m-%d\ %H:%M) A4 JUDGE DONE" | tee -a $R
