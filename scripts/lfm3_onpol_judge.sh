#!/usr/bin/env bash
# Haiku judging of on-policy p500c0 samples, one seed per run (S=s1..s4).
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
J() { python3 eval/judge_prose_tx.py --candidate runs/student/onpol-p500c0-$1-$5 --judge-url haiku --judge-model haiku --parallel 4 --split $2 --transcripts $3 --out reports/onpol_p500c0/tx_$1-$5.json 2>&1 | tail -n 1 >> reports/lfm3_p500c_onpolicy.txt; }
mkdir -p reports/onpol_p500c0; s=${S:-s1}
J ms data/split_1ptrain_ms.json data/moneyshow/transcripts x $s &
J ali data/split_1ptrain_ali.json data/alimeeting/transcripts x $s &
J a4a data/split_a4train_a.json data/aishell4/transcripts x $s &
J a4b data/split_a4train_b.json data/aishell4/transcripts x $s &
J ivod data/split_1ptrain_ivod.json data/v2/transcripts x $s &
wait $(jobs -p)
echo "$(date +%m-%d\ %H:%M) JUDGE $s DONE" >> reports/lfm3_p500c_onpolicy.txt
