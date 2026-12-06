#!/usr/bin/env bash
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
for S in "ms data/moneyshow/transcripts" "ali data/alimeeting/transcripts" "ivod data/v2/transcripts"; do read P TR <<< "$S"
  python3 eval/judge_prose_tx.py --candidate runs/student/s6-sel-$P-dpozs1 --judge-url haiku --judge-model haiku --parallel 4 \
    --split reports/p500sel/sel_$P.json --transcripts $TR --out reports/p500sel/selres_$P-dpozs1.json 2>&1 | tail -1 >> reports/lfm3_zs_dpo_gen.txt
done
echo "$(date +%m-%d\ %H:%M) JUDGE DONE dpozs1" >> reports/lfm3_zs_dpo_gen.txt
