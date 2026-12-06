#!/usr/bin/env bash
# 2026-11-06 is the asr/frag contradiction rise a judge artefact? Same degraded summaries judged by Haiku against the degraded and the clean transcript, on the 74 common sessions.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
SPL=data/split_degrade74.json; O=reports/synth_degrade; R=reports/degrade_judge_effect.txt
python3 -c "
import json
ids=lambda a:{r['id'] for r in json.load(open(f'$O/tx_{a}.json'))['rows']}
json.dump({'heldout':sorted(ids('all')&ids('frag'))},open('$SPL','w'))"
for A in asr frag; do
  python3 eval/judge_prose_tx.py --candidate runs/student/degr-$A --judge-url haiku --judge-model haiku --parallel 4 --retrieve-uncited --split $SPL --transcripts data/synth_degrade/$A --out $O/hk_$A-noisy.json 2>&1 | tail -n 1 | sed "s/^/$A vs degraded: /" >> $R
  python3 eval/judge_prose_tx.py --candidate runs/student/degr-$A --judge-url haiku --judge-model haiku --parallel 4 --retrieve-uncited --split $SPL --transcripts data/synth_train/tx_all --out $O/hk_$A-clean.json 2>&1 | tail -n 1 | sed "s/^/$A vs clean: /" >> $R
done
echo "JUDGE EFFECT DONE" >> $R
