#!/usr/bin/env bash
# Round 3: teacher-score the E4B RC rollouts once they are done (E2B scored by hand), then clean + mix both models.
set -uo pipefail
cd /home/luigi/meeting-summarizer; PY=~/.venvs/vllm/bin/python
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
until grep -q "OPD ROLLOUTS DONE" logs/opd_rollouts.log; do sleep 120; done
for D in ms ali ivod; do
  [ -s data/train/opd/$D-e4bRC.kd.pt ] || $PY distill/opd_teacher.py --traces runs/student/opd-$D-e4bRC \
    --out-rows data/train/opd/$D-e4bRC.rows.jsonl --out-kd data/train/opd/$D-e4bRC.kd.pt > logs/opd_teacher_$D-e4bRC.log 2>&1
  tail -n 2 logs/opd_teacher_$D-e4bRC.log
done
until [ -s data/train/opd/ivod-e2bRC.kd.pt ]; do sleep 60; done
for V in e4b e2b; do
  $PY distill/opd_clean.py data/train/opd/{ms,ali,ivod}-${V}RC.kd.pt 2>&1 | grep -v -i warn
  $PY distill/opd_mix.py --kd data/train/opd/{ms,ali,ivod}-${V}RC.clean.kd.pt --replay data/train/dense_conv_rows_rc.jsonl \
    --replay-n 120 --out data/train/opd_mix_$V 2>&1 | grep -v -i warn
done
echo "OPD SCORE DONE"
