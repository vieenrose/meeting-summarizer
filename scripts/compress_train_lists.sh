#!/usr/bin/env bash
# 2026-10-27 compression phase 1: on-policy E2B OPD 重點清單 on TRAINING sessions (inputs for distill/compress_teacher.py).
# The deployed E2B LiteRT (mfa_server :8611) converts its own OPD-rollout journals with the s5 flags; starts once the
# E2B c0 lane is done so it does not slow the study. Outputs runs/student/ctrain-<journal dir>.
cd /home/luigi/meeting-summarizer; R=reports/compress_study.txt
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
S5="--max-journal-chars 3900 --segment-min 20 --dense-list 500 --list-cap 30 --list-frac 1.0 --no-overview"
until [ -f reports/retention_glmgo_c0-ali20-e2bOPD.json ]; do sleep 60; done
for Jd in opd2-ms-e2bOPD opd2-ivod-e2bOPD opd2-ali-e2bOPD opd2r-ms-e2bOPD opd2r-ivod-e2bOPD opd2r-ali-e2bOPD onpol-ft-ep0; do
  log "== train lists $Jd"
  python3 distill/convert_targets.py --journals runs/student/$Jd --urls http://127.0.0.1:8611/v1 --model x --parallel 2 $S5 \
    --out runs/convert/ctrain-$Jd > logs/ctrain-$Jd.log 2>&1 || log "$Jd convert rc=$?"
  python3 eval/prose_dir.py runs/convert/ctrain-$Jd runs/student/$Jd runs/student/ctrain-$Jd ctrain-$Jd >> logs/ctrain-$Jd.log 2>&1
done
log "TRAIN LISTS DONE"
