#!/usr/bin/env bash
# 2026-10-25: Gemma-31B judge gone (5090s used by project-maya); user: judge with glm-5.3-flash (litellm :30002,
# shared with another project -> --parallel 1). MS-dev coverage only, all arms re-judged with the same judge.
cd /home/luigi/meeting-summarizer; R=reports/glm_judge_msdev.txt
J="--judge-url http://127.0.0.1:30002/v1 --judge-model glm-5.3-flash --parallel 1"
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
for A in bonsai2b1p e2bOPD e4bOPD e2bv1 e4bv1 bonsai4b1p bonsai9b1p; do
  until [ $(ls runs/student/s5-msdev-$A/*.json 2>/dev/null | wc -l) -ge 10 ]; do sleep 60; done
  log "== $A"
  python3 eval/judge_prose.py --units --candidate runs/student/s5-msdev-$A $J --split data/split_msdev.json \
    --gold runs/v2/ms-gold-dev --out reports/judge_prose_glm_s5-msdev-$A.json 2>&1 | tail -1 | tee -a $R
done
log "GLM JUDGE DONE"
