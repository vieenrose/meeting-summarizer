#!/usr/bin/env bash
# 2026-10-27: OpenCode Go quota is low -> finish c1 ali20 (E4B) with Haiku low for retention + readability. Coverage and
# contradiction are skipped here: s5/c0 were judged by GLM, so a Haiku number would not be comparable.
cd /home/luigi/meeting-summarizer
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/compress_study.txt; J="--judge-url haiku --judge-model haiku"; D=ali20 A=e4bOPD
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
while kill -0 2249024 2>/dev/null; do sleep 30; done
python3 eval/judge_retention.py --orig runs/student/s5-$D-$A --short runs/student/c1-$D-$A $J \
  --out reports/retention_haiku_c1-$D-$A.json 2>&1 | tail -1 | tee -a $R
for X in "s5 c0" "c0 c1" "s5 c1"; do read U W <<< "$X"
  python3 eval/judge_readability.py --a runs/student/$U-$D-$A --b runs/student/$W-$D-$A $J \
    --out reports/readability_haiku_${W}vs${U}-$D-$A.json 2>&1 | tail -1 | tee -a $R; done
log "C1 DONE"
