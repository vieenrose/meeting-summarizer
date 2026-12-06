#!/usr/bin/env bash
# 2026-10-25: calibration on 40 MS-dev sessions: glm-5.3-flash (Go, effort low) tracks Gemma-31B per arm (±0.05) and keeps
# the ranking; beam-free under-scores by ~0.2 and swaps e4b arms. All 7 arms x 3 domains re-judged with GLM through :8710.
# Reports: reports/judge_prose{,_tx}_haiku1p_s5-<dom>-<arm>.json.
cd /home/luigi/meeting-summarizer; R=reports/onepass_teachers.txt
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
J="--judge-url haiku --judge-model haiku"
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
for S in "msdev data/split_msdev.json data/moneyshow/transcripts runs/v2/ms-gold-dev 10" \
         "q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000 13" \
         "ali20 data/split_ali20.json data/alimeeting/transcripts runs/v2/ali-gold 20"; do read P SP TR G N <<< "$S"
  for A in haiku1p g12q4 g31q4 q38; do C=runs/student/s5-$P-$A
    until [ $(ls $C/*.json 2>/dev/null | wc -l) -ge $N ]; do sleep 60; done
    log "== $P $A"
    python3 eval/judge_prose.py --units --candidate $C $J --parallel 8 --split $SP --gold $G \
      --out reports/judge_prose_haiku1p_s5-$P-$A.json 2>&1 | tail -1 | tee -a $R
    python3 eval/judge_prose_tx.py --candidate $C $J --split $SP --transcripts $TR \
      --out reports/judge_prose_tx_haiku1p_s5-$P-$A.json 2>&1 | tail -1 | tee -a $R
  done
done
log "TEACHER ONEPASS JUDGE DONE"
