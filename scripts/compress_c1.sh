#!/usr/bin/env bash
# 2026-10-27 compression study, arm c1: same pass as c0 but grouped under topic headings (COMPRESS_STYLE=grouped).
# Runs after scripts/compress_study.sh on the same mfa_servers; adds pairwise readability (orig vs c0, c0 vs c1).
# Ratio 0.75 (not 0.5): c0 E4B MS-dev at 0.5 lost 15 % of items (distinct facts dropped to meet the cap, no truncation).
cd /home/luigi/meeting-summarizer; R=reports/compress_study.txt
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub COMPRESS_STYLE=grouped
J="--judge-url http://127.0.0.1:8710/v1 --judge-model glm-5.3-flash"
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
until grep -q "COMPRESS STUDY DONE" $R; do sleep 60; done
PORT_e4bOPD=8612 PORT_e2bOPD=8611
lane() { local A=$1 P=PORT_$1
  for S in "msdev data/split_msdev.json data/moneyshow/transcripts runs/v2/ms-gold-dev" \
           "q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000" \
           "ali20 data/split_ali20.json data/alimeeting/transcripts runs/v2/ali-gold"; do read D SP TR G <<< "$S"
    log "== c1 $D $A"
    python3 eval/compress_pass.py --src runs/student/s5-$D-$A --out runs/student/c1-$D-$A --url http://127.0.0.1:${!P}/v1 --ratio 0.75 \
      --chunk-chars 1600 --max-tokens 2200 --parallel 2 >> logs/compress_c1-$D-$A.log 2>&1
    python3 eval/judge_prose.py --units --candidate runs/student/c1-$D-$A $J --parallel 4 --split $SP --gold $G \
      --out reports/judge_prose_glmgo_c1-$D-$A.json 2>&1 | tail -1 | tee -a $R
    python3 eval/judge_prose_tx.py --candidate runs/student/c1-$D-$A $J --split $SP --transcripts $TR \
      --out reports/judge_prose_tx_glmgo_c1-$D-$A.json 2>&1 | tail -1 | tee -a $R
    python3 eval/judge_retention.py --orig runs/student/s5-$D-$A --short runs/student/c1-$D-$A $J \
      --out reports/retention_glmgo_c1-$D-$A.json 2>&1 | tail -1 | tee -a $R
    for X in "s5 c0" "c0 c1" "s5 c1"; do read U W <<< "$X"
      python3 eval/judge_readability.py --a runs/student/$U-$D-$A --b runs/student/$W-$D-$A $J \
        --out reports/readability_glmgo_${W}vs${U}-$D-$A.json 2>&1 | tail -1 | tee -a $R; done
  done; }
lane e4bOPD; wait   # E2B zero-shot copies (MS-dev 84->84): no c1 lane, its CPU makes training lists
log "C1 DONE"
