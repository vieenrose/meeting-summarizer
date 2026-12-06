#!/usr/bin/env bash
# 2026-10-27 compression-pass study, phase 0: the deployed LiteRT OPD model (mfa_server, ctx 4096, CPU) re-reads its own
# 重點清單 in <=1600-char chunks and writes a shorter list (eval/compress_pass.py, ratio 0.5). GLM-5.3 judges coverage and
# transcript contradiction exactly like the originals. Arms: runs/student/c0-<dom>-<arm>.
# 2026-10-27 fix: balanced <=1600-char chunks + 2200 max tokens (2400/1500 truncated chunk 1 in 10/10 sessions, lost 49 % of the last quarter); retention judge added.
cd /home/luigi/meeting-summarizer; R=reports/compress_study.txt
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
J="--judge-url http://127.0.0.1:8710/v1 --judge-model glm-5.3-flash"
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
PORT_e4bOPD=8612 PORT_e2bOPD=8611
judge() { local C=$1 T=$2 SP=$3 G=$4 TR=$5
  [ -f reports/judge_prose_glmgo_$T.json ] || python3 eval/judge_prose.py --units --candidate $C $J --parallel 4 --split $SP --gold $G \
    --out reports/judge_prose_glmgo_$T.json 2>&1 | tail -1 | tee -a $R
  [ -f reports/judge_prose_tx_glmgo_$T.json ] || python3 eval/judge_prose_tx.py --candidate $C $J --split $SP --transcripts $TR \
    --out reports/judge_prose_tx_glmgo_$T.json 2>&1 | tail -1 | tee -a $R; }
lane() { local A=$1 P=PORT_$1
  for S in "msdev data/split_msdev.json data/moneyshow/transcripts runs/v2/ms-gold-dev" \
           "q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000" \
           "ali20 data/split_ali20.json data/alimeeting/transcripts runs/v2/ali-gold"; do read D SP TR G <<< "$S"
    log "== compress $D $A"
    python3 eval/compress_pass.py --src runs/student/s5-$D-$A --out runs/student/c0-$D-$A --url http://127.0.0.1:${!P}/v1 \
      --chunk-chars 1600 --max-tokens 2200 --parallel 2 >> logs/compress_c0-$D-$A.log 2>&1
    judge runs/student/s5-$D-$A s5-$D-$A $SP $G $TR
    judge runs/student/c0-$D-$A c0-$D-$A $SP $G $TR
    python3 eval/judge_retention.py --orig runs/student/s5-$D-$A --short runs/student/c0-$D-$A $J --out reports/retention_glmgo_c0-$D-$A.json 2>&1 | tail -1 | tee -a $R
  done; }
lane e4bOPD & lane e2bOPD & wait
log "COMPRESS STUDY DONE"
