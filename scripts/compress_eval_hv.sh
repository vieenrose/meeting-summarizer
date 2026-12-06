#!/usr/bin/env bash
# 2026-10-28: (1) after DPO r1 eval: e4bC1 on CPU (:8615) -> c2 on 3 domains + list regression; (2) retention re-judged with
# the 2-stage judge (Haiku, Sonnet re-checks lost/distorted; Sonnet quota-guarded in eval/haiku_chat.py) -> retention_hv_*.
cd /home/luigi/meeting-summarizer; R=reports/compress_dpo.txt
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
J="--judge-url haiku --judge-model haiku"
S5="--max-journal-chars 3900 --segment-min 20 --dense-list 500 --list-cap 30 --list-frac 1.0 --no-overview"
DOMS=("msdev data/split_msdev.json data/moneyshow/transcripts runs/v2/ms-gold-dev"
      "q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000"
      "ali20 data/split_ali20.json data/alimeeting/transcripts runs/v2/ali-gold")
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
hv() { [ -f reports/retention_hv_$1.json ] || python3 eval/judge_retention.py --orig runs/student/$2 --short runs/student/$1 $J --verify-url sonnet \
  --parallel 8 --out reports/retention_hv_$1.json 2>&1 | tail -1 | tee -a $R; }
until grep -q "DPO R1 DONE" $R; do sleep 60; done
kill $(cat logs/mfa_e2bC2.pid); sleep 5; T=e4bC1
nohup python3 eval/mfa_server.py --dir /dev/shm/e4bfin.dir --main runs/mobile/${T}_fused.tflite --fused --weight-cache runs/mobile/rep-$T.wcache \
  --ctx 4096 --workers 4 --threads 8 --port 8615 > logs/mfa_$T.log 2>&1 &
echo $! > logs/mfa_$T.pid
until curl -s localhost:8615/v1/models > /dev/null; do sleep 20; done; log "$T server up :8615"
for S in "${DOMS[@]}"; do read D SP TR G <<< "$S"
  hv c2-$D-e2bC2 s5-$D-e2bOPD; hv c1-$D-e4bOPD s5-$D-e4bOPD
  COMPRESS_STYLE=grouped python3 eval/compress_pass.py --src runs/student/s5-$D-e4bOPD --out runs/student/c2-$D-$T --url http://127.0.0.1:8615/v1 \
    --ratio 0.75 --chunk-chars 1600 --max-tokens 2200 --parallel 4 >> logs/compress_c2-$D-$T.log 2>&1
  python3 eval/judge_prose.py --units --candidate runs/student/c2-$D-$T $J --parallel 8 --split $SP --gold $G --out reports/judge_prose_haiku_c2-$D-$T.json 2>&1 | tail -1 | tee -a $R
  python3 eval/judge_prose_tx.py --candidate runs/student/c2-$D-$T $J --split $SP --transcripts $TR --out reports/judge_prose_tx_haiku_c2-$D-$T.json 2>&1 | tail -1 | tee -a $R
  hv c2-$D-$T s5-$D-e4bOPD
  python3 eval/judge_readability.py --a runs/student/c1-$D-e4bOPD --b runs/student/c2-$D-$T $J --out reports/readability_haiku_c2$T-vs-c1-$D-e4bOPD.json 2>&1 | tail -1 | tee -a $R
done
for S in "${DOMS[@]}"; do read D SP TR G <<< "$S"; hv c2-$D-e2bC1 s5-$D-e2bOPD; hv c0-$D-e2bOPD s5-$D-e2bOPD; done
for S in "${DOMS[@]}"; do read D SP TR G <<< "$S"
  python3 distill/convert_targets.py --journals runs/student/$D-e4bOPD --only $SP --urls http://127.0.0.1:8615/v1 --model x --parallel 4 $S5 \
    --out runs/convert/s5-$D-$T > logs/s5-$D-$T.log 2>&1 || log "s5 $D convert rc=$?"
  python3 eval/prose_dir.py runs/convert/s5-$D-$T runs/student/$D-e4bOPD runs/student/s5-$D-$T s5-$D-$T >> logs/s5-$D-$T.log 2>&1
  python3 eval/judge_prose.py --units --candidate runs/student/s5-$D-$T $J --parallel 8 --split $SP --gold $G --out reports/judge_prose_haiku_s5-$D-$T.json 2>&1 | tail -1 | tee -a $R
  python3 eval/judge_prose_tx.py --candidate runs/student/s5-$D-$T $J --split $SP --transcripts $TR --out reports/judge_prose_tx_haiku_s5-$D-$T.json 2>&1 | tail -1 | tee -a $R
done
log "HV EVAL DONE"
