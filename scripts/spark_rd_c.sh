#!/usr/bin/env bash
# 2026-11-10 Stage C (plans/spark_dpo5.md): corrected-sentence SFT. rd_correct.py on every rdb2 sample -> rows (rdsft1 targets +
# one corrected on-policy sample per session, plan line) -> gate >= 40 ivod on-policy rows -> spark_rd_sft2p.sh rdsft3p (epoch 1 only).
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/spark_rdc.txt; T=${T:-rdsft3p}; S=${S:-rdb2}
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
for s in ivod:data/v2/transcripts moneyshow:data/moneyshow/transcripts alimeeting:data/alimeeting/transcripts aishell4:data/aishell4/transcripts; do D=${s%%:*}; for k in 0 1 2 3 4; do C=$S-$D-s$k
  [ -d runs/student/${C}raw ] && [ ! -s logs/rdc/corr-$C.out ] && { python3 distill/rd_correct.py runs/student/${C}raw reports/spark/$C-flat.json runs/student/$C-corr --transcripts ${s#*:} > logs/rdc/corr-$C.tmp 2>&1; tail -n 1 logs/rdc/corr-$C.tmp > logs/rdc/corr-$C.out; log "corr $C $(cat logs/rdc/corr-$C.out)"; }
done; done
env $LENENV python3 distill/build_rd_rows2.py --plan --prefix $S --clean-suffix=-corr --band 0.75,1.4 --out data/spark_${T}_rows.jsonl > logs/rdc/rows.out 2>&1 || { log "rows failed"; exit 1; }
cat logs/rdc/rows.out >> $R
N=$(grep -oP "'ivod_onp': \K[0-9]+" logs/rdc/rows.out || echo 0)
[ "$N" -ge 40 ] || { log "GATE FAIL ivod on-policy rows $N < 40: no training"; exit 0; }
log "gate ok ivod rows $N"; EPS=1 bash scripts/spark_rd_sft2p.sh $T $S; log "STAGE C DONE"
