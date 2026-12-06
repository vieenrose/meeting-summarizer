#!/usr/bin/env bash
# 2026-10-16: zero-shot (no fine-tuning) Ternary-Bonsai-2-9B (PQ2_0, PrismML llama.cpp fork, GPU 1, port 8150)
# on the reading agent, deployed args (DEPLOY4K + notes-per-window 8, as the RC arms), on MS-dev, q12, ali20;
# then S5 dense-list conversion by the same model; same judges and metrics as scripts/opd_eval.sh;
# paired bootstrap vs E4B RC. Phone pp/tg = E4B constants (placeholder: Bonsai is not measured on the phone).
cd /home/luigi/meeting-summarizer; R=reports/bonsai2_eval.txt
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
J="--judge-url http://127.0.0.1:8700/v1 --judge-model judge"; REC="--rec runs/v2/ms-gold-rec-dev"
S5="--list-cap 30 --list-frac 1.0 --no-overview"
DEPLOY4K="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096 --notes-per-window 8"
PP=43; TG=4.1; T=bonsai2; URL=http://127.0.0.1:8150/v1
log() { echo "$(date +%H:%M) $*" | tee -a $R; }
MS="msdev data/split_msdev.json data/moneyshow/transcripts runs/v2/ms-gold-dev --rec=runs/v2/ms-gold-rec-dev"
Q12="q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000 --gold=runs/v2/w4000"
ALI="ali20 data/split_ali20.json data/alimeeting/transcripts runs/v2/ali-gold --gold=runs/v2/ali-gold"
curl -sf localhost:8150/health >/dev/null || { log "bonsai server down"; exit 1; }
for S in "$MS" "$Q12" "$ALI"; do read PFX SP TR G GF <<< "$S"
  log "== $T $PFX reading"
  python3 eval/realtime_agent.py --url $URL --model bonsai --parallel 4 --split $SP --transcripts $TR \
    --phone-pp $PP --phone-tg $TG --out runs/student/$PFX-$T $DEPLOY4K 2>&1 | grep -v -i warn | tail -n 3 | tee -a $R
  python3 eval/judge_prose_tx.py --candidate runs/student/$PFX-$T $J --split $SP --transcripts $TR --out reports/judge_prose_tx_$PFX-$T.json 2>&1 | tail -1 | tee -a $R
  python3 eval/section_precision.py --candidate runs/student/$PFX-$T --split $SP --transcripts $TR $J \
    --out reports/section_precision_$PFX-$T.json 2>&1 | tail -2 | tee -a $R
  t=s5-$PFX-$T o=runs/convert/s5-$PFX-$T Jr=runs/student/$PFX-$T
  python3 distill/convert_targets.py --journals $Jr --only $SP --urls $URL --model bonsai --parallel 4 \
    --max-journal-chars 3900 --segment-min 20 --dense-list 500 $S5 --out $o > logs/$t.log 2>&1 || log "$t convert rc=$?"
  { python3 eval/prose_dir.py $o $Jr runs/student/$t $t
    python3 eval/judge_prose.py --units --candidate runs/student/$t $J --split $SP --gold $G --out reports/judge_prose_$t.json 2>&1 | tail -1
    python3 eval/summary_metrics.py --report reports/judge_prose_$t.json ${GF/=/ } --journals $Jr --convert $o --phone-pp $PP --phone-tg $TG
    python3 eval/judge_prose_notes.py --dir $o $J --out reports/judge_prose_notes_$t.json 2>&1 | tail -1; } > logs/$t.res 2>&1
  cat logs/$t.res >> $R
  python3 eval/judge_prose_tx.py --candidate runs/student/$t $J --split $SP --transcripts $TR --out reports/judge_prose_tx_$t.json 2>&1 | tail -1 | tee -a $R
  B=s5-$PFX-e4bRC; [ $PFX = msdev ] && B=r2-e4b-S5
  [ -f reports/judge_prose_$B.json ] && python3 eval/paired_bootstrap.py --a reports/judge_prose_$B.json --b reports/judge_prose_$t.json \
    $([ $PFX = msdev ] && echo $REC) | tee -a $R
done
log "BONSAI2 EVAL DONE"
