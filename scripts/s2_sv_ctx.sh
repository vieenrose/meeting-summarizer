#!/usr/bin/env bash
# 2026-11-16 S2 leak check: a1 step148 dev AUC when earlier verdict lines are NOT the q38 labels (--ctx yes / self); b1 control under --ctx yes.
cd ~/meeting-summarizer; export CUDA_VISIBLE_DEVICES=0 PYTORCH_ALLOC_CONF=expandable_segments:True; R=reports/s2/ctx.txt
E="python3 distill/sv_sft.py --dev data/v5/sv_dev.jsonl --eval-only --ans-chunk 512 --pre-chunk 1024"
for c in yes self; do $E --adapter runs/sv/a1/step148 --ctx $c --out runs/sv/a1/full148_$c > logs/sv/a1_ctx_$c.log 2>&1; echo "a1 ctx=$c $(grep 'dev\[' logs/sv/a1_ctx_$c.log)" >> $R; done
$E --adapter runs/sv/b1/step148 --ctx yes --out runs/sv/b1/full148_yes > logs/sv/b1_ctx_yes.log 2>&1; echo "b1(shuffled) ctx=yes $(grep 'dev\[' logs/sv/b1_ctx_yes.log)" >> $R
$E --adapter runs/sv/b1/step148 --ctx true --out runs/sv/b1/full148_true > logs/sv/b1_ctx_true.log 2>&1; echo "b1(shuffled) ctx=true $(grep 'dev\[' logs/sv/b1_ctx_true.log)" >> $R
echo "CTX DONE $(date +%H:%M)" >> $R
