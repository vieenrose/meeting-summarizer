#!/usr/bin/env bash
# 2026-11-16 #80 FROZEN final test, Bolt side (docs/v5-final-test.md, written before this ran). Candidate g0mcT = g0m-q4km.gguf, compact frozen format.
# Waits for the 4 generation seeds (scripts/v5_dp_eval.sh g0mcT, NOCONTR=1), cuts the lists (g0mcTNL-n32k), d3 coverage on GPU0, then a second
# q38 on GPU0 (port 8792) judges the 16 runs without lists and stops. Metrics go to logs/v5_final_bolt.log; the report has only counts.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
S=runs/student; D=reports/dev_d3; C=reports/v5_contr_lu; R=reports/v5_final.txt; L=logs/v5_final_bolt.log; . scripts/v5_dp_sets.sh; SETS="tms ta4 tali tivod"
until ! pgrep -f "scripts/v5_dp_eval.sh g0mcT" > /dev/null; do sleep 60; done
echo "$(date +%H:%M) bolt gen ended: GEN DONE lines $(grep -c '^g0mcT GEN DONE' reports/v5_dp.txt), died $(grep -c '^g0mcT server died' reports/v5_dp.txt)" >> $R
python3 eval/strip_lists.py g0mcT-n32k g0mcTNL-n32k $SETS >> $L 2>&1
for d in $SETS; do for s in 1 2 3 4; do echo -n "$d-s$s=$(ls $S/g0mcTNL-n32k-$d-s$s/*.json 2>/dev/null | wc -l) "; done; done >> $R; echo >> $R
until grep -q "^TEST QA DONE" reports/v5_test_qa.txt; do sleep 60; done
A=""; for d in $SETS; do dp_set $d; for s in 1 2 3 4; do A="$A $TQD $S/g0mcTNL-n32k-$d-s$s $D/g0mcTNL-n32k-$d-s$s.json"; done; done
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 ~/.venvs/d3/bin/python eval/qa_score_d3.py $A >> $L 2>&1
echo "$(date +%H:%M) bolt d3 files $(ls $D/g0mcTNL-n32k-t*.json 2>/dev/null | wc -l)/16" >> $R
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)" -lt 3000 ]; do sleep 30; done
CUDA_VISIBLE_DEVICES=0 nohup /home/luigi/ninfer/build/apps/ninfer-serve /home/luigi/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8792 \
  --max-context 98304 --kv-capacity auto --max-concurrency 8 --max-pending-requests 64 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/q38_gpu0.log 2>&1 & SV=$!
n=0; until curl -sf http://127.0.0.1:8792/v1/models > /dev/null || ! kill -0 $SV 2>/dev/null || [ $n -ge 60 ]; do sleep 10; n=$((n+1)); done
if curl -sf http://127.0.0.1:8792/v1/models > /dev/null; then U=http://127.0.0.1:8792/v1; P=6; else echo "$(date +%H:%M) q38 gpu0 failed, using 8791" >> $R; kill $SV 2>/dev/null; SV=; U=http://127.0.0.1:8791/v1; P=4; fi
for d in $SETS; do dp_set $d; for s in 1 2 3 4; do X=g0mcTNL-n32k-$d-s$s; [ -f $C/$X.json ] && continue
  python3 eval/judge_prose_tx.py --candidate $S/$X --judge-url $U --judge-model q38 --parallel $P --retrieve-uncited --split $SP --transcripts $TR --strip-titles --out $C/$X.json >> $L 2>&1
done; done
[ -n "$SV" ] && { kill $SV; wait $SV 2>/dev/null; }
echo "$(date +%H:%M) BOLT FINAL DONE contr files $(ls $C/g0mcTNL-n32k-t*.json 2>/dev/null | wc -l)/16" >> $R
