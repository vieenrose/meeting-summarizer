#!/usr/bin/env bash
# 2026-11-16 #80 repair, pipeline only (nothing read): the ta4 convert stage of scripts/mv2_test.sh got "connection refused" on all 46 journals
# (rc=2, 0 files; the reading journals runs/student/ta4-e4bOPD are complete). Same convert + prose_dir + judge commands, own server on port 9398
# (3 workers x 2 threads, beside the running tali/tivod reading), so that scripts/v5_final_mv2.sh finds s5-ta4-e4bOPD for its length-equal and d3 steps.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/v5_final.txt; T=e4bOPD; PORT=9398; L=logs/mfa_server_fix.log; d=a4; . scripts/v5_dp_sets.sh; dp_set ta4
J=runs/student/t$d-$T; C=runs/convert/s5-t$d-$T; S=runs/student/s5-t$d-$T; O=reports/v5_contr_lu/q38-s5-t$d-$T.json
nohup python3 eval/mfa_server.py --dir /dev/shm/e4bfin.dir --main runs/mobile/${T}_fused.tflite --fused --weight-cache /dev/shm/mfa/${T}_long.wcache --ctx 4096 --workers 3 --threads 2 --port $PORT \
  --log-prefix logs/mfa_fix > $L 2>&1 & SV=$!
until grep -qE "ready|failed" $L; do sleep 3; done; until curl -s -o /dev/null localhost:$PORT/v1/models; do sleep 3; kill -0 $SV 2>/dev/null || { echo "ta4 fix: server died" >> $R; exit 1; }; done
python3 distill/convert_targets.py --journals $J --only data/v5test/split_$d.json --urls http://127.0.0.1:$PORT/v1 --model x --parallel 3 \
  --max-journal-chars 3900 --segment-min 20 --dense-list 500 --list-cap 30 --list-frac 1.0 --no-overview --out $C > logs/s5-t$d-$T.fix.log 2>&1; rc=$?
K=$(pgrep -P $SV); kill $SV; wait $SV 2>/dev/null; sleep 2; for k in $K; do kill $k 2>/dev/null; done
python3 eval/prose_dir.py $C $J $S s5-t$d-$T > logs/s5-t$d-$T.prose.log 2>&1
n=$(ls $S/*.json 2>/dev/null | wc -l); echo "$(date +%H:%M) ta4 fix: convert rc=$rc files $(ls $C/*.json 2>/dev/null | wc -l) prose $n" >> $R
[ "$n" = 46 ] || exit 1
python3 eval/judge_prose_tx.py --candidate $S --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --retrieve-uncited \
  --split $SP --transcripts $TR --strip-titles --out $O >> logs/v5_final_mv2_fix.log 2>&1
echo "$(date +%H:%M) mv2 ta4 (fix) files $n judged $([ -f $O ] && echo yes || echo no)" >> $R
