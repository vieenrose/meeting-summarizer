#!/usr/bin/env bash
# 2026-11-16 user: Prime Minutes shows the mobile-v2 summary as prose (integration note §6.6: prose_prompt on the compacted journal,
# <= 600 tokens), not the dense list (s5) used as the bar so far. Convert the existing dev journals the app way -> runs/student/app-{dom}-e4bOPD,
# then q38 contradiction + d3. One CPU worker on its own port so scripts/mv2_long.sh (port 9399) is not disturbed.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/mv2_app.txt; L=logs/mfa_server_app.log; : > $L
nohup python3 eval/mfa_server.py --dir /dev/shm/e4bfin.dir --main runs/mobile/e4bOPD_fused.tflite --fused --weight-cache /dev/shm/mfa/e4bOPD_cmp.wcache --ctx 4096 --workers 1 --threads 8 --port 9397 --log-prefix logs/mfa_app > $L 2>&1 & SV=$!
until grep -qE "ready|failed" $L; do sleep 3; done
A=""
for x in "q12 data/split_rt_quick12.json data/v2/transcripts" "msdev data/split_msdev.json data/moneyshow/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts"; do set -- $x
  C=app-$1-e4bOPD
  python3 distill/convert_targets.py --journals runs/student/$1-e4bOPD --only $2 --urls http://127.0.0.1:9397/v1 --model x --max-journal-chars 3900 --parallel 1 --out runs/convert/$C > logs/$C.log 2>&1
  python3 eval/prose_dir.py runs/convert/$C runs/student/$1-e4bOPD runs/student/$C $C >> $R 2>&1
  python3 eval/judge_prose_tx.py --candidate runs/student/$C --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --retrieve-uncited --split $2 --transcripts $3 --out reports/v5_contr/q38-$C.json 2>&1 | tail -1 >> $R
  A="$A data/qa_s40_cal/$1 runs/student/$C reports/dev_d3/$C.json"
done
K=$(pgrep -P $SV); kill $SV; wait $SV 2>/dev/null; sleep 2; for k in $K; do kill $k 2>/dev/null; done
CUDA_VISIBLE_DEVICES=0 ~/.venvs/d3/bin/python eval/qa_score_d3.py $A 2>&1 | grep "^d3" >> $R
echo "APP DONE $(date +%H:%M)" >> $R
