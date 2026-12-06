#!/usr/bin/env bash
# 2026-11-11 v4 gate: do samples of the control (rdsft1p1 + grammar + plan, u85 length rule) differ in questionnaire score once the temperature is 0.9
# (control arms used 0.2, so seeds were near-copies)? 4 seeds x 3 dev sets, scored on the large questionnaire (data/qa_big), then q38 contradiction.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub; R=reports/qa_div.txt; BIN=~/llama.cpp-lfm3/build-cuda/bin; mkdir -p reports/qa_big
CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m ~/spark-rd/spark-rdsft1p1.gguf --jinja -ngl 999 -c 262144 --parallel 2 --no-context-shift --reasoning off --port 8796 > logs/cov/srv_qadiv.log 2>&1 & G=$!
until curl -sf localhost:8796/v1/models >/dev/null; do sleep 3; kill -0 $G 2>/dev/null || { echo "server died" >> $R; exit 1; }; done
SETS=("msdev data/split_msdev.json data/moneyshow/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts")
for s in 2 3 4 5; do for X in "${SETS[@]}"; do read P SP TR <<< "$X"; C=rdsft1p1t9s$s-$P
  env RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500 python3 eval/onepass_summary.py --url http://127.0.0.1:8796/v1 --model spark --prose-rd --rd-grammar --rd-plan --temperature 0.9 --max-tokens 4000 --parallel 2 --seed $s --split $SP --transcripts $TR --out runs/student/$C > logs/cov/$C.out 2>&1
  echo "gen $C $(ls runs/student/$C | wc -l) $(date -u +%H:%M)" >> $R
done; done; kill $G; wait $G 2>/dev/null
for p in ${WAITPIDS:-}; do while kill -0 $p 2>/dev/null; do sleep 20; done; done
for s in 2 3 4 5; do for X in "${SETS[@]}"; do read P SP TR <<< "$X"; C=rdsft1p1t9s$s-$P
  python3 eval/qa_score.py data/qa_big/$P runs/student/$C reports/qa_big/$C.json 2>&1 | tail -n 1 >> $R
done; done; echo "DIV QA DONE $(date -u +%H:%M)" >> $R
for s in 2 3 4 5; do for X in "${SETS[@]}"; do read P SP TR <<< "$X"; C=rdsft1p1t9s$s-$P
  rm -rf runs/student/$C-flat; python3 eval/flatten_sections.py runs/student/$C runs/student/$C-flat
  python3 eval/judge_prose_tx.py --candidate runs/student/$C-flat --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --retrieve-uncited --split $SP --transcripts $TR --out reports/spark/q38_$C.json 2>&1 | tail -n 1 | sed 's/^/q38judge /' >> $R
done; done; echo "DIV DONE $(date -u +%H:%M)" >> $R
