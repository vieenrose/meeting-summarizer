#!/usr/bin/env bash
# 2026-11-12 length-matched rerun: Nanbeige writes ~3x the target, so ask for 1/3 (RD_LEN 270+170/h) to compare with Bolt at equal length.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub RD_SENT_CHARS=36 RD_LEN_A=270 RD_LEN_B=170
BIN=$HOME/llama.cpp-lfm3/build-cuda/bin; M=/media/big-disk-2/nanbeige/Nanbeige4.2-3B-Q4_K_M.gguf; R=reports/nanb3s_screen.txt; mkdir -p logs/rdb reports/dev_q38judge
CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m $M --jinja -ngl 999 -c 98304 --parallel 1 --no-context-shift --reasoning off --port 8799 > logs/rdb/srv_nanb3s.log 2>&1 & G=$!
until curl -sf localhost:8799/v1/models >/dev/null; do sleep 3; kill -0 $G 2>/dev/null || { echo "server died" >> $R; exit 1; }; done
D=("msdev data/split_msdev.json data/moneyshow/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts")
for X in "${D[@]}"; do read P SP TR <<< "$X"; C=nanb3s-$P-s1
  python3 eval/onepass_summary.py --url http://127.0.0.1:8799/v1 --model nanb3 --prose-rd --rd-plan --rd-grammar --max-tokens 3000 --parallel 1 --seed 1 --split $SP --transcripts $TR --out runs/student/$C > logs/rdb/$C.out 2>&1
  python3 eval/rd_shape.py $TR $C >> $R
done; kill $G; wait $G 2>/dev/null; until grep -q "NANB3 DONE" reports/nanb3_screen.txt; do sleep 30; done
for X in "${D[@]}"; do read P SP TR <<< "$X"; C=nanb3s-$P-s1
  QA_THINK=1 python3 eval/qa_score_mcq.py data/qa_s40_cal/$P runs/student/$C reports/dev_q38judge/$C.json --url http://127.0.0.1:8791/v1 --model q38 --parallel 6 2>&1 | tail -n 1 >> $R
  QA_THINK=1 python3 eval/mcq_fix_unparsed.py reports/dev_q38judge/$C.json data/qa_s40_cal/$P 2>&1 | tail -n 1 >> $R
  python3 eval/flatten_sections.py runs/student/$C runs/student/$C-flat > /dev/null 2>&1
  python3 eval/judge_prose_tx.py --candidate runs/student/$C-flat --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 8 --retrieve-uncited --split $SP --transcripts $TR --out reports/spark/q38_$C.json 2>&1 | tail -n 1 >> $R
done
echo "NANB3S DONE $(date +%H:%M)" >> $R
