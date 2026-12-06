#!/usr/bin/env bash
# 2026-11-11 the dev control rdsft1p1-{D} was generated with the old length rule (median 321-602 chars) while q38rd and the pool use RD_LEN 800+500/h
# → unfair baseline. Control regenerated on dev with the pool settings (grammar + plan, 800+500): greedy (ctlL) and T=0.9 seeds 1-2 (ctlLt9s1/2); q38 thinking judge on GPU1.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500; R=reports/dev_q38judge.txt; BIN=~/llama.cpp-lfm3/build-cuda/bin
CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m ~/spark-rd/spark-rdsft1p1.gguf --jinja -ngl 999 -c 262144 --parallel 4 --no-context-shift --reasoning off --port 8796 > logs/cov/srv_devctl.log 2>&1 & G=$!
until curl -sf localhost:8796/v1/models >/dev/null; do sleep 3; kill -0 $G 2>/dev/null || { echo "server died" >> $R; exit 1; }; done
for X in "msdev data/split_msdev.json data/moneyshow/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts"; do read P SP TR <<< "$X"
  python3 eval/onepass_summary.py --url http://127.0.0.1:8796/v1 --model spark --prose-rd --rd-grammar --rd-plan --max-tokens 4000 --parallel 4 --seed 1 --split $SP --transcripts $TR --out runs/student/ctlL-$P > logs/cov/ctlL-$P.out 2>&1
  for s in 1 2; do python3 eval/onepass_summary.py --url http://127.0.0.1:8796/v1 --model spark --prose-rd --rd-grammar --rd-plan --temperature 0.9 --max-tokens 4000 --parallel 4 --seed $s --split $SP --transcripts $TR --out runs/student/ctlLt9s$s-$P > logs/cov/ctlLt9s$s-$P.out 2>&1; done; done
kill $G; wait $G 2>/dev/null; export QA_THINK=1
for C in ctlL ctlLt9s1 ctlLt9s2; do for D in msdev q12 ali20; do python3 eval/qa_score_mcq.py data/qa_s40_cal/$D runs/student/$C-$D reports/dev_q38judge/$C-$D.json --url http://127.0.0.1:8791/v1 --model q38 --parallel 6 2>&1 | tail -n 1 | cut -c1-250 >> $R; done; done
echo "DEVCTL DONE $(date +%H:%M)" >> $R
