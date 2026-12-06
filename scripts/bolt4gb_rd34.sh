#!/usr/bin/env bash
# 2026-11-11 user: reference point — NVIDIA Nemotron-3.5-Bolt-E4B-4GB (official Q4_K_M GGUF), one-pass RD pipeline on GPU0, scored by questionnaires.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500
BIN=$HOME/llama.cpp-lfm3/build-cuda/bin; M=/media/big-disk-2/bolt4gb/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf; R=reports/qa_bolt4gb.txt; while kill -0 3771196 2>/dev/null && pgrep -f "^python3 eval/onepass_summary.py --url http://127.0.0.1:8798" >/dev/null; do sleep 10; done; mkdir -p logs/rdb
until [ -s $M ] && ! pgrep -x hf >/dev/null; do sleep 20; done
CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m $M --jinja -ngl 999 -c 0 --parallel 1 --no-context-shift --reasoning off --port 8798 > logs/rdb/srv_bolt4gb.log 2>&1 & G=$!
until curl -sf localhost:8798/v1/models >/dev/null; do sleep 3; kill -0 $G 2>/dev/null || { echo "server died" >> $R; exit 1; }; done
for S in 3 4; do for X in "msdev data/split_msdev.json data/moneyshow/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts"; do read P SP TR <<< "$X"; C=bolt4gb-$P-s$S
  python3 eval/onepass_summary.py --url http://127.0.0.1:8798/v1 --model bolt --prose-rd --rd-plan --rd-grammar --max-tokens 3000 --parallel 1 --seed $S --split $SP --transcripts $TR --out runs/student/$C > logs/rdb/$C.out 2>&1
  python3 eval/rd_shape.py $TR $C >> $R
done; done; kill $G; wait $G 2>/dev/null
for S in 3 4; do for T in msdev q12 ali20; do C=bolt4gb-$T-s$S
  python3 eval/qa_score_mcq.py data/qa_big_mcq/$T runs/student/$C reports/qa_big/$C.mcq.json 2>&1 | tail -n 1 >> $R
  python3 eval/qa_score.py data/qa_big/$T runs/student/$C reports/qa_big/$C.json 2>&1 | tail -n 1 >> $R; done; done
echo "BOLT4GB S34 DONE $(date +%H:%M)" >> $R
