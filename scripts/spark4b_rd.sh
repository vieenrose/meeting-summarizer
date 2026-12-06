#!/usr/bin/env bash
# 2026-11-11 user: try Spark-X2.6 4B in parallel. Zero-shot 4B Q4_K_M with the RD grammar + plan (same settings as control rdsft1p1u85), seed 2, 3 dev sets, q38 judge.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
BIN=~/llama.cpp-lfm3/build-cuda/bin; R=reports/spark4b_rd.txt; U=http://127.0.0.1:8799/v1
CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m /media/big-disk-2/spark/Spark-X2.6-4B-Q4_K_M.gguf --jinja -ngl 999 -c 180000 --parallel 2 --no-context-shift --reasoning off --port 8799 > logs/cov/srv_4b.log 2>&1 & G=$!
until curl -sf localhost:8799/v1/models >/dev/null; do sleep 3; kill -0 $G || { echo "SERVER FAILED" >> $R; exit 1; }; done
echo "vram after load: $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | grep "^$G" )" >> $R
for S in "msdev|data/split_msdev.json|data/moneyshow/transcripts|runs/v2/ms-gold-dev" "q12|data/split_rt_quick12.json|data/v2/transcripts|runs/v2/w4000" "ali20|data/split_ali20.json|data/alimeeting/transcripts|runs/v2/ali-gold"; do IFS='|' read T SP TR GO <<< "$S"
  C=sp4brds2-$T; echo "== $C $(date -u +%H:%M)" >> $R
  env RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500 python3 eval/onepass_summary.py --url $U --model spark --prose-rd --rd-grammar --rd-plan --max-tokens 4000 --parallel 2 --seed 2 --split $SP --transcripts $TR --out runs/student/$C > logs/cov/$C.out 2>&1
  echo "outputs $(ls runs/student/$C | wc -l) vram $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | grep "^$G")" >> $R
  python3 eval/rd_shape.py runs/student/$C 2>&1 | tail -n 2 >> $R
  rm -rf runs/student/$C-flat; python3 eval/flatten_sections.py runs/student/$C runs/student/$C-flat
  python3 eval/judge_prose_tx.py --candidate runs/student/$C-flat --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --retrieve-uncited --split $SP --transcripts $TR --out reports/spark/q38_$C.json 2>&1 | tail -n 1 | sed 's/^/q38judge /' >> $R
  python3 eval/judge_prose.py --units --candidate runs/student/$C-flat --split $SP --gold $GO --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --out reports/coverage/$C.json 2>&1 | tail -n 1 >> $R
done; kill $G; echo "4B DONE $(date -u +%H:%M)" >> $R
