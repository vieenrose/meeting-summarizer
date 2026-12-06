#!/usr/bin/env bash
# 2026-11-11 chunked RD arm (eval/rd_chunked.py) on q12, model M (default rdsft1p1), seeds "$@". Short sessions come from the one-pass run ${SH}s$k-q12.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
BIN=~/llama.cpp-lfm3/build-cuda/bin; M=${M:-rdsft1p1}; SH=${SH:-rdsft1p1u85}; A=${A:-${M}ch}; R=reports/spark_rdchunk.txt; W=runs/student/_ch-q12; SP=data/split_rt_quick12.json; TR=data/v2/transcripts
CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m ~/spark-rd/spark-$M.gguf --jinja -ngl 999 -c 160000 --parallel 4 --no-context-shift --reasoning off --port 8796 > logs/cov/srv_chunk.log 2>&1 & G=$!
until curl -sf localhost:8796/v1/models >/dev/null; do sleep 3; kill -0 $G || exit 1; done
for k in "$@"; do C=$A"s"$k-q12; echo "== $C chunked $(date -u +%H:%M)" >> $R
  env RD_SENT_CHARS=36 RD_LEN_A=300 RD_LEN_B=500 RD_TOPICS=2,3 RD_TOPIC_DIV=2.5 python3 eval/onepass_summary.py --url http://127.0.0.1:8796/v1 --model spark --prose-rd --rd-grammar --rd-plan --max-tokens 2500 --parallel 4 --seed $k --split $W/split.json --transcripts $W/tx --out runs/student/_ch-$C > logs/cov/$C.out 2>&1
  python3 eval/rd_chunked.py merge $SP $W runs/student/_ch-$C runs/student/${SH}s$k-q12 runs/student/$C >> $R
  rm -rf runs/student/$C-flat; python3 eval/flatten_sections.py runs/student/$C runs/student/$C-flat
  python3 eval/judge_prose_tx.py --candidate runs/student/$C-flat --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --retrieve-uncited --split $SP --transcripts $TR --out reports/spark/q38_$C.json 2>&1 | tail -n 1 | sed 's/^/q38judge /' >> $R
  python3 eval/judge_prose.py --units --candidate runs/student/$C-flat --split $SP --gold runs/v2/w4000 --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --out reports/coverage/$C.json 2>&1 | tail -n 1 >> $R
done; kill $G; echo "CHUNK DONE" >> $R
