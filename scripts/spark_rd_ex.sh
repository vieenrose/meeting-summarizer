#!/usr/bin/env bash
# 2026-11-11 (user "ok go ahead"): q12, model M, seeds "$@". (0) backfill ivod_16555 in the one-pass control (2 slots: 66k prompt tokens
# did not fit 65 536/slot) and rejudge on 13 sessions; (1) chm = chunked arm at matched length (14-18 sentences/chunk);
# (2) ex = extract-then-write: lines cited by the chunk summaries of ${M}chs$k (+-1 line) -> condensed transcript -> normal one-pass RD run.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
BIN=~/llama.cpp-lfm3/build-cuda/bin; M=${M:-rdsft1p1}; SH=${SH:-rdsft1p1u85}; R=reports/spark_rdex.txt; W=runs/student/_ch-q12; SP=data/split_rt_quick12.json; TR=data/v2/transcripts; U=http://127.0.0.1:8797/v1
for p in ${WAITPIDS:-}; do while kill -0 $p 2>/dev/null; do sleep 20; done; done
CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m ~/spark-rd/spark-$M.gguf --jinja -ngl 999 -c 180000 --parallel 2 --no-context-shift --reasoning off --port 8797 > logs/cov/srv_ex.log 2>&1 & G=$!
until curl -sf localhost:8797/v1/models >/dev/null; do sleep 3; kill -0 $G || exit 1; done
judge() { C=$1; rm -rf runs/student/$C-flat; python3 eval/flatten_sections.py runs/student/$C runs/student/$C-flat
  python3 eval/judge_prose_tx.py --candidate runs/student/$C-flat --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --retrieve-uncited --split $SP --transcripts $TR --out reports/spark/q38_$C.json 2>&1 | tail -n 1 | sed 's/^/q38judge /' >> $R
  python3 eval/judge_prose.py --units --candidate runs/student/$C-flat --split $SP --gold runs/v2/w4000 --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --out reports/coverage/$C.json 2>&1 | tail -n 1 >> $R; }
gen() { env RD_SENT_CHARS=36 "${@:4}" python3 eval/onepass_summary.py --url $U --model spark --prose-rd --rd-grammar --rd-plan --max-tokens 4000 --seed $k --split $1 --transcripts $2 --out $3; }
echo '{"heldout": ["ivod_16555"]}' > $W/one16555.json
for k in "$@"; do
  C=${SH}s$k-q12; echo "== $C backfill 16555 $(date -u +%H:%M)" >> $R
  if [ ! -f runs/student/$C/ivod_16555.json ]; then gen $W/one16555.json $TR runs/student/$C > logs/cov/$C-16555.out 2>&1
    for f in reports/spark/q38_$C.json reports/coverage/$C.json; do cp -n $f ${f%.json}.n12.json; done; judge $C; fi
  C=${M}chms$k-q12; echo "== $C chunked, matched length $(date -u +%H:%M)" >> $R
  gen $W/split.json $W/tx runs/student/_ch-$C RD_LEN_A=600 RD_LEN_B=0 RD_TOPICS=2,2 RD_TOPIC_DIV=2.4 > logs/cov/$C.out 2>&1
  python3 eval/rd_chunked.py merge $SP $W runs/student/_ch-$C runs/student/${SH}s$k-q12 runs/student/$C >> $R; judge $C
  C=${M}exs$k-q12; W2=runs/student/_ex-q12-s$k; echo "== $C extract-then-write $(date -u +%H:%M)" >> $R
  python3 eval/rd_chunked.py condense $SP $TR $W runs/student/_ch-${M}chs$k-q12 $W2 | tail -n 1 >> $R
  gen $W2/split.json $W2/tx runs/student/$C > logs/cov/$C.out 2>&1
  for s in $(python3 -c "import json;print(' '.join(json.load(open('$W/short.json'))))"); do cp -n runs/student/${SH}s$k-q12/$s.json runs/student/$C/; done
  echo "sessions $(ls runs/student/$C | wc -l)" >> $R; judge $C
done; kill $G; echo "EX DONE $(date -u +%H:%M)" >> $R
