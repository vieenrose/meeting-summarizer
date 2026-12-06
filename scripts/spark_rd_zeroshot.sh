#!/usr/bin/env bash
# 2026-11-09 issue #1: dpo3 zero-shot with PROMPT_PROSE_RD (topic sections + decisions/actions, proportional length) vs dpo3 500F.
# Spark on GPU0 port 8793 (beside dpo4 sampling); shares the dpo4 q38 on 8791; readability by Haiku. Server stops before judging.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
W=/media/big-disk-2/spark; BIN=$HOME/llama.cpp-lfm3/build-cuda/bin; R=reports/spark_rd.txt; T=rd0
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m $W/spark-dpo3.gguf --jinja -ngl 999 -c 131072 --parallel 1 --no-context-shift --reasoning off --port 8793 > logs/rd_srv.log 2>&1 & G=$!
until curl -sf localhost:8793/v1/models >/dev/null; do sleep 3; kill -0 $G 2>/dev/null || { log "server died"; exit 1; }; done
SETS=("msdev data/split_msdev.json data/moneyshow/transcripts runs/v2/ms-gold-dev" "q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000" "ali20 data/split_ali20.json data/alimeeting/transcripts runs/v2/ali-gold")
log "$T generate"
for S in "${SETS[@]}"; do read P SP TR GO <<< "$S"; C=$T-$P
  python3 eval/onepass_summary.py --url http://127.0.0.1:8793/v1 --model spark --prose-rd --max-tokens 3000 --seed 1 --split $SP --transcripts $TR --out runs/student/${C}raw > logs/$C.out 2>&1
  python3 eval/trim_summary.py runs/student/${C}raw runs/student/${C}sec
  python3 eval/flatten_sections.py runs/student/${C}sec runs/student/$C
done
kill $G; wait $G 2>/dev/null
for S in "${SETS[@]}"; do read P SP TR GO <<< "$S"; C=$T-$P
  python3 eval/judge_readability.py --candidate runs/student/$C --split $SP --transcripts $TR --out reports/spark/rd_$C.json 2>&1 | tail -n 1 >> $R
  [ -s reports/spark/rd_dpo3-$P.json ] || python3 eval/judge_readability.py --candidate runs/student/dpo3-$P --field prose --split $SP --transcripts $TR --out reports/spark/rd_dpo3-$P.json 2>&1 | tail -n 1 >> $R
  python3 eval/judge_prose_tx.py --candidate runs/student/$C --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --retrieve-uncited --split $SP --transcripts $TR --out reports/spark/q38_$C.json 2>&1 | tail -n 1 | sed 's/^/q38judge /' >> $R
  python3 eval/judge_prose.py --units --candidate runs/student/$C --split $SP --gold $GO --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --out reports/coverage/$C.json 2>&1 | tail -n 1 >> $R
done
log "$T DONE"
