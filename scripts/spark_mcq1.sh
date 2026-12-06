#!/usr/bin/env bash
# 2026-11-11 MCQ round 1 (goal: Spark 1.7B as close as possible to q38 RD on the calibrated salient MCQ; judge = q38 thinking on GPU1, never killed).
# LoRA SFT from the control (merged-rdsft1p1) on the best on-policy sample per pool meeting (distill/build_mcq_rows.py), GPU0 only.
# Eval on the 3 dev sets with the pool settings (grammar + plan, RD_LEN 800+500, greedy): shape, MCQ on data/qa_s40_cal, q38 contradiction.
# Usage: spark_mcq1.sh TAG ROWS [WAIT_PID]
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub PYTORCH_ALLOC_CONF=expandable_segments:True RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500
PY=~/.venvs/lfm3/bin/python; W=$HOME/spark-rd; LC=$HOME/llama.cpp-lfm3; BIN=$LC/build-cuda/bin; R=reports/spark_mcq1.txt; T=$1; ROWS=$2; B=$W/merged-rdsft1p1
log() { echo "$(date +%m-%d\ %H:%M) $*" >> $R; }
[ -n "$3" ] && while kill -0 $3 2>/dev/null; do sleep 30; done
if [ ! -d $W/lora-$T/epoch1 ]; then log "$T SFT start $(wc -l < $ROWS) rows"
  CUDA_VISIBLE_DEVICES=0 ~/.venvs/lfm3/bin/torchrun --nproc_per_node 1 distill/lfm3_sft.py --base $B --rows $ROWS --out $W/lora-$T --epochs ${EPOCHS:-2} --lr ${LR:-5e-5} --rank 16 --accum 4 --max-len 98304 --drop-long --memeff --val-sessions 6 --dropout 0.05 --weight-decay 0.01 > logs/spark_${T}_sft.log 2>&1 || { log "$T SFT failed"; exit 1; }
  grep -i "val" logs/spark_${T}_sft.log | tail -n 4 >> $R; fi
for e in ${EPS:-1 0}; do
  [ -s $W/spark-$T$e.gguf ] || { CUDA_VISIBLE_DEVICES=0 $PY distill/lfm3_merge.py $B $W/lora-$T/epoch$e $W/merged-$T$e && $PY $LC/convert_hf_to_gguf.py $W/merged-$T$e --outtype bf16 --outfile $W/$T$e-bf16.gguf && $BIN/llama-quantize --token-embedding-type bf16 --tensor-type attn_output=q8_0 --tensor-type attn_gate=bf16 $W/$T$e-bf16.gguf $W/spark-$T$e.gguf Q4_K_M; } > logs/spark_${T}${e}_export.log 2>&1 || { log "$T$e export failed"; exit 1; }
  CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m $W/spark-$T$e.gguf --jinja -ngl 999 -c 262144 --parallel 4 --no-context-shift --reasoning off --port 8797 > logs/rdb/srv_$T.log 2>&1 & G=$!
  until curl -sf localhost:8797/v1/models >/dev/null; do sleep 3; kill -0 $G 2>/dev/null || { log "server died"; exit 1; }; done
  for X in "msdev data/split_msdev.json data/moneyshow/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts"; do read P SP TR <<< "$X"; C=$T$e-$P
    python3 eval/onepass_summary.py --url http://127.0.0.1:8797/v1 --model spark --prose-rd --rd-grammar --rd-plan --max-tokens 4000 --parallel 4 --seed 1 --split $SP --transcripts $TR --out runs/student/$C > logs/rdb/$C.out 2>&1; done
  kill $G; wait $G 2>/dev/null
  for X in "msdev data/split_msdev.json data/moneyshow/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts"; do read P SP TR <<< "$X"; C=$T$e-$P
    python3 eval/rd_shape.py $TR $C >> $R
    QA_THINK=1 python3 eval/qa_score_mcq.py data/qa_s40_cal/$P runs/student/$C reports/dev_q38judge/$C.json --url http://127.0.0.1:8791/v1 --model q38 --parallel 6 2>&1 | tail -n 1 | cut -c1-250 >> $R
    rm -rf runs/student/$C-flat; python3 eval/flatten_sections.py runs/student/$C runs/student/$C-flat
    python3 eval/judge_prose_tx.py --candidate runs/student/$C-flat --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 8 --retrieve-uncited --split $SP --transcripts $TR --out reports/spark/q38_$C.json 2>&1 | tail -n 1 | sed 's/^/q38judge /' >> $R
  done; done
log "$T DONE"
