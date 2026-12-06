#!/usr/bin/env bash
# 2026-11-10 PLAN ARM (user request): same as spark_rd_sft2.sh but every target starts with a code-built plan line (topics + time ranges); starts after rdsft2.
# 2026-11-10 Stage B3 (plans/spark_dpo5.md): SFT round 2 from merged-dpo2 on the rdsft1 targets + filtered on-policy samples
# of rdsft10 under the shape grammar (scripts/spark_rd_b.sh T=rdb2). Real target length in the training prompt (user approved).
# Trains on both GPUs when GPU1 is free (q38 belongs to the peer session: never killed here), else on GPU0.
# Eval: 3 dev sets, RD prompt, without and with the grammar; shape first (eval/rd_shape.py), then q38 contradiction + coverage.
# Usage: spark_rd_sft2.sh [TAG=rdsft2] [SAMPLES=rdb2]
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub PYTORCH_ALLOC_CONF=expandable_segments:True RD_SENT_CHARS=36
PY=~/.venvs/lfm3/bin/python; W=$HOME/spark-rd; LC=$HOME/llama.cpp-lfm3; BIN=$LC/build-cuda/bin; R=reports/spark_rdb.txt; T=${1:-rdsft2p}; S=${2:-rdb2}; B=/media/big-disk-2/spark/merged-dpo2
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
q38() { curl -sf localhost:8791/v1/models >/dev/null && return; CUDA_VISIBLE_DEVICES=1 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8791 --max-context 16384 --kv-capacity auto --max-concurrency 8 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/rdb/q38.log 2>&1 & Q=$!
  until curl -sf localhost:8791/v1/models >/dev/null; do sleep 5; kill -0 $Q 2>/dev/null || { log "q38 died"; exit 1; }; done; }
:
if [ ! -s data/spark_${T}_rows.jsonl ]; then
  q38
  for s in moneyshow:data/moneyshow/transcripts ivod:data/v2/transcripts alimeeting:data/alimeeting/transcripts aishell4:data/aishell4/transcripts; do D=${s%%:*}; for k in 0 1 2 3 4 5 6 7; do C=$S-$D-s$k
    [ -d runs/student/${C}raw ] && python3 distill/rd_filter.py runs/student/${C}raw reports/spark/$C-flat.json runs/student/$C-clean --max-drop 0.3 --transcripts ${s#*:} > logs/rdb/filter-$C.out 2>&1
  done; done
  python3 distill/build_rd_rows2.py --plan --prefix $S --out data/spark_${T}_rows.jsonl ${ONP:+--onpolicy $ONP} >> $R 2>&1 || { log "rows failed"; exit 1; }
fi
if [ ! -d $W/lora-$T/epoch1 ]; then
  F=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1); [ "$F" -lt 6000 ] && { TG=0,1; NP=2; } || { TG=0; NP=1; }
  log "$T SFT start $(wc -l < data/spark_${T}_rows.jsonl) rows on GPU $TG"
  CUDA_VISIBLE_DEVICES=$TG ~/.venvs/lfm3/bin/torchrun --nproc_per_node $NP distill/lfm3_sft.py --base $B --rows data/spark_${T}_rows.jsonl --out $W/lora-$T --epochs 2 --lr 5e-5 --rank 16 --accum 4 --max-len 98304 --drop-long --memeff --val-sessions 6 --dropout 0.05 --weight-decay 0.01 > logs/spark_${T}_sft.log 2>&1 || { log "SFT failed"; exit 1; }
  grep -i "val" logs/spark_${T}_sft.log | tail -n 4 >> $R
fi
q38
for e in ${EPS:-1 0}; do
  [ -s $W/spark-$T$e.gguf ] || { CUDA_VISIBLE_DEVICES=0 $PY distill/lfm3_merge.py $B $W/lora-$T/epoch$e $W/merged-$T$e && $PY $LC/convert_hf_to_gguf.py $W/merged-$T$e --outtype bf16 --outfile $W/$T$e-bf16.gguf && $BIN/llama-quantize --token-embedding-type bf16 --tensor-type attn_output=q8_0 --tensor-type attn_gate=bf16 $W/$T$e-bf16.gguf $W/spark-$T$e.gguf Q4_K_M > logs/spark_${T}_export.log 2>&1 || { log "export $e failed"; exit 1; }; }
  CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m $W/spark-$T$e.gguf --jinja -ngl 999 -c 262144 --parallel 4 --no-context-shift --reasoning off --port 8797 > logs/rdb/srv_$T.log 2>&1 & G=$!
  until curl -sf localhost:8797/v1/models >/dev/null; do sleep 3; kill -0 $G 2>/dev/null || { log "server died"; exit 1; }; done
  for GM in "" g; do for X in "msdev data/split_msdev.json data/moneyshow/transcripts runs/v2/ms-gold-dev" "q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000" "ali20 data/split_ali20.json data/alimeeting/transcripts runs/v2/ali-gold"; do read P SP TR GO <<< "$X"; C=$T$e$GM-$P
    python3 eval/onepass_summary.py --url http://127.0.0.1:8797/v1 --model spark --prose-rd --rd-plan ${GM:+--rd-grammar} --max-tokens 3000 --parallel 4 --seed 1 --split $SP --transcripts $TR --out runs/student/$C > logs/rdb/$C.out 2>&1
    python3 eval/rd_shape.py $TR $C >> $R
    rm -rf runs/student/$C-flat; python3 eval/flatten_sections.py runs/student/$C runs/student/$C-flat
    python3 eval/judge_prose_tx.py --candidate runs/student/$C-flat --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 8 --retrieve-uncited --split $SP --transcripts $TR --out reports/spark/q38_$C.json 2>&1 | tail -n 1 | sed 's/^/q38judge /' >> $R
    python3 eval/judge_prose.py --units --candidate runs/student/$C-flat --split $SP --gold $GO --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 8 --out reports/coverage/$C.json 2>&1 | tail -n 1 >> $R
  done; done; kill $G; wait $G 2>/dev/null
done
log "$T DONE"
