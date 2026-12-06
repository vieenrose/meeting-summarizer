#!/usr/bin/env bash
# 2026-11-10 issue #1 round: SFT merged-dpo2 on the filtered RD targets (rdt2-*-c2, plan plans/spark_rd_sft.md, review B1-B4),
# then eval PROMPT_PROSE_RD on MS-dev/q12/ali20 with both judges on the flattened text. Training on both GPUs (q38 unloaded), eval on GPU0 + q38 on GPU1.
# Waits for the IVOD targets (IVQ_DONE) and for GPU0 (dpo5b DONE, no dpo_masked, no peer llama-server on 8793).
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
PY=~/.venvs/lfm3/bin/python; W=$HOME/spark-rd; LC=$HOME/llama.cpp-lfm3; BIN=$LC/build-cuda/bin; R=reports/spark_rd.txt; T=${T:-rdsft1}; B=/media/big-disk-2/spark/merged-dpo2
mkdir -p $W
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
until grep -q IVQ_DONE logs/ivq/run.out && grep -q "${WAIT_TAG:-dpo5c} DONE" reports/spark_dpo5.txt && ! pgrep -f "[d]po_masked.py" >/dev/null && ! pgrep -f "[l]lama-server.*port 8793" >/dev/null; do sleep 60; done
python3 distill/build_rd_rows.py --out data/spark_${T}_rows.jsonl >> $R 2>&1 || { log "rows failed"; exit 1; }
log "$T SFT start $(wc -l < data/spark_${T}_rows.jsonl) rows"
# user 05:12 "use both gpus to train": q38 is unloaded for the training and reloaded for the eval
QP=$(pgrep -f "[n]infer-serve.*port 8791"); [ -n "$QP" ] && kill $QP; while pgrep -f "[n]infer-serve.*port 8791" >/dev/null; do sleep 5; done
CUDA_VISIBLE_DEVICES=0,1 ~/.venvs/lfm3/bin/torchrun --nproc_per_node 2 distill/lfm3_sft.py --base $B --rows data/spark_${T}_rows.jsonl --out $W/lora-$T --epochs 2 --lr 5e-5 --rank 16 --accum 4 --max-len 98304 --drop-long --memeff --val-sessions 6 --dropout 0.05 --weight-decay 0.01 > logs/spark_${T}_sft.log 2>&1 || { log "SFT failed"; exit 1; }
grep -i "val" logs/spark_${T}_sft.log | tail -4 >> $R
CUDA_VISIBLE_DEVICES=1 nohup $(cat $HOME/.claude/jobs/ed4b1401/tmp/q38cmd.txt) > logs/rft_q38.log 2>&1 &
until curl -sf localhost:8791/v1/models >/dev/null; do sleep 5; done
for e in 0 1; do
  CUDA_VISIBLE_DEVICES=0 $PY distill/lfm3_merge.py $B $W/lora-$T/epoch$e $W/merged-$T$e && $PY $LC/convert_hf_to_gguf.py $W/merged-$T$e --outtype bf16 --outfile $W/$T$e-bf16.gguf && $BIN/llama-quantize --token-embedding-type bf16 --tensor-type attn_output=q8_0 --tensor-type attn_gate=bf16 $W/$T$e-bf16.gguf $W/spark-$T$e.gguf Q4_K_M > logs/spark_${T}_export.log 2>&1 || { log "export $e failed"; exit 1; }
  CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m $W/spark-$T$e.gguf --jinja -ngl 999 -c 262144 --parallel 4 --no-context-shift --reasoning off --port 8795 > logs/rd_srv.log 2>&1 & G=$!
  until curl -sf localhost:8795/v1/models >/dev/null; do sleep 3; kill -0 $G 2>/dev/null || { log "server died"; exit 1; }; done
  for S in "msdev data/split_msdev.json data/moneyshow/transcripts runs/v2/ms-gold-dev" "q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000" "ali20 data/split_ali20.json data/alimeeting/transcripts runs/v2/ali-gold"; do read P SP TR GO <<< "$S"; C=$T$e-$P
    python3 eval/onepass_summary.py --url http://127.0.0.1:8795/v1 --model spark --prose-rd --max-tokens 3000 --parallel 4 --seed 1 --split $SP --transcripts $TR --out runs/student/$C > logs/$C.out 2>&1
    log "$C capped $(grep -c "'completion_tokens': 3000" logs/$C.out)"
    rm -rf runs/student/$C-flat; python3 eval/flatten_sections.py runs/student/$C runs/student/$C-flat
    python3 eval/judge_prose_tx.py --candidate runs/student/$C-flat --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 8 --retrieve-uncited --split $SP --transcripts $TR --out reports/spark/q38_$C.json 2>&1 | tail -n 1 | sed 's/^/q38judge /' >> $R
    python3 eval/judge_prose.py --units --candidate runs/student/$C-flat --split $SP --gold $GO --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 8 --out reports/coverage/$C.json 2>&1 | tail -n 1 >> $R
  done; kill $G; wait $G 2>/dev/null
done
log "$T DONE"
