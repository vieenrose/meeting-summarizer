#!/usr/bin/env bash
# 2026-11-06 masked DPO from merged-s2k1 (data/masked_s2k1.jsonl), export Q4_0, then s2k1 vs dpo on MS-dev/q12/ali20: Haiku contradiction, local 27B coverage. Usage: <pid to wait for>.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub PYTORCH_ALLOC_CONF=expandable_segments:True
PY=~/.venvs/lfm3/bin/python; W=/media/big-disk-2/lfm3; LC=$HOME/llama.cpp-lfm3; BIN=$LC/build-cuda/bin; R=reports/lfm3_s2km_dpo.txt; O=reports/coverage; mkdir -p $O
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
while kill -0 $1 2>/dev/null; do sleep 30; done; log start
$PY distill/dpo_masked.py --base $W/merged-s2k1 --rows data/masked_s2k1.jsonl --out /dev/null --check > logs/s2km_check.log 2>&1 || { log "check failed"; log "S2KM DPO END"; exit 1; }
CUDA_VISIBLE_DEVICES=0,1 ~/.venvs/lfm3/bin/torchrun --nproc_per_node 2 distill/dpo_masked.py --base $W/merged-s2k1 --rows data/masked_s2k1.jsonl --out $W/lora-s2km1 > logs/s2km_dpo.log 2>&1 || { log "DPO failed"; log "S2KM DPO END"; exit 1; }
log "DPO DONE"; grep -i 'val' logs/s2km_dpo.log | tail -n 5 | cut -c1-160 >> $R
CUDA_VISIBLE_DEVICES=0 $PY distill/lfm3_merge.py $W/merged-s2k1 $W/lora-s2km1 $W/merged-s2km1 && $PY $LC/convert_hf_to_gguf.py $W/merged-s2km1 --outtype bf16 --outfile $W/s2km1-bf16.gguf && $BIN/llama-quantize $W/s2km1-bf16.gguf runs/lfm3/s2km1-Q4_0.gguf Q4_0 || { log "export failed"; log "S2KM DPO END"; exit 1; }
SPL=("msdev data/split_msdev.json data/moneyshow/transcripts runs/v2/ms-gold-dev" "q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000" "ali20 data/split_ali20.json data/alimeeting/transcripts runs/v2/ali-gold")
CUDA_VISIBLE_DEVICES=1 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8761 --max-context 8192 --kv-capacity auto --max-concurrency 8 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/s2km_q38.log 2>&1 & Q=$!
until curl -sf localhost:8761/v1/models >/dev/null; do sleep 5; kill -0 $Q 2>/dev/null || { log "q38 died"; break; }; done
for M in s2k1 s2km1; do
  CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m runs/lfm3/$M-Q4_0.gguf --jinja -ngl 99 -c 98304 -fa on -ctk q4_0 -ctv q4_0 --port 8762 > logs/s2km_$M.log 2>&1 & G=$!
  until curl -sf localhost:8762/v1/models >/dev/null; do sleep 3; kill -0 $G 2>/dev/null || { log "$M server died"; break; }; done
  for S in "${SPL[@]}"; do read P SP TR GO <<< "$S"; C=d5g-$M-$P
    python3 eval/onepass_summary.py --url http://127.0.0.1:8762/v1 --model lfm3 --prose500f --max-tokens 1000 --seed 1 --split $SP --transcripts $TR --out runs/student/$C > logs/$C.out 2>&1
    python3 eval/judge_prose_tx.py --candidate runs/student/$C --judge-url haiku --judge-model haiku --parallel 4 --retrieve-uncited --split $SP --transcripts $TR --out reports/p500sel/$C.json 2>&1 | tail -n 1 >> $R
    python3 eval/judge_prose.py --units --candidate runs/student/$C --split $SP --gold $GO --judge-url http://127.0.0.1:8761/v1 --judge-model q38 --parallel 8 --out $O/$C.json 2>&1 | tail -n 1 >> $R
  done; kill $G; wait $G 2>/dev/null
done
kill $Q; log "S2KM DPO END"
