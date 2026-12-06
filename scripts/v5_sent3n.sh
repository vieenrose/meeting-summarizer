#!/usr/bin/env bash
# 2026-11-14 psent3 variant with NLL 0.2 on chosen (length/drift guard), trained on GPU1 while q38 is down (user OK).
# After training: restart q38 on GPU1, re-run psent3 contradiction watch, then (once psent3 eval is done) eval this arm on GPU0.
cd ~/meeting-summarizer; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=/media/big-disk-2/bolt4gb/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf; LL=$HOME/llama.cpp-lfm3
arm=sent3n; O=/home/luigi/models/v5-dpo-$arm
CUDA_VISIBLE_DEVICES=1 ~/.venvs/vllm/bin/python distill/dpo_long.py --base /home/luigi/models/bolt-bf16 --rows data/v5/sent_dpo_r3.jsonl --out $O --epochs 2 --nll 0.2 --beta 0.1 --saves-per-epoch 1 2>&1 | grep --line-buffered -v -e Warning -e "Loading weights" > logs/v5dpo/$arm.log
CUDA_VISIBLE_DEVICES=1 nohup /home/luigi/ninfer/build/apps/ninfer-serve /home/luigi/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8791 --max-context 98304 --kv-capacity auto --max-concurrency 8 --max-pending-requests 64 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 >> logs/q38_98k.log 2>&1 &
until curl -sf localhost:8791/v1/models >/dev/null; do sleep 10; done
echo "$(date +%H:%M) q38 back" >> reports/v5_nsweep.txt
scripts/v5_contr_watch2.sh psent3 > /dev/null 2>&1 &
AD=$(ls -d $O/step* | sort -V | tail -1); G=$AD/lora.gguf
~/.venvs/vllm/bin/python $LL/convert_lora_to_gguf.py --base /home/luigi/models/bolt-bf16 --outtype f16 --outfile $G $AD > logs/v5dpo/gguf_$arm.log 2>&1 || { echo "$arm gguf failed" >> reports/v5_nsweep.txt; exit 1; }
until grep -q "V5 SENT3 DONE" reports/v5_nsweep.txt; do sleep 120; done
scripts/v5_contr_watch2.sh p$arm > /dev/null 2>&1 &
LORA=$G scripts/v5_lora_eval.sh p$arm $M 32 "1 2 3 4" 8797 0
echo "V5 SENT3N DONE $(date +%H:%M)" >> reports/v5_nsweep.txt
