#!/usr/bin/env bash
# 2026-11-15 A0b: b0q (plain Q4_K_M of bolt-bf16, no imatrix) = 19 % ali20 vs shipped imatrix Q4 12 % -> quant is the suspect.
# Eval unquantized bf16 GGUF: base (b0f) and rwA1 merged (mA1f), seed 1, n32k dev.
cd ~/meeting-summarizer; LL=$HOME/llama.cpp-lfm3; W=/media/big-disk-2/v5a0; PY=~/.venvs/vllm/bin/python
for x in b0:/home/luigi/models/bolt-bf16 mA1:$W/mA1-hf; do n=${x%%:*}; s=${x#*:}
  [ -f $W/$n-bf16.gguf ] || $PY $LL/convert_hf_to_gguf.py $s --outtype bf16 --outfile $W/$n-bf16.gguf >> logs/v5dpo/a0_conv.log 2>&1
  scripts/v5_contr_watch2.sh ${n}f > /dev/null 2>&1 &
  scripts/v5_lora_eval.sh ${n}f $W/$n-bf16.gguf 32 "1" 8797 0
done
echo "V5 A0B DONE $(date +%H:%M)" >> reports/v5_nsweep.txt
