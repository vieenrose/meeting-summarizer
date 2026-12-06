#!/usr/bin/env bash
# 2026-11-15 review A0: is the rwA1/rwB1 damage the deployment path (bf16 LoRA f16 on Q4_K_M base) rather than DPO?
# Arms (seed 1, n32k dev): b0q = bolt-bf16 -> our own Q4_K_M (no LoRA; checks our quant vs the shipped Q4);
#                          mA1q = rwA1 merged in bf16 -> Q4_K_M.  Compare with bolt32T24 (shipped Q4) and prwA1 (runtime LoRA).
cd ~/meeting-summarizer; LL=$HOME/llama.cpp-lfm3; W=/media/big-disk-2/v5a0; mkdir -p $W
PY=~/.venvs/vllm/bin/python
CUDA_VISIBLE_DEVICES=0 $PY - <<'EOF' > logs/v5dpo/a0_merge.log 2>&1
import torch; from transformers import AutoModelForCausalLM, AutoTokenizer; from peft import PeftModel
b = "/home/luigi/models/bolt-bf16"
m = AutoModelForCausalLM.from_pretrained(b, torch_dtype=torch.bfloat16, trust_remote_code=True)
m = PeftModel.from_pretrained(m, "/home/luigi/models/v5-dpo-rwA1/step27").merge_and_unload()
m.save_pretrained("/media/big-disk-2/v5a0/mA1-hf"); AutoTokenizer.from_pretrained(b).save_pretrained("/media/big-disk-2/v5a0/mA1-hf")
EOF
for f in /home/luigi/models/bolt-bf16/*.jinja /home/luigi/models/bolt-bf16/generation_config.json; do cp -n $f $W/mA1-hf/; done
for x in b0:/home/luigi/models/bolt-bf16 mA1:$W/mA1-hf; do n=${x%%:*}; s=${x#*:}
  $PY $LL/convert_hf_to_gguf.py $s --outtype bf16 --outfile $W/$n-bf16.gguf >> logs/v5dpo/a0_conv.log 2>&1 || { echo "a0 $n convert failed" >> reports/v5_nsweep.txt; exit 1; }
  $LL/build-cuda/bin/llama-quantize $W/$n-bf16.gguf $W/$n-q4km.gguf Q4_K_M >> logs/v5dpo/a0_conv.log 2>&1; rm $W/$n-bf16.gguf
  scripts/v5_contr_watch2.sh ${n}q > /dev/null 2>&1 &
  scripts/v5_lora_eval.sh ${n}q $W/$n-q4km.gguf 32 "1" 8797 0
done
echo "V5 A0 DONE $(date +%H:%M)" >> reports/v5_nsweep.txt
