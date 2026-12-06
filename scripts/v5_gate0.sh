#!/usr/bin/env bash
# 2026-11-16 Gate 0 (plan §7.3, validated by user): does the psent3n gain survive merge + requantisation?
#   g0mc = bolt-bf16 + psent3n merged (bf16) -> own imatrix -> Q4_K_M           (the artefact that would ship)
#   g0bc = bolt-bf16 -> own imatrix -> Q4_K_M, same recipe, no LoRA             (requantised-base control, same batch)
# Compact format, 4 seeds, q12 msdev ali20. Compare with ps3nc (runtime LoRA on the shipped Q4) and pbc (shipped Q4).
cd ~/meeting-summarizer; LL=$HOME/llama.cpp-lfm3; W=/media/big-disk-2/v5g0; H=/home/luigi/models/v5g0m; mkdir -p $H; PY=~/.venvs/vllm/bin/python
R=reports/gate0.txt; L=logs/v5dpo/gate0.log; fail() { echo "$(date +%H:%M) GATE0 FAILED: $1" >> $R; exit 1; }
echo "$(date +%H:%M) GATE0 start" >> $R
CUDA_VISIBLE_DEVICES="" $PY - > $L 2>&1 <<'P' || fail merge
import torch; from transformers import AutoModelForCausalLM, AutoTokenizer; from peft import PeftModel
b = "/home/luigi/models/bolt-bf16"
m = AutoModelForCausalLM.from_pretrained(b, torch_dtype=torch.bfloat16, trust_remote_code=True)
m = PeftModel.from_pretrained(m, "/home/luigi/models/v5-dpo-sent3n/step1026").merge_and_unload()
m.save_pretrained("/home/luigi/models/v5g0m/hf"); AutoTokenizer.from_pretrained(b).save_pretrained("/home/luigi/models/v5g0m/hf")
P
for f in /home/luigi/models/bolt-bf16/*.jinja /home/luigi/models/bolt-bf16/generation_config.json; do cp -n $f $H/hf/; done
$PY $LL/convert_hf_to_gguf.py $H/hf --outtype bf16 --outfile $H/m-bf16.gguf >> $L 2>&1 || fail convert
rm -r $H/hf
imq() {   # NAME BF16
  CUDA_VISIBLE_DEVICES=0 $LL/build-cuda/bin/llama-imatrix -m $2 -f $W/calib.txt -o $W/$1.imatrix -ngl 999 -c 2048 --chunks 200 >> $L 2>&1 || fail "imatrix $1"
  $LL/build-cuda/bin/llama-quantize --imatrix $W/$1.imatrix $2 $W/$1-q4km.gguf Q4_K_M >> $L 2>&1 || fail "quantize $1"
}
imq g0m $H/m-bf16.gguf; rm $H/m-bf16.gguf
imq g0b /media/big-disk-2/v5a0/b0-bf16.gguf
echo "$(date +%H:%M) GATE0 quantised" >> $R
while kill -0 2394912 2>/dev/null; do sleep 60; done     # cap-2000 arm on GPU0: 3 Bolt servers + d3 OOM
export RD_LO_FLOOR=2 RD_MEET_TOPICS=3,6 RD_LEN_A=500 RD_LEN_B=250 RD_PART_FLOOR=300 RD_LEN_CAP=1200
for x in g0mc:g0m g0bc:g0b; do t=${x%%:*}
  scripts/v5_contr_watch2.sh $t > /dev/null 2>&1 &
  scripts/v5_lora_eval.sh $t $W/${x#*:}-q4km.gguf 32 "1 2 3 4" 8797 0 "q12 msdev ali20"
  echo "$(date +%H:%M) $t generated" >> $R
done
echo "GATE0 DONE $(date +%H:%M)" >> $R
