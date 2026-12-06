#!/usr/bin/env bash
# 2026-11-15 G0bis (review cond. 2): bolt-q4deq (zero LoRA merge = itself) -> bf16 GGUF -> own imatrix (train parts) -> Q4_K_M; eval vs NVIDIA Q4 same batch, 4 seeds.
cd ~/meeting-summarizer; LL=$HOME/llama.cpp-lfm3; W=/media/big-disk-2/v5g0; mkdir -p $W; PY=~/.venvs/vllm/bin/python
M=/media/big-disk-2/bolt4gb/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf
python3 - > $W/calib.txt <<'P'
import glob,random; random.seed(0); fs=[]
for d in ["aishell4","ivod","moneyshow"]: fs+=sorted(glob.glob(f"data/v5/n32k/{d}/transcripts/*.txt"))
random.shuffle(fs); n=0
for f in fs:
    t=open(f,encoding="utf-8").read()[:6000]; print(t); n+=len(t)
    if n>400000: break
P
$PY $LL/convert_hf_to_gguf.py /home/luigi/models/bolt-q4deq --outtype bf16 --outfile $W/q4deq-bf16.gguf > logs/v5dpo/g0_conv.log 2>&1 || { echo "g0 convert failed" >> reports/v5_nsweep.txt; exit 1; }
CUDA_VISIBLE_DEVICES=0 $LL/build-cuda/bin/llama-imatrix -m $W/q4deq-bf16.gguf -f $W/calib.txt -o $W/imatrix.dat -ngl 999 -c 2048 --chunks 200 > logs/v5dpo/g0_imat.log 2>&1 || { echo "g0 imatrix failed" >> reports/v5_nsweep.txt; exit 1; }
$LL/build-cuda/bin/llama-quantize --imatrix $W/imatrix.dat $W/q4deq-bf16.gguf $W/g0-q4km.gguf Q4_K_M >> logs/v5dpo/g0_conv.log 2>&1; rm $W/q4deq-bf16.gguf
scripts/v5_contr_watch2.sh g0q > /dev/null 2>&1 &
scripts/v5_lora_eval.sh g0q $W/g0-q4km.gguf 32 "1 2 3 4" 8797 0
scripts/v5_contr_watch2.sh pbq > /dev/null 2>&1 &
scripts/v5_lora_eval.sh pbq $M 32 "1 2 3 4" 8797 0
echo "V5 G0BIS DONE $(date +%H:%M)" >> reports/v5_nsweep.txt
