#!/usr/bin/env bash
# Night 2026-10-05 (user: "you have all night to make better ft"): LoRA task arithmetic. DPO lowered errors
# but also coverage; v1 + λ·(DPO − its init v8s) with λ = 0.5 may keep v1's coverage and part of the gain.
# Exact soups by distill/lora_soup.py (rank 48). Same chain and quick eval (13 sessions, 4k) as e4b_dpo2.sh.
set -uo pipefail
cd /home/luigi/meeting-summarizer
PY=~/.venvs/vllm/bin/python
until grep -q "PLE TARGETED DONE" reports/ple_ablation.txt 2>/dev/null; do sleep 60; done
for T in soup-d1h soup-d2h; do
pkill -f "[s]erved-model-name judge"; sleep 40
CUDA_VISIBLE_DEVICES=0 $PY distill/gptq_mobile.py --base /dev/shm/mobile4-tf --lora runs/sft/mobile4/$T/qat_lora.safetensors --damp 0.001 \
  --group 6 --out /dev/shm/mobile4-gptq-$T > logs/gptq_mobile4_$T.log 2>&1 || { echo "$T GPTQ FAILED"; continue; }
echo "== $T"; grep "val loss" logs/gptq_mobile4_$T.log
$PY eval/dpo_margin.py --pairs data/train/agent_dpo_pairs_onp_fixonly.jsonl --model /dev/shm/mobile4-gptq-$T --ref /dev/shm/mobile4-gptq-v8s 2>&1 | tail -1
PATH=$HOME/.venvs/litertlm/bin:$PATH LITERT_UNPACKED=/dev/shm/ltunpack/google4 /dev/shm/ltvenv/bin/python distill/inject_litertlm.py --mobile /dev/shm/mobile4-gptq-$T \
  --activation-type fp32 --no-prefill-1024 --tflite-out /dev/shm/e4b_${T}_main.tflite --out /dev/shm/e4b_$T.litertlm 2>&1 | tail -2
rm -f /dev/shm/e4b_$T.litertlm
/dev/shm/ltvenv/bin/python /dev/shm/litertlm-fork/contrib/mobile_fused_attention/python/rewrite_mobile_attention.py /dev/shm/e4b_${T}_main.tflite /dev/shm/e4b_${T}_fused.tflite 2>&1 | tail -2
rm -f /dev/shm/e4b_${T}_main.tflite
nohup ~/.venvs/cu13/bin/python -m vllm.entrypoints.openai.api_server --model bahadirakdemir/gemma-4-31B-it-text-fp8 \
  --served-model-name judge --tensor-parallel-size 2 --max-model-len 24000 --gpu-memory-utilization 0.62 \
  --max-num-seqs 8 --port 8700 > logs/judge_8700.log 2>&1 &
DEPLOY4K="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096"
bash scripts/mfa_quick.sh e4b$T /dev/shm/e4bfin.dir /dev/shm/e4b_${T}_fused.tflite /dev/shm/mfa/e4b_$T.wcache 4096 4 9391 "$DEPLOY4K"
until curl -sf localhost:8700/v1/models >/dev/null; do sleep 10; done
tag=q12-e4b$T; out=runs/student/$tag; J="--judge-url http://127.0.0.1:8700/v1"
python3 eval/section_precision.py --candidate $out --split data/split_rt_quick12.json --transcripts data/v2/transcripts $J --out reports/section_precision_$tag.json 2>&1 | tail -2
python3 eval/judge_prose_tx.py --candidate $out $J --judge-model judge --split data/split_rt_quick12.json --transcripts data/v2/transcripts --out reports/judge_prose_tx_$tag.json 2>&1 | tail -1
python3 eval/judge_prose.py --candidate $out $J --judge-model judge --gold runs/v2/w4000 --out reports/judge_prose_$tag.json 2>&1 | tail -1
python3 eval/minutes_report.py --run $tag --gold runs/v2/w4000 2>&1 | tail -4
echo "$T DONE"
rm -rf /dev/shm/mobile4-gptq-$T /dev/shm/e4b_${T}_fused.tflite /dev/shm/mfa/e4b_$T.wcache
done
echo "NIGHT SOUP DONE $(date)"
