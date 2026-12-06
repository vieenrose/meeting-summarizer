#!/usr/bin/env bash
# DPO2: fix-only pairs (no deleted notes), 1 epoch, NLL 0.5, to keep coverage. DPO on judged on-policy pairs (distill/build_dpo_pairs.py) from the v8s LoRA; then GPTQ, the margin gate
# (eval/dpo_margin.py vs v8s-GPTQ), injection, fused attention, quick eval (13 sessions, 4k), same as e4b_v9.sh.
set -uo pipefail
cd /home/luigi/meeting-summarizer
PY=~/.venvs/vllm/bin/python
T=dpo2
pkill -f "[s]erved-model-name judge"; sleep 40
CUDA_VISIBLE_DEVICES=0,1 $PY -m torch.distributed.run --nproc_per_node 2 --master_port 29551 distill/sft_mobile_qat.py --base /dev/shm/mobile4-tf \
  --dpo --beta 0.1 --nll 0.5 --rows data/train/agent_dpo_pairs_onp_fixonly.jsonl --lr 2e-5 --epochs 1 --accum 8 --val-sessions 4 --weight-fq off \
  --init-lora runs/sft/mobile4/lora-v8s/epoch0/qat_lora.safetensors --out runs/sft/mobile4/lora-$T > logs/$T.log 2>&1 || { echo "FAILED dpo train"; exit 1; }
grep -E "dpo val|val loss" logs/$T.log
CUDA_VISIBLE_DEVICES=0 $PY distill/gptq_mobile.py --base /dev/shm/mobile4-tf --lora runs/sft/mobile4/lora-$T/epoch0/qat_lora.safetensors --damp 0.001 \
  --group 6 --out /dev/shm/mobile4-gptq-$T > logs/gptq_mobile4_$T.log 2>&1 || { echo "GPTQ FAILED"; exit 1; }
grep "val loss" logs/gptq_mobile4_$T.log
$PY eval/dpo_margin.py --pairs data/train/agent_dpo_pairs_onp_fixonly.jsonl --model /dev/shm/mobile4-gptq-$T --ref /dev/shm/mobile4-gptq-v8s 2>&1 | tail -1 | tee logs/dpo_gate_$T.log
awk '{exit !($4 > 0 && $6 > 0.5)}' logs/dpo_gate_$T.log || { echo "GATE FAILED: margin lost after GPTQ"; exit 1; }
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
echo "E4B DPO2 DONE"
