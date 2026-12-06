#!/usr/bin/env bash
# Gemma-4-E2B mobile (Google's QAT mobile weights): QAT LoRA SFT on the v6 data (reading + prose +
# titles), exported on Google's own grids (exact GGUF for llama.cpp; packed mobile checkpoint for
# LiteRT-LM), evaluated on IVOD 38 against the Q4_0 line (v6 = the same data, SFT only).
set -uo pipefail
cd /home/luigi/meeting-summarizer
R=reports/mobile_v1.txt
PY=~/.venvs/vllm/bin/python
gpu_free() { kill $(cat logs/judge_dev.pid) 2>/dev/null; kill $(cat logs/dev_student.pid) 2>/dev/null
  until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)" -lt 2000 ]; do sleep 5; done; }
echo "start $(date)" | tee -a $R
gpu_free
# stage 1: LoRA in float on the mobile weights (activations keep their int8 ranges)
CUDA_VISIBLE_DEVICES=0,1 $PY -m torch.distributed.run --nproc_per_node 2 distill/sft_mobile_qat.py --base /dev/shm/mobile-tf \
  --rows data/train/agent_sft_rows_v6.jsonl --epochs 1 --weight-fq off --out runs/sft/mobile/lora-v1s1 > logs/sft_mobile_v1s1.log 2>&1 \
  || { echo "stage 1 failed" | tee -a $R; exit 1; }
grep -E "val loss|trainable" logs/sft_mobile_v1s1.log | tee -a $R
# stage 2: the same LoRA fake-quantized on Google's grids, short and at a low rate
CUDA_VISIBLE_DEVICES=0,1 $PY -m torch.distributed.run --nproc_per_node 2 distill/sft_mobile_qat.py --base /dev/shm/mobile-tf \
  --rows data/train/agent_sft_rows_v6.jsonl --epochs 1 --max-steps 60 --lr 2e-5 --weight-fq on \
  --init-lora runs/sft/mobile/lora-v1s1/epoch0/qat_lora.safetensors --out runs/sft/mobile/lora-v1 > logs/sft_mobile_v1.log 2>&1 \
  || { echo "stage 2 failed" | tee -a $R; exit 1; }
grep -E "val loss|ints changed" logs/sft_mobile_v1.log | tail -3 | tee -a $R
CUDA_VISIBLE_DEVICES= $PY distill/export_mobile.py --base /dev/shm/mobile-tf --lora runs/sft/mobile/lora-v1/epoch0/qat_lora.safetensors \
  --mobile-out runs/sft/mobile/mobile-v1 --gguf-out runs/sft/mobile/mobile-v1-exact.gguf > logs/export_mobile_v1.log 2>&1 \
  || { echo "export failed" | tee -a $R; exit 1; }
grep -E "merged LoRA|wrote" logs/export_mobile_v1.log | tee -a $R
DEPLOY="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --restart-journal-tokens 2500 --ctx 8192"
for spec in "mobile-v1|$PWD/runs/sft/mobile/mobile-v1-exact.gguf" "mobile-base|/dev/shm/mobile-exact.gguf"; do
  IFS='|' read -r tag M <<< "$spec"
  env MODEL=$M PREFIX=h38 SPLIT=data/split_rt_heldout38.json bash scripts/rt_dev.sh $tag $DEPLOY > logs/eval_h38_$tag.log 2>&1
  kill $(cat logs/dev_student.pid) 2>/dev/null; sleep 10
  [ "$tag" = mobile-base ] && continue
  CUDA_VISIBLE_DEVICES=1 ~/llama.cpp/build-cuda/bin/llama-server -m $M -ngl 99 -c 65536 -np 4 --jinja --port 8140 --alias rt > logs/${tag}_conv.srv.log 2>&1 &
  ST=$!
  until curl -sf localhost:8140/health >/dev/null; do sleep 3; done
  python3 distill/convert_targets.py --journals runs/student/h38-ft-v5 --urls http://127.0.0.1:8140/v1 --model rt --out runs/convert/h38-$tag > /dev/null 2>&1
  python3 eval/judge_prose_notes.py --dir runs/convert/h38-$tag --judge-url http://127.0.0.1:8700/v1 --out reports/judge_prose_notes_h38-$tag.json 2>&1 | tail -1 | tee -a $R
  python3 eval/title_eval.py --run runs/student/h38-ft-v5 --split data/split_rt_heldout38.json --gold runs/v2/w4000 \
    --titler http://127.0.0.1:8140/v1:rt --judge http://127.0.0.1:8700/v1:judge --tag h38/$tag --out reports/titles_h38_$tag.json 2>&1 | tail -1 | tee -a $R
  kill $ST; sleep 5
done
kill $(cat logs/judge_dev.pid) 2>/dev/null
for tag in mobile-v1 mobile-base; do echo "== $tag"; grep -E "^runs/student|^decision|precision" logs/eval_h38_$tag.log; done | tee -a $R
python3 eval/rt_report.py "h38-*" | grep -E "^run|mobile|ft-v6 |ft-v8 |ft-v11 " | tee -a $R
echo "MOBILE V1 DONE $(date)" | tee -a $R
