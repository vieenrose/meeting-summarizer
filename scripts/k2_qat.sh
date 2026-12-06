#!/usr/bin/env bash
# K2 dpo-big -> int4 QAT (LiteRT block-32 grid, self-KD from the float copy), then LiteRT q4 export.
set -uo pipefail
cd /home/luigi/meeting-summarizer
R=reports/k2_export.txt; PY=~/.venvs/vllm/bin/python; out=runs/sft/k2-qat4
S=/home/luigi/.claude/jobs/6312b033/tmp/tfshim
echo "== k2 qat4 $(date)" | tee -a $R
[ -d $out/lora/epoch0 ] || PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -m torch.distributed.run --nproc_per_node 2 \
  --master_port 29573 distill/sft_agent.py --base runs/sft/k2-dpo-big/lora/epoch0 --template k2-nothink --full --qat4 --self-kd \
  --lr 5e-6 --epochs 1 --accum 8 --rows data/train/agent_sft_rows_v8strict.jsonl --out $out/lora \
  > logs/sft_k2-qat4.log 2>&1 || { echo "qat failed" | tee -a $R; exit 1; }
grep -E "val loss" logs/sft_k2-qat4.log | tee -a $R
PYTHONPATH=$S /dev/shm/ltvenv/bin/python distill/export_k2_litert.py --checkpoint_path $out/lora/epoch0 --output_path runs/lt/k2 \
  --output_name_prefix k2-qat --quantize dynamic_int4_block32 --kv_cache_max_len 4096 --prefill_seq_lens 128 \
  > logs/k2_lt_qat.log 2>&1 || { echo "export failed" | tee -a $R; exit 1; }
ls -la runs/lt/k2 | tee -a $R; echo "K2 QAT DONE $(date)" | tee -a $R
