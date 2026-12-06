#!/usr/bin/env bash
# K2 r16n (best K2) -> int4 block-32 QAT (self-KD from the float copy), then Q4_0 GGUF and LiteRT q4 export.
set -uo pipefail
cd /home/luigi/meeting-summarizer
R=reports/k2_r16n_qat.txt; PY=~/.venvs/vllm/bin/python; out=runs/sft/k2-r16n-qat4
S=/home/luigi/.claude/jobs/6312b033/tmp/tfshim
echo "== k2 r16n qat4 $(date)" | tee -a $R
[ -d $out/lora/epoch0 ] || PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -m torch.distributed.run --nproc_per_node 2 \
  --master_port 29574 distill/sft_agent.py --base runs/sft/k2-r16n/lora/epoch0 --template k2-nothink --full --qat4 --self-kd \
  --lr 5e-6 --epochs 1 --accum 8 --rows data/train/agent_sft_rows_v8strict.jsonl --out $out/lora \
  > logs/sft_k2-r16n-qat4.log 2>&1 || { echo "qat failed" | tee -a $R; exit 1; }
grep -E "val loss" logs/sft_k2-r16n-qat4.log | tee -a $R
$PY distill/merge_agent_lora.py --base runs/sft/k2-r16n/lora/epoch0 --adapter $out/lora/epoch0 --quant Q4_0 \
  --converter scripts/convert_k2_gguf.py --out $out/ft-q4_0.gguf --tmp $out/tmp > logs/gguf_k2-r16n-qat4.log 2>&1 || { echo "gguf failed" | tee -a $R; exit 1; }
ls -la $out/ft-q4_0.gguf | tee -a $R
PYTHONPATH=$S /dev/shm/ltvenv/bin/python distill/export_k2_litert.py --checkpoint_path $out/lora/epoch0 --output_path runs/lt/k2r16n \
  --output_name_prefix k2-r16n-qat --quantize dynamic_int4_block32 --kv_cache_max_len 4096 --prefill_seq_lens 128 \
  > logs/k2_lt_r16n_qat.log 2>&1 || { echo "export failed" | tee -a $R; exit 1; }
ls -la runs/lt/k2r16n | tee -a $R; echo "K2 R16N QAT DONE $(date)" | tee -a $R
