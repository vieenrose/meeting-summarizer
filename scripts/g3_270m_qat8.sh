#!/usr/bin/env bash
# Gemma-3-270M deliverable: int8 QAT by self-distillation (LiteRT q8 grid) from arm a, export to LiteRT q8, q12 eval at 4k.
set -uo pipefail
cd /home/luigi/meeting-summarizer
R=reports/g3_270m.txt; PY=~/.venvs/vllm/bin/python; out=runs/sft/g3-270m-a8q; mkdir -p $out
S=/home/luigi/.claude/jobs/6312b033/tmp/tfshim
while pgrep -f "scripts/g3_270m_q8lt.sh" >/dev/null; do sleep 30; done
for p in $(pgrep -f '^/home/luigi/.venvs/cu13/bin/python -m vllm'); do kill $p; done; sleep 30
echo "== a8q: int8 QAT (self-KD) from a/epoch1 $(date)" | tee -a $R
[ -d $out/lora/epoch1 ] || PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -m torch.distributed.run --nproc_per_node 2 \
  --master_port 29572 distill/sft_agent.py --base runs/sft/g3-270m-a/lora/epoch1 --full --qat8 --self-kd --kd-weight 0.8 --lr 1e-5 --epochs 2 --accum 8 \
  --rows data/train/agent_sft_rows_v8strict.jsonl --out $out/lora \
  > logs/sft_g3-270m-a8q.log 2>&1 || { echo "a8q qat failed" | tee -a $R; exit 1; }
grep -E "val loss" logs/sft_g3-270m-a8q.log | tee -a $R
best=$(grep -E "^epoch . val loss" logs/sft_g3-270m-a8q.log | sort -k5 -n | head -1 | cut -d' ' -f2)
echo "best epoch $best" | tee -a $R
ck=$out/lora/epoch$best; lt=runs/lt/g3-270m-a8q; mkdir -p $lt
PYTHONPATH=$S /dev/shm/ltvenv/bin/python distill/export_g3_litert.py --checkpoint_path $ck --output_path $lt \
  --output_name_prefix g3-270m-a8q --quantize dynamic_int8 --kv_cache_max_len 4096 \
  --prefill_seq_lens 128 --prefill_seq_lens 1024 > logs/export_g3-270m-a8q.log 2>&1 || { echo "a8q export failed" | tee -a $R; exit 1; }
tfl=$(ls -S $lt/*q8*.tflite | head -1); ls -la $tfl | tee -a $R
bash /home/luigi/.claude/jobs/6312b033/tmp/pack.sh g3a8q $tfl $ck || { echo "a8q pack failed" | tee -a $R; exit 1; }
ls -la /dev/shm/g3pack-g3a8q/m.litertlm | tee -a $R
nohup ~/.venvs/litertlm/bin/litert-lm serve --port 9379 > logs/lt_serve_g3a8q.log 2>&1 & SP=$!
until curl -sf localhost:9379/v1/models >/dev/null; do sleep 5; kill -0 $SP || { echo "serve died" | tee -a $R; exit 1; }; done
curl -s localhost:9379/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"g3a8q,cpu,4096","max_tokens":80,"messages":[{"role":"user","content":"用一句話說明會議紀錄的用途。"}]}' \
  | python3 -c 'import json,sys; print("smoke:", json.load(sys.stdin)["choices"][0]["message"]["content"][:200])' | tee -a $R
sed -e 's#^SPLIT=.*#SPLIT=data/split_rt_quick12.json; TRANSCRIPTS=data/v2/transcripts; GOLD=runs/v2/w4000; PREFIX=q12#' \
  scripts/lt_eval_ctx.sh > logs/lt_eval_q12.sh
DEPLOY="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096" \
  PARALLEL=4 bash logs/lt_eval_q12.sh g3-270m-a8q-lt "g3a8q,cpu,4096" 2>&1 | tee -a $R
kill $SP
echo "G3 QAT DONE $(date)" | tee -a $R
