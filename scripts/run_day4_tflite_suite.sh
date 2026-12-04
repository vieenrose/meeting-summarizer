#!/usr/bin/env bash
set -euo pipefail

LTLIB=/home/luigi/.venvs/litertlm/lib/python3.12/site-packages/litert_lm
MFA_LIB=/home/luigi/.claude/jobs/c489e4e2/tmp/mfa5/build/libmfa.so
LT_WORK=/media/big-disk-2/bolt/tmp/ltwork_sft5cC1
TOK_DIR=/dev/shm/g0m_rco
VLLM_PY=~/.venvs/vllm/bin/python
REPO_MS=/home/luigi/meeting-summarizer
WORKTREE=/home/luigi/orca/workspaces/meeting-summarizer/v8-day1-eval-scrubber

TF_PATH=$HOME/.cache/v8_day4/model_split_lm_v8.tflite
WC_PATH=$HOME/.cache/v8_day4/split8lm_v8.wcache
PORT=8842
SRV_PID=""

cleanup() {
  if [ -n "$SRV_PID" ]; then
    kill "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
    SRV_PID=""
  fi
}
trap cleanup EXIT

export LD_LIBRARY_PATH="$LTLIB"
export MFA_PREFILL=512
export MFA_NO_REUSE=1
export MFA_NO_PIN=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

echo "=== Starting lt_server.py on :$PORT (--threads 4) ==="
"$VLLM_PY" "$REPO_MS/eval/lt_server.py" \
  --work "$LT_WORK" \
  --graph "$TF_PATH" \
  --cache "$WC_PATH" \
  --lib "$MFA_LIB" \
  --tok "$TOK_DIR" \
  --port "$PORT" \
  --threads 4 > "$HOME/.cache/v8_day4/lt_srv_8842.log" 2>&1 &
SRV_PID=$!

t0=$(date +%s)
until curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null; do
  sleep 2
  kill -0 "$SRV_PID" 2>/dev/null || { echo "lt_server.py died"; cat "$HOME/.cache/v8_day4/lt_srv_8842.log"; exit 1; }
  [ $(( $(date +%s) - t0 )) -lt 120 ] || { echo "lt_server.py timeout"; exit 1; }
done
echo "=== lt_server.py ready on :$PORT ==="

echo "=== Running v8 N=16 3-mode real .tflite exit gate ==="
python3 "$WORKTREE/scripts/eval_v8_tflite.py" \
  --url "http://127.0.0.1:$PORT" \
  --out "$HOME/.cache/v8_day4/day4_tflite_exit_eval.json"

echo "=== Stopping first lt_server.py on :$PORT ==="
cleanup

echo "=== Running Prime Minutes Check A / B-11 / B-20 on :$PORT ==="
PYTHONPATH=/media/big-disk-2/bolt/tmp/s12_rag_rl python3 /media/big-disk-2/bolt/tmp/s12_rag_rl/eval_askengine_tflite.py \
  --tflite "$TF_PATH" \
  --wcache "$WC_PATH" \
  --port "$PORT" \
  --threads 4 \
  --out-dir "$HOME/.cache/v8_day4" \
  --out-json day4_check_ab.json

echo "=== ALL REAL .TFLITE CHECKS COMPLETE ==="
