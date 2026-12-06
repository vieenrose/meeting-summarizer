#!/usr/bin/env bash
# 2026-11-01 2026-11-02 Gemma-4-26B-A4B zero-shot (copied from bolt_compress.sh) on the compression phase: same input lists (s5-*-e4bOPD), same c1 pass (grouped, ratio 0.75),
# Haiku retention judge -> compare with retention_haiku_c1-*-e4bOPD. Bolt served as Q4_0 GGUF by llama-server on GPU0.
set -uo pipefail
cd /home/luigi/meeting-summarizer; R=reports/g26.txt
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub COMPRESS_STYLE=grouped
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
CUDA_VISIBLE_DEVICES=0,1 /home/luigi/llama.cpp-lfm3/build-cuda/bin/llama-server -m /media/big-disk-2/g12/gemma-4-12b-it-qat-q4_0.gguf --jinja -ngl 99 \
  -c 32768 -np 4 --port 8631 > logs/g26_compress_server.log 2>&1 & SV=$!
until curl -sf localhost:8631/v1/models >/dev/null; do sleep 5; kill -0 $SV 2>/dev/null || { log "g26 compress server died"; exit 1; }; done
for D in msdev q12 ali20; do
  python3 eval/compress_pass.py --src runs/student/s5-$D-e4bOPD --out runs/student/c1-$D-g12q4 --url http://127.0.0.1:8631/v1 --ratio 0.75 \
    --chunk-chars 1600 --max-tokens 2200 --parallel 4 >> logs/compress_c1-$D-g12q4.log 2>&1
  tail -1 logs/compress_c1-$D-g12q4.log | tee -a $R
  python3 eval/judge_retention.py --orig runs/student/s5-$D-e4bOPD --short runs/student/c1-$D-g12q4 --judge-url haiku --judge-model haiku --parallel 8 \
    --out reports/retention_haiku_c1-$D-g12q4.json 2>&1 | tail -1 | tee -a $R
done
kill $SV; log "G12 COMPRESS DONE"
