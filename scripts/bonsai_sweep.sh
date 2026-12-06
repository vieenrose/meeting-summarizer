#!/usr/bin/env bash
# 2026-10-25: after the 2B one-pass chain, same eval for Ternary-Bonsai-2 4B and 9B (CPU only, 256k, KV q4_0);
# peak RSS = server VmHWM at end of each model; prefill/decode tok/s from llama-server timings per session.
cd /home/luigi/meeting-summarizer; R=reports/bonsai2b_onepass.txt
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
for M in 2b 4b 9b; do
  ss -ltn | grep -q ":8160 " && { log "port 8160 busy, abort"; exit 1; }
  cd ~/prism-llama; CUDA_VISIBLE_DEVICES= LD_LIBRARY_PATH=. ./llama-server -m ~/models/bonsai2-$M/Ternary-Bonsai-2-${M^^}-PQ2_0.gguf \
    -c 262144 -np 1 -ngl 0 -t 32 -fa on -ctk q4_0 -ctv q4_0 --port 8160 --alias bonsai2b --jinja \
    > /home/luigi/.claude/jobs/562fe6e9/tmp/b$M.log 2>&1 < /dev/null & SP=$!; cd - >/dev/null
  until curl -sf localhost:8160/health >/dev/null; do sleep 5; done
  bash scripts/bonsai_onepass_arm.sh bonsai$M\1p http://127.0.0.1:8160/v1
  log "$M peak RSS $(grep VmHWM /proc/$SP/status)"; kill $SP; sleep 10; kill -9 $SP 2>/dev/null; wait $SP
done
log "SWEEP DONE"
