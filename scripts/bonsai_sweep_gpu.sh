#!/usr/bin/env bash
# 2026-10-25: Bonsai-2 2B/4B/9B one-pass sweep on user@training-machine (RTX 3060 12 GB, PrismML fork ~/llama-fork,
# CUDA (latest prism build ~/llama-fork-new, FA_ALL_QUANTS: the 10-08 build gives garbage with q4_0 KV on long prompts), -c 262144, KV q4_0, FA); server reached through an ssh tunnel on local 8160. Host CPU was ~0.3 tok/s decode.
# Peak host RSS = VmHWM of the remote server; peak VRAM = max nvidia-smi sample during the arm.
cd /home/luigi/meeting-summarizer; R=reports/bonsai2b_onepass.txt; RM=user@training-machine
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
for M in 2B 4B 9B; do m=${M,,}
  ss -ltn | grep -q ":8160 " && { log "port 8160 busy, abort"; exit 1; }
  ssh -n -f $RM "cd ~/llama-fork-new/build/bin && nohup ./llama-server -m ~/models/bonsai2/Ternary-Bonsai-2-$M-PQ2_0.gguf -c 262144 -np 1 -ngl 99 \
    -fa on -ctk q4_0 -ctv q4_0 --port 8160 --alias bonsai2b --jinja > /tmp/bonsai$m.log 2>&1 < /dev/null & echo \$! > /tmp/bonsai.pid
    nohup sh -c 'while kill -0 \$(cat /tmp/bonsai.pid) 2>/dev/null; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 2; done' > /tmp/bonsai$m.vram 2>&1 < /dev/null &"
  ssh -N -L 8160:127.0.0.1:8160 $RM & TP=$!
  until curl -sf localhost:8160/health >/dev/null; do sleep 5; done
  log "== $M on RTX 3060"
  bash scripts/bonsai_onepass_arm.sh bonsai$m\1p http://127.0.0.1:8160/v1
  log "$m peak RSS $(ssh $RM 'grep VmHWM /proc/$(cat /tmp/bonsai.pid)/status') peak VRAM MiB $(ssh $RM "sort -n /tmp/bonsai$m.vram | tail -1")"
  ssh $RM 'kill $(cat /tmp/bonsai.pid); sleep 5; kill -9 $(cat /tmp/bonsai.pid) 2>/dev/null'; kill $TP; wait $TP; sleep 3
done
log "SWEEP DONE"
