#!/usr/bin/env bash
# start the 2nd q38 on GPU0 once the rdsft4g chain (PID 3788396) frees GPU0
while kill -0 3788396 2>/dev/null; do sleep 30; done
CUDA_VISIBLE_DEVICES=0 exec /home/luigi/ninfer/build/apps/ninfer-serve /home/luigi/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8792 --max-context 98304 --kv-capacity auto --max-concurrency 8 --max-pending-requests 64 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38
