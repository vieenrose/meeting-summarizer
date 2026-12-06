#!/usr/bin/env bash
# 2026-11-14: q38 idle while psent2L trains -> Bolt self-check AUC on GPU1, then restart q38 (needed by the psent2L contr watch).
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
M=/media/big-disk-2/bolt4gb/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf; LL=$HOME/llama.cpp-lfm3
Q=$(pgrep -f "^/home/luigi/ninfer.*--port 8791"); kill $Q; while kill -0 $Q 2>/dev/null; do sleep 5; done
CUDA_VISIBLE_DEVICES=1 $LL/build-cuda/bin/llama-server -m $M --jinja -ngl 999 -c 32768 --parallel 4 --reasoning off --port 8799 > logs/v5dpo/srv_selfshort.log 2>&1 & S=$!
until curl -sf localhost:8799/health >/dev/null; do sleep 5; done
python3 distill/v5_selfcheck_auc.py --seeds 1 --span 10,45 --out reports/v5_selfcheck_auc_short.json > logs/v5dpo/selfcheck_short.log 2>&1
kill $S; wait $S
CUDA_VISIBLE_DEVICES=1 nohup /home/luigi/ninfer/build/apps/ninfer-serve /home/luigi/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8791 --max-context 98304 --kv-capacity auto --max-concurrency 8 --max-pending-requests 64 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 >> logs/q38_98k.log 2>&1 &
until curl -sf localhost:8791/v1/models >/dev/null; do sleep 10; done
echo "$(date +%H:%M) selfcheck SHORT 10,45 done, q38 back: $(grep -E '^(all|GATE)' logs/v5dpo/selfcheck_short.log | tr '\n' ' ')" >> reports/v5_nsweep.txt
