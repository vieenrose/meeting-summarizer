#!/usr/bin/env bash
# 2026-11-02 one-pass teacher screen (after g12q4): Gemma-4-31B Q4_0 GGUF (llama.cpp) and Qwen3.8-27B NVFP4 (ninfer), 3 dev domains.
cd /home/luigi/meeting-summarizer
until grep -q "s5-ali20-g12q4" reports/bonsai2b_onepass.txt && ! kill -0 $(pgrep -f g12_onepass_teacher.sh | head -1) 2>/dev/null; do sleep 60; done
CUDA_VISIBLE_DEVICES=0,1 ~/llama.cpp-lfm3/build-cuda/bin/llama-server -m /media/big-disk-2/lfm3_screen_judge/gemma-4-31B_q4_0-it.gguf --jinja -ngl 99 -c 131072 -np 1 -fa on -ctk q8_0 -ctv q8_0 --port 8635 > logs/g31_onepass_server.log 2>&1 & SV=$!
until curl -sf localhost:8635/v1/models >/dev/null; do sleep 5; kill -0 $SV || break; done
bash scripts/bonsai_onepass_arm.sh g31q4 http://127.0.0.1:8635/v1; kill $SV; wait $SV
CUDA_VISIBLE_DEVICES=0,1 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8636 \
  --max-context 98304 --kv-capacity auto --max-concurrency 2 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/q38_onepass_server.log 2>&1 & SV=$!
until curl -sf localhost:8636/v1/models >/dev/null; do sleep 5; kill -0 $SV || break; done
sed 's/"model": a.model/"model": "q38"/' eval/onepass_summary.py > /dev/null
bash scripts/bonsai_onepass_arm.sh q38 http://127.0.0.1:8636/v1; kill $SV
echo "TEACHER SCREEN GEN DONE" >> reports/bonsai2b_onepass.txt
