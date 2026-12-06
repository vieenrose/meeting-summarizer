#!/usr/bin/env bash
# 2026-11-14 inference-only gate on GPU0 while idle: psent2 (best contr., failed G2 on msdev d3 + ~10 % longer) at 0.8x length budget.
# Question: does a shorter budget remove psent2's length drift / d3 drop while keeping its contradiction gain? Contradiction via q38 when it is back on GPU1.
cd ~/meeting-summarizer
M=/media/big-disk-2/bolt4gb/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf
RD_LEN_A=640 RD_LEN_B=400 LORA=/home/luigi/models/v5-dpo-sent2/step722/lora.gguf scripts/v5_lora_eval.sh psent2L08 $M 32 "1 2 3 4" 8798 0
until curl -sf localhost:8791/v1/models >/dev/null; do sleep 120; done
scripts/v5_contr_watch2.sh psent2L08
