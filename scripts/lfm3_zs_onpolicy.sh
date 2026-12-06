#!/usr/bin/env bash
# 2026-11-04 on-policy samples for DPO (plan §6): zero-shot QAD Q4_0 (best on selection), k=4 (T0.7 seeds 1-4) on all train splits. Local only.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
BIN=$HOME/llama.cpp-lfm3/build-cuda/bin; M=runs/lfm3_screen/models/LFM3-1.7B-QAD-Q4_0.gguf; R=reports/lfm3_zs_onpolicy.txt
srv() { CUDA_VISIBLE_DEVICES=$1 $BIN/llama-server -m $M --jinja -ngl 99 -c 196608 -fa on -ctk q4_0 -ctv q4_0 --parallel 2 --port $2 > logs/lfm3_onpolzs_$1.log 2>&1 & echo $!; }
S0=$(srv 0 8661); S1=$(srv 1 8662)
until curl -sf localhost:8661/v1/models >/dev/null && curl -sf localhost:8662/v1/models >/dev/null; do sleep 3; done
G() { python3 eval/onepass_summary.py --url http://127.0.0.1:$1/v1 --model lfm3 --prose500 --max-tokens 1000 --parallel 2 --temperature 0.7 --seed $5 --split $2 --transcripts $3 --out runs/student/onpol-zs-$4-s$5 >> logs/lfm3_onpolzs_gen.log 2>&1; }
( for s in 1 2 3 4; do G 8661 data/split_1ptrain_ms.json data/moneyshow/transcripts ms $s; G 8661 data/split_1ptrain_ali.json data/alimeeting/transcripts ali $s; G 8661 data/split_a4train_a.json data/aishell4/transcripts a4a $s; done ) & P0=$!
( for s in 1 2 3 4; do G 8662 data/split_1ptrain_ivod.json data/v2/transcripts ivod $s; G 8662 data/split_a4train_b.json data/aishell4/transcripts a4b $s; done ) & P1=$!
wait $P0 $P1; kill $S0 $S1
echo "$(date +%m-%d\ %H:%M) ONPOLICY GEN DONE" | tee -a $R
