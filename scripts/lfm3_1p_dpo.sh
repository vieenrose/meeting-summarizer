#!/usr/bin/env bash
# 2026-11-02 LFM3 one-pass DPO round 1: 4 samples (T 0.8) from 1p500 SFT on 212 train sessions (GPU1),
# Gemma-4-31B local sentence judge (GPU0), pairs, DPO LoRA on merged-1p500, Q4_0, eval 3 domains, Haiku judge.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
D=runs/dpo1p; BIN=$HOME/llama.cpp-lfm3/build-cuda/bin; LC=$HOME/llama.cpp-lfm3; PY=~/.venvs/lfm3/bin/python; W=/media/big-disk-2/lfm3
CUDA_VISIBLE_DEVICES=1 $BIN/llama-server -m runs/lfm3/1p500-Q4_0.gguf --jinja -ngl 99 -c 131072 -np 2 -fa on -ctk q4_0 -ctv q4_0 --port 8638 > logs/dpo1p_student.log 2>&1 & S1=$!
CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m /media/big-disk-2/lfm3_screen_judge/gemma-4-31B_q4_0-it.gguf --jinja -ngl 99 -c 65536 -np 8 -fa on -ctk q8_0 -ctv q8_0 --port 8635 > logs/dpo1p_judge.log 2>&1 & S0=$!
until curl -sf localhost:8638/v1/models >/dev/null && curl -sf localhost:8635/v1/models >/dev/null; do sleep 5; done
gen() { python3 eval/onepass_summary.py --url http://127.0.0.1:8638/v1 --model lfm3 --len500 --max-tokens 1000 --temperature 0.8 --seed $((100+$1)) \
  --split data/split_1pdpo.json --transcripts $D/tx --out $D/s$1 > $D/gen_s$1.log 2>&1; }
gen 0 & G0=$!; gen 1 & G1=$!; wait $G0 $G1
for k in 0 1; do [ $(ls $D/s$k | wc -l) -gt 150 ] || { echo "gen s$k short"; }; done
gen 2 & G2=$!; gen 3 & G3=$!
for k in 0 1; do python3 eval/judge_prose_tx.py --candidate $D/s$k --split data/split_1pdpo.json --transcripts $D/tx --judge-url http://127.0.0.1:8635/v1 --judge-model g31 --parallel 8 --out $D/judge_s$k.json; done
wait $G2 $G3; kill $S1
for k in 2 3; do python3 eval/judge_prose_tx.py --candidate $D/s$k --split data/split_1pdpo.json --transcripts $D/tx --judge-url http://127.0.0.1:8635/v1 --judge-model g31 --parallel 8 --out $D/judge_s$k.json; done
kill $S0; sleep 10
python3 distill/onepass_dpo_pairs.py $D 4 $D/pairs.jsonl || exit 1
CUDA_VISIBLE_DEVICES=0 PYTORCH_ALLOC_CONF=expandable_segments:True $PY distill/dpo_hf.py --lfm3 --base $W/merged-1p500 --rows $D/pairs.jsonl --out $W/lora-1pdpo1 \
  --targets all-linear --rank 16 --lr 5e-6 --epochs 2 --accum 8 --max-mem0 30000MiB || { echo "DPO failed"; exit 1; }
CUDA_VISIBLE_DEVICES=0 $PY distill/lfm3_merge.py $W/merged-1p500 $W/lora-1pdpo1 $W/merged-1pdpo1 || exit 1
$PY $LC/convert_hf_to_gguf.py $W/merged-1pdpo1 --outtype bf16 --outfile $W/1pdpo1-bf16.gguf && $BIN/llama-quantize $W/1pdpo1-bf16.gguf runs/lfm3/1pdpo1-Q4_0.gguf Q4_0 || exit 1
CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m runs/lfm3/1pdpo1-Q4_0.gguf --jinja -ngl 99 -c 98304 -fa on -ctk q4_0 -ctv q4_0 --port 8633 > logs/lfm3_1pdpo1_server.log 2>&1 & SV=$!
until curl -sf localhost:8633/v1/models >/dev/null; do sleep 3; done
for S in "msdev data/split_msdev.json data/moneyshow/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts"; do read P SP TR <<< "$S"
  python3 eval/onepass_summary.py --url http://127.0.0.1:8633/v1 --model lfm3 --len500 --max-tokens 1000 --split $SP --transcripts $TR --out runs/student/s5-$P-lfm3dpo500
done; kill $SV
sed 's/haiku1p g12q4 g31q4 q38/lfm3dpo500/; s#reports/onepass_teachers.txt#reports/lfm3_1p500.txt#g' scripts/onepass_teacher_judge.sh > scripts/lfm3_1pdpo_judge.sh
bash scripts/lfm3_1pdpo_judge.sh; echo "LFM3 1PDPO1 DONE"
