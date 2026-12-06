#!/usr/bin/env bash
# 2026-11-03 does teacher thinking help? Gemma-4-31B --len500 --think on 3 dev domains, Haiku judge vs g31len500. After DPO chain.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
until grep -q "LFM3 1PDPO1 DONE\|DPO failed" logs/lfm3_1p_dpo.log; do sleep 120; done
CUDA_VISIBLE_DEVICES=0,1 ~/llama.cpp-lfm3/build-cuda/bin/llama-server -m /media/big-disk-2/lfm3_screen_judge/gemma-4-31B_q4_0-it.gguf --jinja -ngl 99 -c 131072 -np 1 -fa on -ctk q8_0 -ctv q8_0 --port 8635 > logs/g31_think_server.log 2>&1 & SV=$!
until curl -sf localhost:8635/v1/models >/dev/null; do sleep 5; done
for S in "msdev data/split_msdev.json data/moneyshow/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts"; do read P SP TR <<< "$S"
  python3 eval/onepass_summary.py --url http://127.0.0.1:8635/v1 --model g31 --len500 --think --max-tokens 8000 --split $SP --transcripts $TR --out runs/student/s5-$P-g31think500
done; kill $SV
sed 's/haiku1p g12q4 g31q4 q38/g31think500/; s#reports/onepass_teachers.txt#reports/onepass_g31len500.txt#g' scripts/onepass_teacher_judge.sh > scripts/g31_think_judge.sh
bash scripts/g31_think_judge.sh; echo "G31 THINK DONE"
