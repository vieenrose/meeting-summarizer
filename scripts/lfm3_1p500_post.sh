#!/usr/bin/env bash
# 2026-11-02 after lfm3_1p500_sft2: merge epoch1, GGUF Q4_0, one-pass --len500 on 3 dev domains for FT and zero-shot (QAD Q4_0), Haiku judge.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
PY=~/.venvs/lfm3/bin/python; B=/media/big-disk-2/lfm3/LFM3-1.7B; W=/media/big-disk-2/lfm3; LC=$HOME/llama.cpp-lfm3; BIN=$LC/build-cuda/bin
until grep -q "SFT2 DONE" logs/lfm3_1p500_sft2.log; do sleep 60; done
grep -q "SFT OK" logs/lfm3_1p500_sft2.log || { echo "SFT failed"; exit 1; }
CUDA_VISIBLE_DEVICES=0 $PY distill/lfm3_merge.py $B $W/lora-1p500/epoch1 $W/merged-1p500 || exit 1
$PY $LC/convert_hf_to_gguf.py $W/merged-1p500 --outtype bf16 --outfile $W/1p500-bf16.gguf || exit 1
$BIN/llama-quantize $W/1p500-bf16.gguf runs/lfm3/1p500-Q4_0.gguf Q4_0 || exit 1
gen() {  # tag gguf
  CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m $2 --jinja -ngl 99 -c 65536 -fa on -ctk q4_0 -ctv q4_0 --port 8633 > logs/lfm3_1p500_server.log 2>&1 & SV=$!
  until curl -sf localhost:8633/v1/models >/dev/null; do sleep 3; done
  for S in "msdev data/split_msdev.json data/moneyshow/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts"; do read P SP TR <<< "$S"
    python3 eval/onepass_summary.py --url http://127.0.0.1:8633/v1 --model lfm3 --len500 --max-tokens 1000 --split $SP --transcripts $TR --out runs/student/s5-$P-$1
  done; kill $SV; sleep 5
}
gen lfm3ft500 runs/lfm3/1p500-Q4_0.gguf
gen lfm3zs500 runs/lfm3_screen/models/LFM3-1.7B-QAD-Q4_0.gguf
sed 's/haiku1p g12q4 g31q4 q38/lfm3zs500 lfm3ft500/; s#reports/onepass_teachers.txt#reports/lfm3_1p500.txt#g' scripts/onepass_teacher_judge.sh > scripts/lfm3_1p500_judge.sh
bash scripts/lfm3_1p500_judge.sh; echo "LFM3 1P500 POST DONE"
