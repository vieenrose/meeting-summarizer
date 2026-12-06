#!/usr/bin/env bash
# 2026-11-03 LFM3-1.7B one-pass PROSE ~500 tok: teacher Qwen3.8-27B (ninfer, 1 server/GPU) -> targets (dev + 448 train) -> LoRA SFT -> Q4_0 -> dev eval -> Haiku judge_prose_tx.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
ART=~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer
PY=~/.venvs/lfm3/bin/python; B=/media/big-disk-2/lfm3/LFM3-1.7B; W=/media/big-disk-2/lfm3; LC=$HOME/llama.cpp-lfm3; BIN=$LC/build-cuda/bin
srv=()
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g ~/ninfer/build/apps/ninfer-serve $ART --host 127.0.0.1 --port 863$((6+g)) --max-context 65536 \
    --kv-capacity auto --max-concurrency 3 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/q38_p500_$g.log 2>&1 &
  srv+=($!)
done
for g in 0 1; do until curl -sf localhost:863$((6+g))/v1/models >/dev/null; do sleep 5; done; done
G() { python3 eval/onepass_summary.py --url http://127.0.0.1:$1/v1 --model q38 --prose500 --max-tokens 1200 --parallel 3 --split $2 --transcripts $3 --out $4; }
( G 8636 data/split_msdev.json data/moneyshow/transcripts runs/student/s5-msdev-q38p500
  G 8636 data/split_rt_quick12.json data/v2/transcripts runs/student/s5-q12-q38p500
  G 8636 data/split_ali20.json data/alimeeting/transcripts runs/student/s5-ali20-q38p500
  G 8636 data/split_1ptrain_ms.json data/moneyshow/transcripts runs/teacher/q38-p500-train-ms
  G 8636 data/split_1ptrain_ali.json data/alimeeting/transcripts runs/teacher/q38-p500-train-ali ) &
G 8637 data/split_1ptrain_ivod.json data/v2/transcripts runs/teacher/q38-p500-train-ivod
wait
kill "${srv[@]}"; sleep 20; echo "Q38 P500 GEN DONE"
$PY distill/build_onepass_rows_p500.py data/lfm3_p500_rows.jsonl || exit 1
export PYTORCH_ALLOC_CONF=expandable_segments:True
for L in 65536 49152; do
  CUDA_VISIBLE_DEVICES=0,1 $PY -m torch.distributed.run --nproc_per_node 2 distill/lfm3_sft.py --rows data/lfm3_p500_rows.jsonl \
    --out $W/lora-p500 --epochs 2 --lr 1e-4 --rank 32 --accum 16 --max-len $L --drop-long --val-sessions 8 && { echo "SFT OK max-len $L"; break; }
  echo "SFT FAILED max-len $L"
done
ls $W/lora-p500/epoch1 >/dev/null || { echo "no adapter"; exit 1; }
CUDA_VISIBLE_DEVICES=0 $PY distill/lfm3_merge.py $B $W/lora-p500/epoch1 $W/merged-p500 || exit 1
$PY $LC/convert_hf_to_gguf.py $W/merged-p500 --outtype bf16 --outfile $W/p500-bf16.gguf || exit 1
$BIN/llama-quantize $W/p500-bf16.gguf runs/lfm3/p500-Q4_0.gguf Q4_0 || exit 1
gen() {
  CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m $2 --jinja -ngl 99 -c 65536 -fa on -ctk q4_0 -ctv q4_0 --port 8633 > logs/lfm3_p500_server.log 2>&1 & SV=$!
  until curl -sf localhost:8633/v1/models >/dev/null; do sleep 3; done
  for S in "msdev data/split_msdev.json data/moneyshow/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts"; do read P SP TR <<< "$S"
    python3 eval/onepass_summary.py --url http://127.0.0.1:8633/v1 --model lfm3 --prose500 --max-tokens 1000 --split $SP --transcripts $TR --out runs/student/s5-$P-$1
  done; kill $SV; sleep 5
}
gen lfm3p500ft runs/lfm3/p500-Q4_0.gguf
gen lfm3p500zs runs/lfm3_screen/models/LFM3-1.7B-QAD-Q4_0.gguf
R=reports/lfm3_p500.txt
for S in "msdev data/split_msdev.json data/moneyshow/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts"; do read P SP TR <<< "$S"
  for A in q38p500 lfm3p500zs lfm3p500ft; do echo "== $P $A" | tee -a $R
    python3 eval/judge_prose_tx.py --candidate runs/student/s5-$P-$A --judge-url haiku --judge-model haiku --split $SP --transcripts $TR \
      --out reports/judge_prose_tx_p500_s5-$P-$A.json 2>&1 | tail -1 | tee -a $R
  done
done
echo "LFM3 P500 CHAIN DONE" | tee -a $R
