#!/usr/bin/env bash
# 2026-11-03 chain3: Qwen3.8-27B k=3 prose500 targets on AISHELL-4 train sessions (halves a/b on GPU0/GPU1). Judge afterwards with Haiku judge_prose_tx.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
ART=~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g ~/ninfer/build/apps/ninfer-serve $ART --host 127.0.0.1 --port 863$((6+g)) --max-context 65536 \
    --kv-capacity auto --max-concurrency 3 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/q38_p500_c3_$g.log 2>&1 &
done
for g in 0 1; do until curl -sf localhost:863$((6+g))/v1/models >/dev/null; do sleep 5; done; done
G() { python3 eval/onepass_summary.py --url http://127.0.0.1:$1/v1 --model q38 --prose500 --max-tokens 1200 --parallel 3 "${@:4}" --split $2 --transcripts data/aishell4/transcripts --out $3; }
for s in a b; do
  p=$([ $s = a ] && echo 8636 || echo 8637)
  ( G $p data/split_a4train_$s.json runs/teacher/q38-p500-train-a4$s
    G $p data/split_a4train_$s.json runs/teacher/q38-p500-train-a4$s-s1 --temperature 0.7 --seed 1
    G $p data/split_a4train_$s.json runs/teacher/q38-p500-train-a4$s-s2 --temperature 0.7 --seed 2 ) &
done
wait; echo "C3 GEN DONE"
