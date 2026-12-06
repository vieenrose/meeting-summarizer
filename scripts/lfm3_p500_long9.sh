#!/usr/bin/env bash
# 2026-11-03 re-run IVOD train sessions rejected at --max-context 65536 (3 samples each): phase 1 server 96k, phase 2 server 150k for what is still missing.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
until grep -q "K3 GEN DONE" logs/lfm3_p500_chain2.log; do sleep 30; done
kill 953519; sleep 20
for CTX in 98304 150000; do
  CUDA_VISIBLE_DEVICES=1 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8637 --max-context $CTX \
    --kv-capacity auto --max-concurrency 1 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/q38_p500_long_$CTX.log 2>&1 & SV=$!
  until curl -sf localhost:8637/v1/models >/dev/null; do sleep 5; done
  for sfx in "" -s1 -s2; do
    T=0.2; S=-1; [ -n "$sfx" ] && { T=0.7; S=${sfx#-s}; }
    python3 - "$sfx" <<'P'
import json,os,sys
sfx=sys.argv[1]; s=json.load(open("data/split_1ptrain_ivod.json"))["heldout"]
miss=[x for x in s if not os.path.exists(f"runs/teacher/q38-p500-train-ivod{sfx}/{x}.json")]
json.dump({"heldout":miss},open("data/split_p500_long9.json","w")); print(sfx or "base",len(miss),"to run",flush=True)
P
    python3 eval/onepass_summary.py --url http://127.0.0.1:8637/v1 --model q38 --prose500 --max-tokens 1200 --parallel 1 --temperature $T --seed $S \
      --split data/split_p500_long9.json --transcripts data/v2/transcripts --out runs/teacher/q38-p500-train-ivod$sfx
  done
  kill $SV; sleep 20
done
echo "LONG9 DONE"
