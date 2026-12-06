#!/usr/bin/env bash
# 2026-11-06 sentence-level masked DPO from s2k e1 (real training domains + 600 synthetic; held-out excluded). Step 1: on-policy drafts, Qwen3.8-27B judge, repair, re-judge, masked rows. Training is a separate step.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
BIN=$HOME/llama.cpp-lfm3/build-cuda/bin; GG=runs/lfm3/s2k1-Q4_0.gguf; R=reports/lfm3_s2k_masked.txt; O=reports/onpol_s2k1; mkdir -p $O
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
python3 - <<'P'
import glob,json,os,random
ids=sorted(os.path.basename(f)[:-4] for f in glob.glob("data/synth_train/tx_all/*.txt")); random.Random(0).shuffle(ids); ids=ids[:600]
for k in (0,1): json.dump({"heldout":sorted(ids[k::2])},open(f"data/split_s2kmask_{k}.json","w"))
P
declare -A SP=([ms]=data/split_1ptrain_ms.json [ali]=data/split_1ptrain_ali.json [a4a]=data/split_a4train_a.json [a4b]=data/split_a4train_b.json [ivod]=data/split_1ptrain_ivod.json [syn0]=data/split_s2kmask_0.json [syn1]=data/split_s2kmask_1.json)
declare -A TX=([ms]=data/moneyshow/transcripts [ali]=data/alimeeting/transcripts [a4a]=data/aishell4/transcripts [a4b]=data/aishell4/transcripts [ivod]=data/v2/transcripts [syn0]=data/synth_train/tx_all [syn1]=data/synth_train/tx_all)
D0="ms ali a4a syn0"; D1="a4b ivod syn1"; log "start"
gen() { CUDA_VISIBLE_DEVICES=$1 $BIN/llama-server -m $GG --jinja -ngl 99 -c 196608 -fa on -ctk q4_0 -ctv q4_0 --parallel 2 --port $((8700+$1)) > logs/lfm3_s2km_gen$1.log 2>&1 & local SV=$!
  until curl -sf localhost:$((8700+$1))/v1/models >/dev/null; do sleep 3; kill -0 $SV 2>/dev/null || { log "gen server $1 died"; return 1; }; done
  local d rc=0; for d in $2; do python3 eval/onepass_summary.py --url http://127.0.0.1:$((8700+$1))/v1 --model lfm3 --prose500f --max-tokens 1000 --parallel 2 --seed 1 --split ${SP[$d]} --transcripts ${TX[$d]} --out runs/student/onpol-s2k1-$d-s1 > logs/lfm3_s2km_gen_$d.out 2>&1 || rc=1; done
  kill $SV; wait $SV 2>/dev/null; return $rc; }
gen 0 "$D0" & a=$!; gen 1 "$D1" & b=$!; wait $a; A=$?; wait $b; B=$?; [ $((A+B)) = 0 ] || { log "gen failed"; exit 1; }; log "GEN DONE"
for g in 0 1; do CUDA_VISIBLE_DEVICES=$g ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port $((8660+g)) --max-context 8192 --kv-capacity auto --max-concurrency 8 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/lfm3_s2km_q38$g.log 2>&1 & Q[$g]=$!; done
until curl -sf localhost:8660/v1/models >/dev/null && curl -sf localhost:8661/v1/models >/dev/null; do sleep 5; kill -0 ${Q[0]} 2>/dev/null && kill -0 ${Q[1]} 2>/dev/null || { log "q38 died"; exit 1; }; done
J() { for d in $2; do python3 eval/judge_prose_tx.py --candidate runs/student/$3-$d-s1 --judge-url http://127.0.0.1:$((8660+$1))/v1 --judge-model q38 --parallel 8 --retrieve-uncited --split ${SP[$d]} --transcripts ${TX[$d]} --out $O/$4_$d-s1.json 2>&1 | tail -n 1 >> $R; [ ${PIPESTATUS[0]} = 0 ] || return 1; done; }
step() { "$@" 0 "$D0" & a=$!; "$@" 1 "$D1" & b=$!; wait $a; A=$?; wait $b; B=$?; return $((A+B)); }
Jt() { J "$1" "$2" onpol-s2k1 tx; }; Jr() { J "$1" "$2" rep-s2k1 rep; }; Rp() { python3 distill/repair_drafts.py --url http://127.0.0.1:$((8660+$1))/v1 --tag s2k1 --doms $2 --parallel 8 >> $R 2>&1; }
step Jt || { log "judge failed"; kill ${Q[@]}; exit 1; }; log "JUDGE DONE"
step Rp || { log "repair failed"; kill ${Q[@]}; exit 1; }; log "REPAIR DONE"
step Jr; rc=$?; kill ${Q[@]}; wait ${Q[@]} 2>/dev/null; [ $rc = 0 ] || { log "rejudge failed"; exit 1; }
python3 distill/masked_pairs.py data/masked_s2k1.jsonl --tag s2k1 --seeds s1 >> $R 2>&1
log "S2KM PAIRS DONE"
