#!/usr/bin/env bash
# 2026-11-07 noise-aware masked DPO from Spark-X2.6-1.7B zero-shot: real training domains + 600 synthetic degraded with distill/degrade_synth.py "all" (rates uncalibrated). Drafts, Qwen3.8-27B judge against the noisy transcript, repair, re-judge, DPO, matched-quant export, MS-dev/q12/ali20 eval.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub PYTORCH_ALLOC_CONF=expandable_segments:True SYN_TX=data/synth_noisy/all
PY=~/.venvs/lfm3/bin/python; W=/media/big-disk-2/spark; B=$W/Spark-X2.6-1.7B; LC=$HOME/llama.cpp-lfm3; BIN=$LC/build-cuda/bin; GG=$W/Spark-X2.6-1.7B-Q4_K_M.gguf; TAG=spn; R=reports/spark_noise_dpo.txt; O=reports/onpol_$TAG; mkdir -p $O reports/coverage
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
die() { log "$1"; log "SPARK NOISE END"; kill ${Q[@]} 2>/dev/null; exit 1; }
log start
python3 -c "import json;a=sum((json.load(open(f'data/split_s2kmask_{k}.json'))['heldout'] for k in (0,1)),[]);json.dump({'heldout':sorted(a)},open('data/split_s2kmask_all.json','w'))"
~/.venvs/pinyin/bin/python distill/degrade_synth.py data/synth_train/tx_all data/split_s2kmask_all.json data/synth_noisy >> $R 2>&1 || die "degrade failed"
declare -A SP=([ms]=data/split_1ptrain_ms.json [ali]=data/split_1ptrain_ali.json [a4a]=data/split_a4train_a.json [a4b]=data/split_a4train_b.json [ivod]=data/split_1ptrain_ivod.json [syn0]=data/split_s2kmask_0.json [syn1]=data/split_s2kmask_1.json)
declare -A TX=([ms]=data/moneyshow/transcripts [ali]=data/alimeeting/transcripts [a4a]=data/aishell4/transcripts [a4b]=data/aishell4/transcripts [ivod]=data/v2/transcripts [syn0]=$SYN_TX [syn1]=$SYN_TX)
D0="ms ali a4a syn0"; D1="a4b ivod syn1"
gen() { CUDA_VISIBLE_DEVICES=$1 $BIN/llama-server -m $GG --jinja -ngl 999 -c 196608 --no-context-shift --reasoning off --parallel 2 --port $((8780+$1)) > logs/spn_gen$1.log 2>&1 & local SV=$!
  until curl -sf localhost:$((8780+$1))/v1/models >/dev/null; do sleep 3; kill -0 $SV 2>/dev/null || { log "gen server $1 died"; return 1; }; done
  local d rc=0; for d in $2; do python3 eval/onepass_summary.py --url http://127.0.0.1:$((8780+$1))/v1 --model spark --prose500f --max-tokens 1000 --parallel 2 --seed 1 --split ${SP[$d]} --transcripts ${TX[$d]} --out runs/student/onpol-$TAG-$d-s1 > logs/spn_gen_$d.out 2>&1 || rc=1; done
  kill $SV; wait $SV 2>/dev/null; return $rc; }
gen 0 "$D0" & a=$!; gen 1 "$D1" & b=$!; wait $a; A=$?; wait $b; B2=$?; [ $((A+B2)) = 0 ] || die "gen failed"; log "GEN DONE"
for g in 0 1; do CUDA_VISIBLE_DEVICES=$g ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port $((8790+g)) --max-context 8192 --kv-capacity auto --max-concurrency 8 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/spn_q38$g.log 2>&1 & Q[$g]=$!; done
until curl -sf localhost:8790/v1/models >/dev/null && curl -sf localhost:8791/v1/models >/dev/null; do sleep 5; kill -0 ${Q[0]} 2>/dev/null && kill -0 ${Q[1]} 2>/dev/null || die "q38 died"; done
J() { for d in $2; do python3 eval/judge_prose_tx.py --candidate runs/student/$3-$d-s1 --judge-url http://127.0.0.1:$((8790+$1))/v1 --judge-model q38 --parallel 8 --retrieve-uncited --split ${SP[$d]} --transcripts ${TX[$d]} --out $O/$4_$d-s1.json 2>&1 | tail -n 1 >> $R; [ ${PIPESTATUS[0]} = 0 ] || return 1; done; }
step() { "$@" 0 "$D0" & a=$!; "$@" 1 "$D1" & b=$!; wait $a; A=$?; wait $b; B2=$?; return $((A+B2)); }
Jt() { J "$1" "$2" onpol-$TAG tx; }; Jr() { J "$1" "$2" rep-$TAG rep; }; Rp() { python3 distill/repair_drafts.py --url http://127.0.0.1:$((8790+$1))/v1 --tag $TAG --doms $2 --parallel 8 >> $R 2>&1; }
step Jt || die "judge failed"; log "JUDGE DONE"
step Rp || die "repair failed"; log "REPAIR DONE"
step Jr || die "rejudge failed"; kill ${Q[@]}; wait ${Q[@]} 2>/dev/null; Q=()
python3 distill/masked_pairs.py data/masked_$TAG.jsonl --tag $TAG --seeds s1 >> $R 2>&1 || die "pairs failed"; log "PAIRS DONE $(wc -l < data/masked_$TAG.jsonl)"
$PY distill/dpo_masked.py --base $B --rows data/masked_$TAG.jsonl --out /dev/null --check > logs/spn_check.log 2>&1 || die "check failed"
CUDA_VISIBLE_DEVICES=0,1 ~/.venvs/lfm3/bin/torchrun --nproc_per_node 2 distill/dpo_masked.py --base $B --rows data/masked_$TAG.jsonl --out $W/lora-$TAG > logs/spn_dpo.log 2>&1 || die "DPO failed"
log "DPO DONE"; grep -i 'val' logs/spn_dpo.log | tail -n 5 | cut -c1-160 >> $R
CUDA_VISIBLE_DEVICES=0 $PY distill/lfm3_merge.py $B $W/lora-$TAG $W/merged-$TAG && $PY $LC/convert_hf_to_gguf.py $W/merged-$TAG --outtype bf16 --outfile $W/$TAG-bf16.gguf && $BIN/llama-quantize --token-embedding-type bf16 --tensor-type attn_output=q8_0 --tensor-type attn_gate=bf16 $W/$TAG-bf16.gguf $W/spark-$TAG-matched.gguf Q4_K_M || die "export failed"
SPL=("msdev data/split_msdev.json data/moneyshow/transcripts runs/v2/ms-gold-dev" "q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000" "ali20 data/split_ali20.json data/alimeeting/transcripts runs/v2/ali-gold")
CUDA_VISIBLE_DEVICES=1 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8791 --max-context 8192 --kv-capacity auto --max-concurrency 8 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/spn_q38e.log 2>&1 & Q=($!)
until curl -sf localhost:8791/v1/models >/dev/null; do sleep 5; kill -0 ${Q[0]} 2>/dev/null || die "q38 died"; done
CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m $W/spark-$TAG-matched.gguf --jinja -ngl 999 -c 98304 --no-context-shift --reasoning off --port 8792 > logs/spn_srv.log 2>&1 & G=$!
until curl -sf localhost:8792/v1/models >/dev/null; do sleep 3; kill -0 $G 2>/dev/null || die "server died"; done
for S in "${SPL[@]}"; do read P SP2 TR GO <<< "$S"; C=$TAG-$P
  python3 eval/onepass_summary.py --url http://127.0.0.1:8792/v1 --model spark --prose500f --max-tokens 1000 --seed 1 --split $SP2 --transcripts $TR --out runs/student/$C > logs/$C.out 2>&1
  python3 eval/judge_prose_tx.py --candidate runs/student/$C --judge-url haiku --judge-model haiku --parallel 4 --retrieve-uncited --split $SP2 --transcripts $TR --out reports/spark/$C.json 2>&1 | tail -n 1 >> $R
  python3 eval/judge_prose.py --units --candidate runs/student/$C --split $SP2 --gold $GO --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 8 --out reports/coverage/$C.json 2>&1 | tail -n 1 >> $R
done
kill $G ${Q[@]}; log "SPARK NOISE END"
