#!/usr/bin/env bash
# 2026-11-04: after C0 DPO: merge dpo-c0 onto merged-p500c0 -> BF16 GGUF -> Q4_0 -> prose500 on dev splits (judge run separately).
cd /home/luigi/meeting-summarizer; PY=~/.venvs/lfm3/bin/python; B=/media/big-disk-2/lfm3/merged-p500c0; W=/media/big-disk-2/lfm3; LC=$HOME/llama.cpp-lfm3; BIN=$LC/build-cuda/bin; R=reports/lfm3_c0_dpo_gen.txt
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
until grep -q "C0 DPO DONE" reports/lfm3_c0_dpo.txt 2>/dev/null; do sleep 60; done
grep -q "rc=0" reports/lfm3_c0_dpo.txt || { log "DPO failed"; exit 1; }
CUDA_VISIBLE_DEVICES=0 $PY distill/lfm3_merge.py $B $W/dpo-c0 $W/merged-dpoc0 || { log "merge failed"; exit 1; }
$PY $LC/convert_hf_to_gguf.py $W/merged-dpoc0 --outtype bf16 --outfile $W/dpoc0-bf16.gguf || { log "convert failed"; exit 1; }
$BIN/llama-quantize $W/dpoc0-bf16.gguf runs/lfm3/dpoc0-Q4_0.gguf Q4_0 || { log "quantize failed"; exit 1; }
log "GGUF ready"
run() {  # gpu port split-spec...
  CUDA_VISIBLE_DEVICES=$1 $BIN/llama-server -m runs/lfm3/dpoc0-Q4_0.gguf --jinja -ngl 99 -c 196608 -fa on -ctk q4_0 -ctv q4_0 --port $2 > logs/lfm3_c0_gen_$1.log 2>&1 & SV=$!
  until curl -sf localhost:$2/v1/models >/dev/null; do sleep 3; kill -0 $SV 2>/dev/null || { log "server $1 died"; return 1; }; done
  shift 2; for S in "$@"; do read P SP TR <<< "$S"
    python3 eval/onepass_summary.py --url http://127.0.0.1:$PORT/v1 --model lfm3 --prose500 --max-tokens 1000 --split $SP --transcripts $TR --out runs/student/dev-dpoc0-$P
  done; kill $SV; wait $SV
}
PORT=8681 run 0 8681 "msdev data/split_msdev.json data/moneyshow/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts" & P0=$!
PORT=8682 run 1 8682 "ali20 data/split_ali20.json data/alimeeting/transcripts" & P1=$!
wait $P0 $P1; log "GEN DONE dpoc0"
