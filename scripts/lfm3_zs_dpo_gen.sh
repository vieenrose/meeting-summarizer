#!/usr/bin/env bash
# 2026-11-04: merge DPO adapter dpo-zs1 -> BF16 GGUF -> Q4_0 -> prose500 on the selection split (no judge: quota).
cd /home/luigi/meeting-summarizer; PY=~/.venvs/lfm3/bin/python; B=/media/big-disk-2/lfm3/LFM3-1.7B; W=/media/big-disk-2/lfm3; LC=$HOME/llama.cpp-lfm3; BIN=$LC/build-cuda/bin; R=reports/lfm3_zs_dpo_gen.txt
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
CUDA_VISIBLE_DEVICES=0 $PY distill/lfm3_merge.py $B $W/dpo-zs1 $W/merged-dpozs1 || { log "merge failed"; exit 1; }
$PY $LC/convert_hf_to_gguf.py $W/merged-dpozs1 --outtype bf16 --outfile $W/dpozs1-bf16.gguf || { log "convert failed"; exit 1; }
$BIN/llama-quantize $W/dpozs1-bf16.gguf runs/lfm3/dpozs1-Q4_0.gguf Q4_0 || { log "quantize failed"; exit 1; }
log "GGUF ready"
CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m runs/lfm3/dpozs1-Q4_0.gguf --jinja -ngl 99 -c 196608 -fa on -ctk q4_0 -ctv q4_0 --port 8654 > logs/lfm3_zs_dpo_gen_server.log 2>&1 & SV=$!
until curl -sf localhost:8654/v1/models >/dev/null; do sleep 3; kill -0 $SV 2>/dev/null || { log "server died"; exit 1; }; done
for S in "ms data/moneyshow/transcripts" "ali data/alimeeting/transcripts" "ivod data/v2/transcripts"; do read P TR <<< "$S"
  python3 eval/onepass_summary.py --url http://127.0.0.1:8654/v1 --model lfm3 --prose500 --max-tokens 1000 --split reports/p500sel/sel_$P.json --transcripts $TR --out runs/student/s6-sel-$P-dpozs1
done
kill $SV; log "GEN DONE dpozs1 (judge not run)"
