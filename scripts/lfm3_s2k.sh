#!/usr/bin/env bash
# 2026-11-06 SFT on 1516 synthetic + 478 real rows (data/lfm3_s2k_rows.jsonl), epochs 1-2 Q4_0, Haiku on selection split and synthdev/COSCUP s1 vs zero-shot and p500f1.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub PYTORCH_ALLOC_CONF=expandable_segments:True
PY=~/.venvs/lfm3/bin/python; B=/media/big-disk-2/lfm3/LFM3-1.7B; W=/media/big-disk-2/lfm3; LC=$HOME/llama.cpp-lfm3; BIN=$LC/build-cuda/bin
R=reports/lfm3_s2k.txt; log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
log "SFT start"
CUDA_VISIBLE_DEVICES=0,1 ~/.venvs/lfm3/bin/torchrun --nproc_per_node 2 distill/lfm3_sft.py --rows data/lfm3_s2k_rows.jsonl --out $W/lora-s2k --epochs 2 --lr 1e-4 --rank 32 --accum 16 --max-len 98304 --drop-long --memeff --val-sessions 8 >> logs/lfm3_s2k_sft.log 2>&1 || { log "SFT failed"; exit 1; }
grep "val loss" logs/lfm3_s2k_sft.log | tail -n 3 | tee -a $R
for e in 0 1; do
  CUDA_VISIBLE_DEVICES=0 $PY distill/lfm3_merge.py $B $W/lora-s2k/epoch$e $W/merged-s2k$e && $PY $LC/convert_hf_to_gguf.py $W/merged-s2k$e --outtype bf16 --outfile $W/s2k$e-bf16.gguf && $BIN/llama-quantize $W/s2k$e-bf16.gguf runs/lfm3/s2k$e-Q4_0.gguf Q4_0 || { log "export $e failed"; exit 1; }
done
log "GGUF ready"
SEL=("sel-ms reports/p500sel/sel_ms.json data/moneyshow/transcripts" "sel-ali reports/p500sel/sel_ali.json data/alimeeting/transcripts" "sel-ivod reports/p500sel/sel_ivod.json data/v2/transcripts" "syn data/split_synthdev.json data/synth_dev/tx_all" "cos data/split_coscup4.json data/synth_dev/tx_all")
arm() {  # tag gguf gpu port
  CUDA_VISIBLE_DEVICES=$3 $BIN/llama-server -m $2 --jinja -ngl 99 -c 196608 -fa on -ctk q4_0 -ctv q4_0 --parallel 2 --port $4 > logs/lfm3_s2k_$1.log 2>&1 & local SV=$!
  until curl -sf localhost:$4/v1/models >/dev/null; do sleep 3; kill -0 $SV 2>/dev/null || { log "$1 server died"; return 1; }; done
  for S in "${SEL[@]}"; do read P SP TR <<< "$S"
    python3 eval/onepass_summary.py --url http://127.0.0.1:$4/v1 --model lfm3 --prose500f --max-tokens 1000 --parallel 2 --seed 1 --split $SP --transcripts $TR --out runs/student/s2k-$1-$P > /dev/null 2>&1
  done; kill $SV; wait $SV
  for S in "${SEL[@]}"; do read P SP TR <<< "$S"
    echo "$1 $P $(python3 eval/judge_prose_tx.py --candidate runs/student/s2k-$1-$P --judge-url haiku --judge-model haiku --parallel 4 --retrieve-uncited --split $SP --transcripts $TR --out reports/synthdev/tx_s2k-$1-$P.json 2>&1 | tail -n 1)" | tee -a $R
  done
  log "$1 selection contradicted: $(python3 -c "import json;print(sum(sum(r['verdict']=='contradicted' for r in json.load(open(f'reports/synthdev/tx_s2k-$1-sel-{p}.json'))['rows']) for p in ['ms','ali','ivod']))") (p500f1 89)"
}
arm e0 runs/lfm3/s2k0-Q4_0.gguf 0 8693 & a=$!
arm e1 runs/lfm3/s2k1-Q4_0.gguf 1 8694 & b=$!
wait $a $b
log "S2K DONE"
