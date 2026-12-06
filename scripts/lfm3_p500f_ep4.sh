#!/usr/bin/env bash
# 2026-11-05: val loss still falling at epoch 1 of lora-p500f (1.249 -> 1.227). (a) 4-epoch SFT, Q4_0 epochs 1-3 on selection split;
# (b) Q4 fidelity: p500f1 BF16 GGUF on selection split. Pick on selection contradicted count only.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
export PYTORCH_ALLOC_CONF=expandable_segments:True
PY=~/.venvs/lfm3/bin/python; B=/media/big-disk-2/lfm3/LFM3-1.7B; W=/media/big-disk-2/lfm3; LC=$HOME/llama.cpp-lfm3; BIN=$LC/build-cuda/bin
R=reports/lfm3_p500f_ep4.txt; log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
CUDA_VISIBLE_DEVICES=0,1 ~/.venvs/lfm3/bin/torchrun --nproc_per_node 2 distill/lfm3_sft.py --rows data/lfm3_p500f_rows.jsonl \
  --out $W/lora-p500f4e --epochs 4 --lr 1e-4 --rank 32 --accum 16 --max-len 98304 --drop-long --memeff --val-sessions 8 \
  >> logs/lfm3_p500f4e_sft.log 2>&1 || { log "SFT failed"; exit 1; }
grep "val loss" logs/lfm3_p500f4e_sft.log | tail -5 | tee -a $R
for e in 1 2 3; do
  CUDA_VISIBLE_DEVICES=0 $PY distill/lfm3_merge.py $B $W/lora-p500f4e/epoch$e $W/merged-p500f4e$e && \
  $PY $LC/convert_hf_to_gguf.py $W/merged-p500f4e$e --outtype bf16 --outfile $W/p500f4e$e-bf16.gguf && \
  $BIN/llama-quantize $W/p500f4e$e-bf16.gguf runs/lfm3/p500f4e$e-Q4_0.gguf Q4_0 || { log "export $e failed"; exit 1; }
done
log "GGUF ready"
SEL=("ms reports/p500sel/sel_ms.json data/moneyshow/transcripts" "ali reports/p500sel/sel_ali.json data/alimeeting/transcripts" "ivod reports/p500sel/sel_ivod.json data/v2/transcripts")
gen() {  # tag gguf gpu port
  CUDA_VISIBLE_DEVICES=$3 $BIN/llama-server -m $2 --jinja -ngl 99 -c 196608 -fa on -ctk q4_0 -ctv q4_0 --port $4 > logs/lfm3_p500f4e_$1.log 2>&1 & local SV=$!
  until curl -sf localhost:$4/v1/models >/dev/null; do sleep 3; kill -0 $SV 2>/dev/null || { log "$1 server died"; return 1; }; done
  for S in "${SEL[@]}"; do read P SP TR <<< "$S"
    python3 eval/onepass_summary.py --url http://127.0.0.1:$4/v1 --model lfm3 --prose500f --max-tokens 1000 --split $SP --transcripts $TR --out runs/student/s6-sel-$P-$1
  done; kill $SV; wait $SV
  for S in "${SEL[@]}"; do read P SP TR <<< "$S"
    python3 eval/judge_prose_tx.py --candidate runs/student/s6-sel-$P-$1 --judge-url haiku --judge-model haiku --parallel 8 --retrieve-uncited \
      --split $SP --transcripts $TR --out reports/p500sel/selres_$P-$1.json 2>&1 | tail -n 1 | tee -a $R
  done
  log "$1 selection contradicted: $(python3 -c "import json;print(sum(sum(r['verdict']=='contradicted' for r in json.load(open(f'reports/p500sel/selres_{p}-$1.json'))['rows']) for p in ['ms','ali','ivod']))")"
}
gen p500f4e1 runs/lfm3/p500f4e1-Q4_0.gguf 0 8693 & a=$!
gen p500f4e2 runs/lfm3/p500f4e2-Q4_0.gguf 1 8694 & b=$!
wait $a $b
gen p500f4e3 runs/lfm3/p500f4e3-Q4_0.gguf 0 8693 & a=$!
gen p500f1-bf16 $W/p500f1-bf16.gguf 1 8694 & b=$!
wait $a $b
log "EP4 DONE"
