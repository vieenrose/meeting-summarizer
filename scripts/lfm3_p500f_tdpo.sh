#!/usr/bin/env bash
# 2026-11-05 DPO with teacher-chosen pairs (distill/p500f_teacher_pairs.py): chosen = Qwen 500F target, rejected = worst p500f1 on-policy sample.

cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=~/.venvs/lfm3/bin/python; W=/media/big-disk-2/lfm3; LC=$HOME/llama.cpp-lfm3; BIN=$LC/build-cuda/bin; T=p500f1
R=reports/lfm3_p500f_tdpo.txt; log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }

# 3. pairs + DPO
python3 distill/p500f_teacher_pairs.py data/p500f_teacher_pairs.jsonl | tee -a $R
$PY distill/dpo_hf.py --base $W/merged-p500f1 --rows data/p500f_teacher_pairs.jsonl --out $W/dpo-tf1 \
  --lfm3 --targets all-linear --rank 16 --epochs 2 --lr 1e-5 --accum 8 --val-sessions 8 > logs/lfm3_tdpo.log 2>&1 || { log "DPO failed"; exit 1; }
grep "val margin" logs/lfm3_tdpo.log | tee -a $R
CUDA_VISIBLE_DEVICES=0 $PY distill/lfm3_merge.py $W/merged-p500f1 $W/dpo-tf1 $W/merged-tdpof1 && \
$PY $LC/convert_hf_to_gguf.py $W/merged-tdpof1 --outtype bf16 --outfile $W/tdpof1-bf16.gguf && \
$BIN/llama-quantize $W/tdpof1-bf16.gguf runs/lfm3/tdpof1-Q4_0.gguf Q4_0 || { log "export failed"; exit 1; }
# 4. selection split
SEL=("ms reports/p500sel/sel_ms.json data/moneyshow/transcripts" "ali reports/p500sel/sel_ali.json data/alimeeting/transcripts" "ivod reports/p500sel/sel_ivod.json data/v2/transcripts")
CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m runs/lfm3/tdpof1-Q4_0.gguf --jinja -ngl 99 -c 196608 -fa on -ctk q4_0 -ctv q4_0 --port 8691 > logs/lfm3_tdpo_sel.log 2>&1 & SV=$!
until curl -sf localhost:8691/v1/models >/dev/null; do sleep 3; kill -0 $SV 2>/dev/null || { log "sel server died"; exit 1; }; done
bad=0
for S in "${SEL[@]}"; do read P SP TR <<< "$S"
  python3 eval/onepass_summary.py --url http://127.0.0.1:8691/v1 --model lfm3 --prose500f --max-tokens 1000 --split $SP --transcripts $TR --out runs/student/s6-sel-$P-tdpof1
  python3 eval/judge_prose_tx.py --candidate runs/student/s6-sel-$P-tdpof1 --judge-url haiku --judge-model haiku --parallel 8 --retrieve-uncited \
    --split $SP --transcripts $TR --out reports/p500sel/selres_$P-tdpof1.json 2>&1 | tail -n 1 | tee -a $R
  bad=$((bad + $(python3 -c "import json;print(sum(r['verdict']=='contradicted' for r in json.load(open('reports/p500sel/selres_$P-tdpof1.json'))['rows']))")))
done; kill $SV; wait $SV
log "tdpof1 selection contradicted: $bad (p500f1 89, dpof1 101)"
log "TDPO DONE"
