#!/usr/bin/env bash
# 2026-11-04 500F round: after Qwen prose500f train gen (k=3) -> Haiku judge all samples -> rejection-sampled rows
# (prompt PROMPT_PROSE_500F) -> SFT LoRA (as p500c) -> per epoch: merge, Q4_0, selection-split eval -> best epoch on dev.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
export PYTORCH_ALLOC_CONF=expandable_segments:True
PY=~/.venvs/lfm3/bin/python; B=/media/big-disk-2/lfm3/LFM3-1.7B; W=/media/big-disk-2/lfm3; LC=$HOME/llama.cpp-lfm3; BIN=$LC/build-cuda/bin
R=reports/lfm3_p500f.txt; log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
until grep -q "P500F TRAIN GEN DONE" reports/q38_p500f_train.txt 2>/dev/null; do sleep 60; done
log "train gen done"

# 1. Haiku judge every train sample
mkdir -p reports/p500f_train
J() { python3 eval/judge_prose_tx.py --candidate runs/teacher/q38-p500f-train-$1-$4 --judge-url haiku --judge-model haiku --parallel 4 \
        --split $2 --transcripts $3 --out reports/p500f_train/tx_$1-$4.json 2>&1 | tail -n 1 >> $R; }
for s in s1 s2 s3; do
  J ms data/split_1ptrain_ms.json data/moneyshow/transcripts $s & a=$!
  J ali data/split_1ptrain_ali.json data/alimeeting/transcripts $s & b=$!
  J a4a data/split_a4train_a.json data/aishell4/transcripts $s & c=$!
  J a4b data/split_a4train_b.json data/aishell4/transcripts $s & d=$!
  J ivod data/split_1ptrain_ivod.json data/v2/transcripts $s & e=$!
  wait $a $b $c $d $e; log "JUDGE $s DONE"
done

# 2. rows
python3 distill/build_onepass_rows_p500.py data/lfm3_p500f_rows.jsonl --src p500f --ctx 98304 \
  --exclude data/split_lfm3_select.json --maxbad 0.20 2>&1 | tail -n 3 | tee -a $R
log "rows $(wc -l < data/lfm3_p500f_rows.jsonl)"

# 3. SFT
ok=0
for L in 98304 65536; do
  CUDA_VISIBLE_DEVICES=0,1 ~/.venvs/lfm3/bin/torchrun --nproc_per_node 2 distill/lfm3_sft.py --rows data/lfm3_p500f_rows.jsonl \
    --out $W/lora-p500f --epochs 2 --lr 1e-4 --rank 32 --accum 16 --max-len $L --drop-long --memeff --val-sessions 8 \
    >> logs/lfm3_p500f_sft.log 2>&1 && { log "SFT OK max-len $L"; ok=1; break; }
  log "SFT FAILED max-len $L"
done
[ $ok = 1 ] || exit 1

# 4. per epoch: merge -> Q4_0 -> selection split (12 sessions), prompt 500F
gen() {  # tag gguf gpu port outprefix "name split transcripts"...
  local T=$1 G=$2 GPU=$3 PORT=$4 O=$5; shift 5
  CUDA_VISIBLE_DEVICES=$GPU $BIN/llama-server -m $G --jinja -ngl 99 -c 196608 -fa on -ctk q4_0 -ctv q4_0 --port $PORT > logs/lfm3_p500f_${T}_$GPU.log 2>&1 & local SV=$!
  until curl -sf localhost:$PORT/v1/models >/dev/null; do sleep 3; kill -0 $SV 2>/dev/null || { log "$T server died"; return 1; }; done
  for S in "$@"; do read P SP TR <<< "$S"
    python3 eval/onepass_summary.py --url http://127.0.0.1:$PORT/v1 --model lfm3 --prose500f --max-tokens 1000 --split $SP --transcripts $TR --out $O-$P-$T
  done; kill $SV; wait $SV
}
judge() {  # candidate split transcripts out
  python3 eval/judge_prose_tx.py --candidate $1 --judge-url haiku --judge-model haiku --parallel 8 --retrieve-uncited \
    --split $2 --transcripts $3 --out $4 2>&1 | tail -n 1 | tee -a $R
}
SEL=("ms reports/p500sel/sel_ms.json data/moneyshow/transcripts" "ali reports/p500sel/sel_ali.json data/alimeeting/transcripts" "ivod reports/p500sel/sel_ivod.json data/v2/transcripts")
for e in 0 1; do
  CUDA_VISIBLE_DEVICES=$e $PY distill/lfm3_merge.py $B $W/lora-p500f/epoch$e $W/merged-p500f$e && \
  $PY $LC/convert_hf_to_gguf.py $W/merged-p500f$e --outtype bf16 --outfile $W/p500f$e-bf16.gguf && \
  $BIN/llama-quantize $W/p500f$e-bf16.gguf runs/lfm3/p500f$e-Q4_0.gguf Q4_0 || { log "export epoch $e failed"; exit 1; }
done
log "GGUF ready"
gen p500f0 runs/lfm3/p500f0-Q4_0.gguf 0 8691 runs/student/s6-sel "${SEL[@]}" & g0=$!
gen p500f1 runs/lfm3/p500f1-Q4_0.gguf 1 8692 runs/student/s6-sel "${SEL[@]}" & g1=$!
wait $g0 $g1
best=0; bestbad=999999
for e in 0 1; do bad=0
  for S in "${SEL[@]}"; do read P SP TR <<< "$S"
    judge runs/student/s6-sel-$P-p500f$e $SP $TR reports/p500sel/selres_$P-p500f$e.json
    bad=$((bad + $(python3 -c "import json;print(sum(r['verdict']=='contradicted' for r in json.load(open('reports/p500sel/selres_$P-p500f$e.json'))['rows']))")))
  done
  log "epoch $e selection contradicted sentences: $bad"
  [ $bad -lt $bestbad ] && { best=$e; bestbad=$bad; }
done
log "best epoch $best"

# 5. dev (touched once, best epoch)
M=runs/lfm3/p500f$best-Q4_0.gguf
gen dev $M 0 8691 runs/student/dev-p500f "msdev data/split_msdev.json data/moneyshow/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts" & g0=$!
gen dev $M 1 8692 runs/student/dev-p500f "ali20 data/split_ali20.json data/alimeeting/transcripts" & g1=$!
wait $g0 $g1
judge runs/student/dev-p500f-msdev-dev data/split_msdev.json data/moneyshow/transcripts reports/dev_judge_ret/tx_p500f-msdev.json >> reports/dev_judge_ret/README.txt
judge runs/student/dev-p500f-ali20-dev data/split_ali20.json data/alimeeting/transcripts reports/dev_judge_ret/tx_p500f-ali20.json >> reports/dev_judge_ret/README.txt
judge runs/student/dev-p500f-q12-dev data/split_rt_quick12.json data/v2/transcripts reports/dev_judge_ret/tx_p500f-q12.json >> reports/dev_judge_ret/README.txt
log "P500F CHAIN DONE"
