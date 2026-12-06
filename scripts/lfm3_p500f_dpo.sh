#!/usr/bin/env bash
# 2026-11-05 plan §6 on p500f1: on-policy k=4 (T0.7) with PROMPT_PROSE_500F -> Haiku --retrieve-uncited -> pairs
# (rate score) -> DPO (RPO) on merged-p500f1 -> merge, Q4_0 -> selection split vs p500f1 (89 contradicted).
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=~/.venvs/lfm3/bin/python; W=/media/big-disk-2/lfm3; LC=$HOME/llama.cpp-lfm3; BIN=$LC/build-cuda/bin; T=p500f1
R=reports/lfm3_p500f_dpo.txt; log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
# 1. on-policy generation
M=runs/lfm3/p500f1-Q4_0.gguf
srv() { CUDA_VISIBLE_DEVICES=$1 $BIN/llama-server -m $M --jinja -ngl 99 -c 196608 -fa on -ctk q4_0 -ctv q4_0 --parallel 2 --port $2 > logs/lfm3_fdpo_srv$1.log 2>&1 & echo $!; }
S0=$(srv 0 8661); S1=$(srv 1 8662)
until curl -sf localhost:8661/v1/models >/dev/null && curl -sf localhost:8662/v1/models >/dev/null; do sleep 3; done
G() { python3 eval/onepass_summary.py --url http://127.0.0.1:$1/v1 --model lfm3 --prose500f --max-tokens 1000 --parallel 2 --temperature 0.7 --seed $5 --split $2 --transcripts $3 --out runs/student/onpol-$T-$4-s$5 >> logs/lfm3_fdpo_gen.log 2>&1; }
( for s in 1 2 3 4; do G 8661 data/split_1ptrain_ms.json data/moneyshow/transcripts ms $s; G 8661 data/split_1ptrain_ali.json data/alimeeting/transcripts ali $s; G 8661 data/split_a4train_a.json data/aishell4/transcripts a4a $s; done ) & P0=$!
( for s in 1 2 3 4; do G 8662 data/split_1ptrain_ivod.json data/v2/transcripts ivod $s; G 8662 data/split_a4train_b.json data/aishell4/transcripts a4b $s; done ) & P1=$!
wait $P0 $P1; kill $S0 $S1; wait $S0 $S1; log "ONPOLICY GEN DONE"
# 2. judge
mkdir -p reports/onpol_$T
J() { python3 eval/judge_prose_tx.py --candidate runs/student/onpol-$T-$1-$4 --judge-url haiku --judge-model haiku --parallel 4 --retrieve-uncited \
        --split $2 --transcripts $3 --out reports/onpol_$T/tx_$1-$4.json 2>&1 | tail -n 1 >> $R; }
for s in s1 s2 s3 s4; do
  J ms data/split_1ptrain_ms.json data/moneyshow/transcripts $s & a=$!
  J ali data/split_1ptrain_ali.json data/alimeeting/transcripts $s & b=$!
  J a4a data/split_a4train_a.json data/aishell4/transcripts $s & c=$!
  J a4b data/split_a4train_b.json data/aishell4/transcripts $s & d=$!
  J ivod data/split_1ptrain_ivod.json data/v2/transcripts $s & e=$!
  wait $a $b $c $d $e; log "JUDGE $s DONE"
done
# 3. pairs + DPO
python3 distill/p500f_onpol_pairs.py data/p500f_onpol_pairs.jsonl --tag $T | tee -a $R
$PY distill/dpo_hf.py --base $W/merged-p500f1 --rows data/p500f_onpol_pairs.jsonl --out $W/dpo-f1 \
  --lfm3 --targets all-linear --rank 16 --epochs 2 --lr 1e-5 --accum 8 --val-sessions 8 > logs/lfm3_fdpo.log 2>&1 || { log "DPO failed"; exit 1; }
grep "val margin" logs/lfm3_fdpo.log | tee -a $R
CUDA_VISIBLE_DEVICES=0 $PY distill/lfm3_merge.py $W/merged-p500f1 $W/dpo-f1 $W/merged-dpof1 && \
$PY $LC/convert_hf_to_gguf.py $W/merged-dpof1 --outtype bf16 --outfile $W/dpof1-bf16.gguf && \
$BIN/llama-quantize $W/dpof1-bf16.gguf runs/lfm3/dpof1-Q4_0.gguf Q4_0 || { log "export failed"; exit 1; }
# 4. selection split
SEL=("ms reports/p500sel/sel_ms.json data/moneyshow/transcripts" "ali reports/p500sel/sel_ali.json data/alimeeting/transcripts" "ivod reports/p500sel/sel_ivod.json data/v2/transcripts")
CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m runs/lfm3/dpof1-Q4_0.gguf --jinja -ngl 99 -c 196608 -fa on -ctk q4_0 -ctv q4_0 --port 8691 > logs/lfm3_fdpo_sel.log 2>&1 & SV=$!
until curl -sf localhost:8691/v1/models >/dev/null; do sleep 3; kill -0 $SV 2>/dev/null || { log "sel server died"; exit 1; }; done
bad=0
for S in "${SEL[@]}"; do read P SP TR <<< "$S"
  python3 eval/onepass_summary.py --url http://127.0.0.1:8691/v1 --model lfm3 --prose500f --max-tokens 1000 --split $SP --transcripts $TR --out runs/student/s6-sel-$P-dpof1
  python3 eval/judge_prose_tx.py --candidate runs/student/s6-sel-$P-dpof1 --judge-url haiku --judge-model haiku --parallel 8 --retrieve-uncited \
    --split $SP --transcripts $TR --out reports/p500sel/selres_$P-dpof1.json 2>&1 | tail -n 1 | tee -a $R
  bad=$((bad + $(python3 -c "import json;print(sum(r['verdict']=='contradicted' for r in json.load(open('reports/p500sel/selres_$P-dpof1.json'))['rows']))")))
done; kill $SV; wait $SV
log "dpof1 selection contradicted: $bad (p500f1 89)"
log "FDPO DONE"
