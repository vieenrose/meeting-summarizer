#!/usr/bin/env bash
# 2026-11-10 dpo5a: repair round. dpo3 stopped emitting EOS (36/42 dev outputs at the 3000-token cap, repeats, anchor spam).
# From dpo2 (last model that stops), pairs rebuilt from the same dpo3s samples by distill/spark_dpo_pairs2.py (degenerate samples
# only as rejected, one anchor per sentence, unique supported, worst-quarter coverage) + EOS in the chosen loss (--eos-w 1).
# Same prompt and length target as dpo3, so the only change is the pair selection and the stop training. Eval = spark_dpo2.sh.
# Usage: spark_dpo5a.sh TAG [EPOCHS]   (pairs in data/spark_TAG_pairs.jsonl; reuses a q38 already on 8791)
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub PYTORCH_ALLOC_CONF=expandable_segments:True
PY=~/.venvs/lfm3/bin/python; W=/media/big-disk-2/spark; B=${DB:-$W/merged-dpo2}; LC=$HOME/llama.cpp-lfm3; BIN=$LC/build-cuda/bin; R=reports/spark_dpo5.txt; T=${1:?tag}; LR="1500 至 2000"
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
q38() { curl -sf localhost:8791/v1/models >/dev/null && return; CUDA_VISIBLE_DEVICES=1 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8791 --max-context 16384 --kv-capacity auto --max-concurrency 8 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/d5/q38.log 2>&1 & Q=$!
  until curl -sf localhost:8791/v1/models >/dev/null; do sleep 5; kill -0 $Q 2>/dev/null || { log "q38 died"; exit 1; }; done; }
spk() { CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m $1 --jinja -ngl 999 -c 262144 --parallel 4 --no-context-shift --reasoning off --port 8793 > logs/d5/srv_$T.log 2>&1 & G=$!
  until curl -sf localhost:8793/v1/models >/dev/null; do sleep 3; kill -0 $G 2>/dev/null || { log "spark server died"; exit 1; }; done; }
if [ ! -s $W/spark-$T.gguf ]; then
  log "$T DPO start $(wc -l < data/spark_${T}_pairs.jsonl) pairs base $B"
  CUDA_VISIBLE_DEVICES=${TG:-0,1} ~/.venvs/lfm3/bin/torchrun --nproc_per_node ${NP:-2} distill/dpo_masked.py --base $B --rows data/spark_${T}_pairs.jsonl --out $W/lora-$T --epochs ${2:-2} --lr 5e-5 --accum 4 --val-sessions 8 --eos-w ${EW:-1} $XA > logs/spark_${T}.log 2>&1 || { log "DPO failed"; exit 1; }
  grep -iE 'val' logs/spark_${T}.log | tail -n 4 | cut -c1-160 >> $R; grep -E '^ep' logs/spark_${T}.log | sed -n '1p;$p' | cut -c1-120 >> $R
  CUDA_VISIBLE_DEVICES=0 $PY distill/lfm3_merge.py $B $W/lora-$T $W/merged-$T && $PY $LC/convert_hf_to_gguf.py $W/merged-$T --outtype bf16 --outfile $W/$T-bf16.gguf && $BIN/llama-quantize --token-embedding-type bf16 --tensor-type attn_output=q8_0 --tensor-type attn_gate=bf16 $W/$T-bf16.gguf $W/spark-$T.gguf Q4_K_M || { log "export failed"; exit 1; }
fi
q38; spk $W/spark-$T.gguf
for S in "msdev data/split_msdev.json data/moneyshow/transcripts runs/v2/ms-gold-dev" "q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000" "ali20 data/split_ali20.json data/alimeeting/transcripts runs/v2/ali-gold"; do read P SP TR GO <<< "$S"; C=$T-$P
  python3 eval/onepass_summary.py --url http://127.0.0.1:8793/v1 --model spark --prose500f --len-range "$LR" --max-tokens 3000 --seed 1 --split $SP --transcripts $TR --out runs/student/${C}raw > logs/d5/$C.out 2>&1
  python3 eval/trim_summary.py runs/student/${C}raw runs/student/$C --strip
  python3 ${MEAS:?} $TR ${C}raw >> $R
  python3 eval/judge_prose_tx.py --candidate runs/student/$C --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 8 --retrieve-uncited --split $SP --transcripts $TR --out reports/spark/q38_$C.json 2>&1 | tail -n 1 | sed 's/^/q38judge /' >> $R
  python3 eval/judge_prose.py --units --candidate runs/student/$C --split $SP --gold $GO --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 8 --out reports/coverage/$C.json 2>&1 | tail -n 1 >> $R
done; kill $G; wait $G 2>/dev/null; [ -n "$Q" ] && kill $Q
log "$T DONE"
