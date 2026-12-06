#!/usr/bin/env bash
# 2026-11-09 Round 2+ of Spark RFT (copy of spark_rft.sh). Usage: spark_rft2.sh TAG BASE_HF_DIR BASE_GGUF. Changes from rft1 (fine-tuning-expert review): 8 samples, sample dirs prefixed by TAG, dedup of repeated sentences, length stats, dropout 0.05, weight decay 0.01; judge jobs serialized; maxbad 0.15 (rft1 0.05 kept 37/247 sessions, 0 MoneyShow); samples with >10 % unjudged sentences ignored.
# Was: Spark self-distillation (RFT): 4 own samples per real training session with the spl2000 prompt, local 27B judge, best kept, SFT, eval on the 3 dev sets vs spl2000 (18/14/26 %, .78/.69/.89) and E4B OPD (11/12/12 %, .83/.98/.98).
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub PYTORCH_ALLOC_CONF=expandable_segments:True
PY=~/.venvs/lfm3/bin/python; W=/media/big-disk-2/spark; B=${2:?base HF dir}; BG=${3:?base gguf}; LC=$HOME/llama.cpp-lfm3; BIN=$LC/build-cuda/bin; R=reports/spark_rft.txt; T=${1:?tag}; LR="1500 至 2000"
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
q38() { CUDA_VISIBLE_DEVICES=1 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8791 --max-context 16384 --kv-capacity auto --max-concurrency 8 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/rft_q38.log 2>&1 & Q=$!
  until curl -sf localhost:8791/v1/models >/dev/null; do sleep 5; kill -0 $Q 2>/dev/null || { log "q38 died"; exit 1; }; done; }
spk() { CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m $1 --jinja -ngl 999 -c 262144 --parallel 4 --no-context-shift --reasoning off --port 8792 > logs/rft_srv.log 2>&1 & G=$!
  until curl -sf localhost:8792/v1/models >/dev/null; do sleep 3; kill -0 $G 2>/dev/null || { log "spark server died"; exit 1; }; done; }
if [ ! -s data/spark_${T}_rows.jsonl ]; then
  log "$T sampling + judging"; q38; spk $BG; SPECS=""
  for S in "moneyshow data/moneyshow/transcripts" "ivod data/v2/transcripts" "alimeeting data/alimeeting/transcripts" "aishell4 data/aishell4/transcripts"; do read D TR <<< "$S"
    for k in 0 1 2 3 4 5 6 7; do C=$T-$D-s$k
      python3 eval/onepass_summary.py --url http://127.0.0.1:8792/v1 --model spark --prose500f --len-range "$LR" --max-tokens 3000 --parallel 4 --temperature 0.7 --seed $((k+11)) --split data/split_rft_$D.json --transcripts $TR --out runs/student/${C}raw > logs/$C.out 2>&1
      python3 eval/trim_summary.py runs/student/${C}raw runs/student/$C --strip
      # judge on GPU1 while GPU0 samples the next set
      # one judge job at a time (rft1: up to 4 parallel jobs x 8 threads timed out the judge, sets left 0-50 % judged)
      [ -n "$JP" ] && wait $JP
      [ -s reports/spark/$C.json ] || { python3 eval/judge_prose_tx.py --candidate runs/student/$C --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 8 --retrieve-uncited --split data/split_rft_$D.json --transcripts $TR --out reports/spark/$C.json 2>&1 | tail -n 1 >> $R; } &
      JP=$!; J="$J $!"
    done; SPECS="$SPECS $D:$TR"
  done; kill $G; for j in $J; do wait $j; done; kill $Q; wait $Q 2>/dev/null
  python3 distill/spark_rft_rows.py data/spark_${T}_rows.jsonl $SPECS --k 8 --prefix $T --dedup --maxbad 0.15 --max-unparsed 0.1 --len-range "$LR" >> $R 2>&1 || { log "rows failed"; exit 1; }
fi
log "$T SFT start"
CUDA_VISIBLE_DEVICES=0,1 ~/.venvs/lfm3/bin/torchrun --nproc_per_node 2 distill/lfm3_sft.py --base $B --rows data/spark_${T}_rows.jsonl --out $W/lora-$T --epochs 2 --lr 5e-5 --rank 16 --accum 4 --max-len 98304 --drop-long --memeff --val-sessions 6 --dropout 0.05 --weight-decay 0.01 > logs/spark_${T}_sft.log 2>&1 || { log "SFT failed"; exit 1; }
grep -E 'over max-len|^train|val loss' logs/spark_${T}_sft.log | sort -u >> $R
for e in 0 1; do
  CUDA_VISIBLE_DEVICES=0 $PY distill/lfm3_merge.py $B $W/lora-$T/epoch$e $W/merged-$T$e && $PY $LC/convert_hf_to_gguf.py $W/merged-$T$e --outtype bf16 --outfile $W/$T$e-bf16.gguf && $BIN/llama-quantize --token-embedding-type bf16 --tensor-type attn_output=q8_0 --tensor-type attn_gate=bf16 $W/$T$e-bf16.gguf $W/spark-$T$e.gguf Q4_K_M || { log "export $e failed"; exit 1; }
done
q38
for e in 0 1; do spk $W/spark-$T$e.gguf
  for S in "msdev data/split_msdev.json data/moneyshow/transcripts runs/v2/ms-gold-dev" "q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000" "ali20 data/split_ali20.json data/alimeeting/transcripts runs/v2/ali-gold"; do read P SP TR GO <<< "$S"; C=$T$e-$P
    python3 eval/onepass_summary.py --url http://127.0.0.1:8792/v1 --model spark --prose500f --len-range "$LR" --max-tokens 3000 --parallel 4 --seed 1 --split $SP --transcripts $TR --out runs/student/${C}raw > logs/$C.out 2>&1
    python3 eval/trim_summary.py runs/student/${C}raw runs/student/$C --strip
    python3 eval/judge_prose_tx.py --candidate runs/student/$C --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 8 --retrieve-uncited --split $SP --transcripts $TR --out reports/spark/q38_$C.json 2>&1 | tail -n 1 | sed 's/^/q38judge /' >> $R
    python3 eval/judge_prose.py --units --candidate runs/student/$C --split $SP --gold $GO --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 8 --out reports/coverage/$C.json 2>&1 | tail -n 1 >> $R
  done; kill $G; wait $G 2>/dev/null
done
for S in "msdev data/split_msdev.json data/moneyshow/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts"; do read P SP TR <<< "$S"   # control on the same local judge
  [ -s reports/spark/q38_spl2000-$P.json ] || python3 eval/judge_prose_tx.py --candidate runs/student/spl2000-$P --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 8 --retrieve-uncited --split $SP --transcripts $TR --out reports/spark/q38_spl2000-$P.json 2>&1 | tail -n 1 | sed 's/^/q38judge /' >> $R
done; kill $Q
log "$T DONE"
