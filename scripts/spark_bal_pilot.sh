#!/usr/bin/env bash
# 2026-11-07 Gated pilot: balanced targets on ~100 real sessions, 1 epoch SFT, eval on the 3 dev sets. Control: spl2000. Waits for spark_teacher_chars.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub PYTORCH_ALLOC_CONF=expandable_segments:True
PY=~/.venvs/lfm3/bin/python; W=/media/big-disk-2/spark; B=$W/Spark-X2.6-1.7B; LC=$HOME/llama.cpp-lfm3; BIN=$LC/build-cuda/bin; R=reports/spark_bal_pilot.txt
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
until grep -q 'BOUND DONE' reports/spark_teacher_chars.txt; do sleep 30; done; sleep 10
q38() { CUDA_VISIBLE_DEVICES=$1 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8791 --max-context 16384 --kv-capacity auto --max-concurrency 8 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/balp_q38.log 2>&1 & Q=$!
  until curl -sf localhost:8791/v1/models >/dev/null; do sleep 5; kill -0 $Q 2>/dev/null || { log "q38 died"; exit 1; }; done; }
q38 1; log "targets start"; SPECS=""
for S in "ms data/moneyshow/transcripts" "ivod data/v2/transcripts" "ali data/alimeeting/transcripts"; do read T TR <<< "$S"; SP=data/split_balpilot_$T.json; D=runs/teacher/balp-$T; V=reports/spark/balp-$T.json
  python3 distill/balanced_teacher.py --split $SP --transcripts $TR --chars-per 500 --out $D > logs/balp-$T.out 2>&1 || { log "teacher $T failed"; kill $Q; exit 1; }
  python3 eval/judge_prose_tx.py --candidate $D --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 8 --retrieve-uncited --split $SP --transcripts $TR --out $V 2>&1 | tail -n 1 >> $R
  SPECS="$SPECS $T:$TR:$D:$V"
done; kill $Q; wait $Q 2>/dev/null
python3 distill/build_balanced_rows.py data/spark_balp_rows.jsonl $SPECS >> $R 2>&1 || { log "rows failed"; exit 1; }
log "SFT start"
CUDA_VISIBLE_DEVICES=0,1 ~/.venvs/lfm3/bin/torchrun --nproc_per_node 2 distill/lfm3_sft.py --base $B --rows data/spark_balp_rows.jsonl --out $W/lora-balp --epochs 1 --lr 1e-4 --rank 32 --accum 4 --max-len 98304 --drop-long --memeff --val-sessions 4 > logs/spark_balp_sft.log 2>&1 || { log "SFT failed"; exit 1; }
grep -E 'over max-len|val loss' logs/spark_balp_sft.log | tail -n 4 >> $R
CUDA_VISIBLE_DEVICES=0 $PY distill/lfm3_merge.py $B $W/lora-balp/epoch0 $W/merged-balp && $PY $LC/convert_hf_to_gguf.py $W/merged-balp --outtype bf16 --outfile $W/balp-bf16.gguf && $BIN/llama-quantize --token-embedding-type bf16 --tensor-type attn_output=q8_0 --tensor-type attn_gate=bf16 $W/balp-bf16.gguf $W/spark-balp.gguf Q4_K_M || { log "export failed"; exit 1; }
q38 1; CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m $W/spark-balp.gguf --jinja -ngl 999 -c 98304 --no-context-shift --reasoning off --port 8792 > logs/balp_srv.log 2>&1 & G=$!
until curl -sf localhost:8792/v1/models >/dev/null; do sleep 3; kill -0 $G 2>/dev/null || { log "server died"; kill $Q; exit 1; }; done
for S in "msdev data/split_msdev.json data/moneyshow/transcripts runs/v2/ms-gold-dev" "q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000" "ali20 data/split_ali20.json data/alimeeting/transcripts runs/v2/ali-gold"; do read P SP TR GO <<< "$S"; C=balp-$P
  python3 eval/onepass_summary.py --url http://127.0.0.1:8792/v1 --model spark --prose-bal --max-tokens 4000 --seed 1 --split $SP --transcripts $TR --out runs/student/$C > logs/$C.out 2>&1
  python3 eval/judge_prose_tx.py --candidate runs/student/$C --judge-url haiku --judge-model haiku --parallel 4 --retrieve-uncited --split $SP --transcripts $TR --out reports/spark/$C.json 2>&1 | tail -n 1 >> $R
  python3 eval/judge_prose.py --units --candidate runs/student/$C --split $SP --gold $GO --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 8 --out reports/coverage/$C.json 2>&1 | tail -n 1 >> $R
done; kill $G $Q; python3 eval/anchor_balance.py balp >> $R 2>&1; log "PILOT DONE"
