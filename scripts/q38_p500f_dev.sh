#!/usr/bin/env bash
# 2026-11-04 option 1 pilot: Qwen3.8-27B with PROMPT_PROSE_500F (one fact + one anchor per sentence) on dev (msdev/ali20/q12), k=1 T0.2,
# then Haiku --retrieve-uncited. Compare with s5-*-q38p500 (19/43/24 % contradicted). Waits for the dpoc0 chain to free both GPUs.
cd /home/luigi/meeting-summarizer; R=reports/dev_judge_ret/README.txt
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
until grep -q "GEN DONE dpoc0\|failed\|died" reports/lfm3_c0_dpo_gen.txt 2>/dev/null; do sleep 60; done
SPL=("msdev data/split_msdev.json data/moneyshow/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts")
CUDA_VISIBLE_DEVICES=0,1 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8636 \
  --max-context 98304 --kv-capacity auto --max-concurrency 2 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/q38_p500f_server.log 2>&1 & SV=$!
until curl -sf localhost:8636/v1/models >/dev/null; do sleep 5; kill -0 $SV 2>/dev/null || { echo "q38 p500f server died" >> $R; exit 1; }; done
for S in "${SPL[@]}"; do read P SP TR <<< "$S"
  python3 eval/onepass_summary.py --url http://127.0.0.1:8636/v1 --model q38 --prose500f --max-tokens 1000 --parallel 2 \
    --split $SP --transcripts $TR --out runs/student/s5-$P-q38p500f >> logs/q38_p500f_gen.log 2>&1
done
kill $SV; wait $SV
for S in "${SPL[@]}"; do read P SP TR <<< "$S"
  python3 eval/judge_prose_tx.py --candidate runs/student/s5-$P-q38p500f --judge-url haiku --judge-model haiku --parallel 6 --retrieve-uncited \
    --split $SP --transcripts $TR --out reports/dev_judge_ret/tx_q38p500f-$P.json 2>&1 | tail -1 >> $R
done
echo "$(date +%m-%d\ %H:%M) Q38 P500F DEV DONE" >> $R
