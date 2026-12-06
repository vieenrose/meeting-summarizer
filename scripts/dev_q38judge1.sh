#!/usr/bin/env bash
# 2026-11-11 user: "gpu1 idle". Same as dev_q38judge.sh but now, on the main q38 server (GPU1, port 8791, shared, never killed): dev references re-scored with the q38 thinking judge.
cd ~/meeting-summarizer; R=reports/dev_q38judge.txt; mkdir -p reports/dev_q38judge; export QA_THINK=1; unset QA_EFFORT QA_KEY_FILE
for C in rdsft1p1 q38rd2x rd0 q38rd sparkf1.7B q38rdB sparkf4B; do for D in msdev q12 ali20; do [ -d runs/student/$C-$D ] || continue
  python3 eval/qa_score_mcq.py data/qa_s40_cal/$D runs/student/$C-$D reports/dev_q38judge/$C-$D.json --url http://127.0.0.1:8791/v1 --model q38 --parallel 6 2>&1 | tail -n 1 | cut -c1-250 >> $R; done; done
echo "DEVQ38 DONE $(date +%H:%M)" >> $R
