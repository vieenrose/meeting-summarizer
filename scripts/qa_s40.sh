#!/usr/bin/env bash
# 2026-11-11 user: 40 questions per meeting, then complete the calibration (dev + pool). Go deepseek high writes, q38 converts to MCQ + refill (no traps: no signal).
# Then scores the q38 references (2 samples for selection, 2x as held-out check) and the zero-shot small models on dev; q38 samples A (runs/tgtq) and B on the pool.
cd ~/meeting-summarizer; export QA_GEN_EFFORT=high VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500; R=reports/qa_s40.txt; mkdir -p reports/qa_s40
ALL="msdev:data/split_msdev.json:data/moneyshow/transcripts q12:data/split_rt_quick12.json:data/v2/transcripts ali20:data/split_ali20.json:data/alimeeting/transcripts moneyshow:data/split_rdb_moneyshow.json:data/moneyshow/transcripts ivod:data/split_rdb_ivod.json:data/v2/transcripts alimeeting:data/split_rdb_alimeeting.json:data/alimeeting/transcripts aishell4:data/split_rdb_aishell4.json:data/aishell4/transcripts"
for s in $ALL; do IFS=: read D SP TR <<< "$s"
  python3 eval/qa_build_sal.py $SP $TR data/qa_s40/$D --per 40 --slices 3 --url go --model deepseek-v4.1-flash --parallel 8 2>&1 | tail -n 1 | cut -c1-300 >> $R
  python3 eval/qa_mcq.py data/qa_s40/$D data/qa_s40_mcq/$D 2>&1 | tail -n 1 | cut -c1-300 >> $R
  python3 eval/qa_mcq_refill.py data/qa_s40/$D data/qa_s40_mcq/$D data/qa_s40_mcq2/$D 2>&1 | tail -n 1 | cut -c1-300 >> $R
done; echo "S40 BUILT $(date +%H:%M)" >> $R
sc() { QA_EFFORT=high QA_KEY_FILE=~/.secrets/opencode_key python3 eval/qa_score_mcq.py data/qa_s40_mcq2/$1 runs/student/$2 reports/qa_s40/$2.json --url https://opencode.ai/inference/go/openai/v1 --model deepseek-v4.1-flash --parallel 8 2>&1 | tail -n 1 | cut -c1-250 >> $R; }
for P in msdev q12 ali20; do for C in q38rd-$P q38rdB-$P q38rd2x-$P rd0-$P sparkf1.7B-$P sparkf4B-$P bolt4gb-$P-s1 rdsft1p1-$P q38rdSHUF-$P; do [ -d runs/student/$C ] && sc $P $C || echo "missing $C" >> $R; done; done
echo "S40 DEV SCORED $(date +%H:%M)" >> $R
for s in $ALL; do IFS=: read D SP TR <<< "$s"; case $D in msdev|q12|ali20) continue;; esac
  python3 eval/tgt_go.py $SP $TR /nonexistent runs/student/q38rdB-pool-$D --parallel 4 --model q38 --url http://127.0.0.1:8791/v1/chat/completions > logs/rdb/q38rdB-pool-$D.out 2>&1
  sc $D tgtq-$D; sc $D q38rdB-pool-$D
done; echo "S40 DONE $(date +%H:%M)" >> $R
