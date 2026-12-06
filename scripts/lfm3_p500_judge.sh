#!/usr/bin/env bash
# 2026-11-03: Haiku judge_prose_tx on all 3 Qwen samples per train transcript (rejection sampling input).
cd /home/luigi/meeting-summarizer; R=reports/lfm3_p500_select.txt; mkdir -p reports/p500sel
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
for D in "ms data/moneyshow/transcripts" "ali data/alimeeting/transcripts" "ivod data/v2/transcripts"; do read T TR <<< "$D"
  python3 - $T <<'PY'
import json,os,sys
t=sys.argv[1]; json.dump({"heldout":sorted(f[:-5] for f in os.listdir(f"runs/teacher/q38-p500-train-{t}"))},open(f"reports/p500sel/split_{t}.json","w"))
PY
  for S in "" -s1 -s2; do
    log "== $T$S"
    python3 eval/judge_prose_tx.py --candidate runs/teacher/q38-p500-train-$T$S --judge-url haiku --judge-model haiku \
      --parallel 12 --split reports/p500sel/split_$T.json --transcripts $TR --out reports/p500sel/tx_$T$S.json 2>&1 | tail -1 | tee -a $R
  done
done
log "P500 SELECT JUDGE DONE"
