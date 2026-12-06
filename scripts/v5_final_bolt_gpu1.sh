#!/usr/bin/env bash
# 2026-11-16 frozen final test: while the Bolt generation still holds GPU0, the idle q38 of GPU1 (port 8791) judges the sets whose 4 seeds are
# already generated (same command as scripts/v5_final_bolt.sh, which skips the reports found). Stops when the generation has ended.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
S=runs/student; C=reports/v5_contr_lu; L=logs/v5_final_bolt_gpu1.log; . scripts/v5_dp_sets.sh
for d in tms ta4 tali tivod; do dp_set $d
  until [ "$(grep -o "shape g0mcT-n32k-$d-s[0-9]" reports/v5_dp.txt | sort -u | wc -l)" -ge 4 ]; do pgrep -f "scripts/v5_dp_eval.sh g0mcT" > /dev/null || exit 0; sleep 60; done
  python3 eval/strip_lists.py g0mcT-n32k g0mcTNL-n32k $d >> $L 2>&1
  for s in 1 2 3 4; do X=g0mcTNL-n32k-$d-s$s; [ -f $C/$X.json ] && continue; pgrep -f "scripts/v5_dp_eval.sh g0mcT" > /dev/null || exit 0
    python3 eval/judge_prose_tx.py --candidate $S/$X --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 6 --retrieve-uncited --split $SP --transcripts $TR --strip-titles --out $C/$X.json >> $L 2>&1
  done
done
