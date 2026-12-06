#!/usr/bin/env bash
# 2026-11-16 #80: questionnaires of the FROZEN final test (data/v5test), for the "coverage at equal length" part of the bar (docs/review-2026-11-16.md §7.2).
# Recipe of the dev questionnaires (scripts/qa_s40.sh + qa_cal_check.sh + pool_cal40.sh): 40 salient questions per meeting -> MCQ (+ refill) ->
# 2 q38 RD references (800 + 500 chars/h) -> items both references answer (qa_cal.py). Differences, all independent of the candidates:
#   writer = q38 local (the Go allowance is near its 75 % limit) instead of Go deepseek high; calibration judge = q38 thinking instead of Go deepseek high;
#   transcripts over 180 kB are written in consecutive parts (--chunk-kb, q38 context 98k); a meeting over the q38 context gets no reference -> no questionnaire.
# No candidate (Bolt, mobile-v2) is read or scored here. Only counts go to the report; never open the outputs before the final candidate is fixed.
# Restartable (every step skips finished files; kill by PID when q38 is needed elsewhere). usage: [DOMS="ms a4 ali ivod"] [PAR=3] scripts/v5_test_qa.sh
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500
unset QA_EFFORT QA_KEY_FILE QA_GEN_EFFORT QA_URL QA_B
R=reports/v5_test_qa.txt; Q=data/v5test; U=http://127.0.0.1:8791/v1; PAR=${PAR:-3}; mkdir -p reports/v5_test_qa logs/v5_test_qa
tr_of() { case $1 in ms) echo data/moneyshow/transcripts;; ivod) echo data/v2/transcripts;; a4) echo data/aishell4/transcripts;; ali) echo data/alimeeting/transcripts;; esac; }
curl -sf $U/models > /dev/null || { echo "$(date +%H:%M) q38 not reachable" >> $R; exit 1; }
echo "$(date +%H:%M) TEST QA start" >> $R
for d in ${DOMS:-ms a4 ali ivod}; do SP=$Q/split_$d.json; TR=$(tr_of $d)
  grep -q " t$d QA DONE" $R && continue
  python3 eval/qa_build_sal.py $SP $TR $Q/qa_open/$d --per 40 --slices 3 --parallel $PAR --chunk-kb 180 2>&1 | tail -n 1 | cut -c1-400 >> $R
  python3 eval/qa_mcq.py $Q/qa_open/$d $Q/qa_mcq/$d 2>&1 | tail -n 1 | cut -c1-300 >> $R
  python3 eval/qa_mcq_refill.py $Q/qa_open/$d $Q/qa_mcq/$d $Q/qa_mcq2/$d 2>&1 | tail -n 1 | cut -c1-300 >> $R
  for v in A B; do C=tq38rd$v-$d
    python3 eval/tgt_go.py $SP $TR /nonexistent runs/student/$C --parallel $PAR --model q38 --url $U/chat/completions > logs/v5_test_qa/$C.out 2>&1
    echo "ref $C files=$(ls runs/student/$C/*.json 2>/dev/null | wc -l) skipped=$(grep -c "SKIP\|FAILED\|EMPTY" logs/v5_test_qa/$C.out)" >> $R
    QA_THINK=1 python3 eval/qa_score_mcq.py $Q/qa_mcq2/$d runs/student/$C reports/v5_test_qa/$C.json --url $U --model q38 --parallel $PAR 2>&1 | tail -n 1 | cut -c1-250 >> $R
  done
  python3 eval/qa_cal.py $Q/qa_mcq2/$d reports/v5_test_qa/tq38rdA-$d.json reports/v5_test_qa/tq38rdB-$d.json $Q/qa_cal/$d >> $R 2>&1
  echo "$(date +%H:%M) t$d QA DONE" >> $R
done; echo "TEST QA DONE $(date +%H:%M)" >> $R
