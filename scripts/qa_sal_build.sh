#!/usr/bin/env bash
# 2026-11-11 user: questionnaire too detailed -> salient questionnaire (20 q/meeting, whole transcript, Go deepseek high), MCQ, traps reused from qa_big_mcq, then Go-judge scores
cd ~/meeting-summarizer; export QA_GEN_EFFORT=high; R=reports/qa_sal.txt
for X in "msdev data/split_msdev.json data/moneyshow/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts"; do read P SP TR <<< "$X"
  python3 eval/qa_build_sal.py $SP $TR data/qa_sal/$P --per 20 --slices 3 --url go --model deepseek-v4.1-flash --parallel 6 2>&1 | tail -n 1 >> $R
  python3 eval/qa_mcq.py data/qa_sal/$P data/qa_sal_mcq/$P 2>&1 | tail -n 1 >> $R
  python3 - $P <<'P'
import json,os,sys
P=sys.argv[1]
for f in os.listdir(f"data/qa_sal_mcq/{P}"):
    o=f"data/qa_big_mcq/{P}/{f}"
    if not os.path.exists(o): continue
    d=json.load(open(f"data/qa_sal_mcq/{P}/{f}")); d["questions"]=[x for x in d["questions"] if not x.get("trap")]+[x for x in json.load(open(o))["questions"] if x.get("trap")]
    json.dump(d,open(f"data/qa_sal_mcq/{P}/{f}","w"),ensure_ascii=False,indent=1)
P
done
export QA_EFFORT=high QA_KEY_FILE=~/.secrets/opencode_key
for C in txref q38rd q38rd2x; do for P in msdev q12 ali20; do [ -d runs/student/$C-$P ] || continue
  python3 eval/qa_score_mcq.py data/qa_sal_mcq/$P runs/student/$C-$P reports/qa_big/$C-$P.sal.mcq.json --url https://opencode.ai/inference/go/openai/v1 --model deepseek-v4.1-flash --parallel 12 2>&1 | tail -n 1 | sed "s/^/SALQ /" >> $R; done; done
echo "QA_SAL DONE $(date +%H:%M)" >> $R
