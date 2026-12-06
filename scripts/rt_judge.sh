#!/usr/bin/env bash
# Judge the realtime-agent bake-off once generation is done (replaces the tail of rt_bakeoff.sh,
# which waited on the dropped Bonsai 2 wrap-up): stop the generators, sample 25 notes per session
# (nj25-rt-*), run judge_prose_tx on notes and minutes, judge_prose for coverage, minutes_report,
# and print the table (eval/rt_report.py).
set -uo pipefail
cd /home/luigi/meeting-summarizer
REPORT=reports/rt_bakeoff.txt
until grep -q "GEN DONE" $REPORT 2>/dev/null && [ "$(ls runs/student/rt-q38-27b | wc -l)" -ge 10 ]; do sleep 60; done
kill $(cat logs/rt_bakeoff.pid) 2>/dev/null
kill $(cat logs/ninfer_q38.pid) 2>/dev/null; sleep 30
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill $p; done; sleep 15
python3 - <<'P'
import glob, json, os, random
for src in glob.glob('runs/student/rt-*'):
    dst = src.replace('/rt-', '/nj25-rt-')
    os.makedirs(dst, exist_ok=True)
    for f in glob.glob(f'{src}/ivod_*.json'):
        s = os.path.basename(f); r = json.load(open(f)); rng = random.Random(s + '25')
        ns = rng.sample(r['notes'], min(25, len(r['notes'])))
        prose = ''.join(n['text'].rstrip('。') + f" [{n['ts']}]。" for n in ns)
        json.dump({'notes': r['notes'], 'prose': prose}, open(f'{dst}/{s}', 'w'), ensure_ascii=False)
P
RT=$(ls -d runs/student/rt-* runs/student/nj25-rt-* | tr '\n' ' ')
JUDGE_SCRIPT=judge_prose_tx DIRS="$RT" bash scripts/v2_judge.sh >> logs/rt_bakeoff_judge.log 2>&1
JUDGE_SCRIPT=judge_prose DIRS="$(ls -d runs/student/rt-* | tr '\n' ' ')" bash scripts/v2_judge.sh >> logs/rt_bakeoff_judge.log 2>&1
for d in runs/student/rt-*; do echo "== $(basename $d)"; python3 eval/minutes_report.py --run $(basename $d); done | tee -a $REPORT
python3 eval/rt_report.py | tee -a $REPORT
echo "BAKEOFF DONE" | tee -a $REPORT
