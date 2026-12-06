#!/usr/bin/env bash
# LFM3 arm eval = the screen's protocol: DEPLOY4K + 8 notes/window on q12 / ali20 / MS-dev, nj25 sample, Haiku tx judge.
# usage: scripts/lfm3_eval.sh TAG GGUF [PORT]
set -uo pipefail
cd /home/luigi/meeting-summarizer; T=$1; G=$2; SP=${3:-8161}; O=runs/lfm3; R=reports/lfm3.txt
mkdir -p $O/read $O/nj25 $O/judge $O/logs
LS=/home/luigi/llama.cpp-lfm3/build-cuda/bin/llama-server
export CUDA_VISIBLE_DEVICES=${EVAL_GPUS:-0} VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
$LS -m $G -ngl 99 -c 131072 -np 4 --jinja --swa-full --port $SP --alias rt > $O/logs/student_$T.log 2>&1 &
PID=$!; until curl -sf localhost:$SP/health >/dev/null; do sleep 3; kill -0 $PID 2>/dev/null || { log "$T server died"; exit 1; }; done
log "$T student up pid $PID"
DEPLOY4K="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096 --notes-per-window 8"
for S in "q12 data/split_rt_quick12.json data/v2/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts" \
         "msdev data/split_msdev.json data/moneyshow/transcripts"; do read P SPL TR <<< "$S"
  python3 eval/realtime_agent.py --url http://127.0.0.1:$SP/v1 --model rt --parallel 4 --split $SPL --transcripts $TR \
    --phone-pp 34.6 --phone-tg 7.0 --out $O/read/$P-$T $DEPLOY4K > $O/logs/read_$P-$T.log 2>&1
  log "$T read $P: $(grep -c notes $O/logs/read_$P-$T.log) sessions"
done
kill $PID; wait $PID 2>/dev/null; log "$T student down"
python3 - $T <<'Q'
import glob, json, os, random, sys
O = 'runs/lfm3'; T = sys.argv[1]
for p in ('q12', 'ali20', 'msdev'):
    d = f'{O}/read/{p}-{T}'; dst = f'{O}/nj25/{p}-{T}'; os.makedirs(dst, exist_ok=True)
    for f in glob.glob(f'{d}/*.json'):
        s = os.path.basename(f); r = json.load(open(f)); rng = random.Random(s + '25')
        ns = rng.sample(r['notes'], min(25, len(r['notes'])))
        prose = ''.join(n['text'].rstrip('。') + f" [{n['ts']}]。" for n in ns)
        json.dump({'notes': r['notes'], 'prose': prose}, open(f'{dst}/{s}', 'w'), ensure_ascii=False)
Q
tx() { python3 eval/judge_prose_tx.py --candidate $O/nj25/$1 --judge-url haiku --judge-model haiku \
  --split $2 --transcripts $3 --parallel 8 --out $O/judge/htx_$1.json 2>&1 | tail -n 1 | tee -a $R; }
tx q12-$T data/split_rt_quick12.json data/v2/transcripts & a=$!
tx ali20-$T data/split_ali20.json data/alimeeting/transcripts & b=$!
tx msdev-$T data/split_msdev.json data/moneyshow/transcripts & c=$!
wait $a $b $c
log "EVAL DONE $T"
