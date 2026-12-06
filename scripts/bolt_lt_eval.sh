#!/usr/bin/env bash
# Bolt .litertlm eval on LiteRT-LM CPU, lfm3_eval protocol (DEPLOY4K + 8 notes/window, nj25 sample, Haiku tx judge).
# usage: scripts/bolt_lt_eval.sh TAG FILE.litertlm TOKENIZER_DIR   (waits for FILE)
set -uo pipefail
cd /home/luigi/meeting-summarizer; T=$1; F=$2; export TOKENIZER=$3; O=runs/lfm3; R=reports/lfm3.txt
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
mkdir -p $O/read $O/nj25 $O/judge $O/logs
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
until [ -f $F ]; do sleep 60; done
D=/media/big-disk-2/bolt/lt-models-$T; mkdir -p $D; ln -sf $F $D/model.litertlm; ln -sfn $D ~/.litert-lm/models/$T
~/.venvs/litertlm/bin/litert-lm serve --port 9479 > $O/logs/ltserve_$T.log 2>&1 & SP=$!
until curl -sf localhost:9479/v1/models >/dev/null; do sleep 5; kill -0 $SP 2>/dev/null || { log "$T litert serve died"; exit 1; }; done
python3 eval/litert_proxy.py --upstream http://127.0.0.1:9479 --port 9483 --tokenizer $TOKENIZER > $O/logs/ltproxy_$T.log 2>&1 & PX=$!
until curl -sf localhost:9483/v1/models >/dev/null; do sleep 3; kill -0 $PX || exit 1; done
log "$T litert up"
DEPLOY4K="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 --restart-journal-tokens 1200 --ctx 4096 --notes-per-window 8"
for S in "q12 data/split_rt_quick12.json data/v2/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts" \
         "msdev data/split_msdev.json data/moneyshow/transcripts"; do read P SPL TR <<< "$S"
  python3 eval/realtime_agent.py --url http://127.0.0.1:9483/v1 --model "$T,cpu,4096" --parallel ${PARALLEL:-4} --split $SPL --transcripts $TR \
    --phone-pp 34.6 --phone-tg 7.0 --out $O/read/$P-$T $DEPLOY4K > $O/logs/read_$P-$T.log 2>&1
  log "$T read $P: $(ls $O/read/$P-$T/*.json 2>/dev/null | wc -l) sessions"
done
kill $PX $SP; wait $SP 2>/dev/null; log "$T litert down"
sed -n '/^python3 - \$T <<.Q.$/,$p' scripts/lfm3_eval.sh > $O/logs/post_$T.sh
T=$T O=$O R=$R bash -c "set -- $T; $(declare -f log); $(cat $O/logs/post_$T.sh)"
