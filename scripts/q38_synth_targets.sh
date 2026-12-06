#!/usr/bin/env bash
# 2026-11-05 teacher prose500f, k=1 (T0.7, seed 1), on synthetic training meetings as they are generated. One NInfer per GPU. Rounds until generation is finished and nothing is pending.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
TX=data/synth_train/tx_all; OUT=runs/teacher/q38-p500f-synth-s1; mkdir -p $TX $OUT; R=reports/q38_synth_targets.txt
for g in 0 1; do CUDA_VISIBLE_DEVICES=$g ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port $((8650+g)) --max-context 98304 --kv-capacity auto --max-concurrency 2 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/q38_synth_srv$g.log 2>&1 & done
until curl -sf localhost:8650/v1/models >/dev/null && curl -sf localhost:8651/v1/models >/dev/null; do sleep 5; done
while :; do
  ln -sf $PWD/data/synth_train/*/transcripts/*.txt $TX/
  ended=0; grep -qE 'LOOP (DONE|BUDGET|STALLED)' logs/synth_loop.out && ended=1
  n=$(python3 - <<P
import glob,json,os
ids=[os.path.basename(f)[:-4] for f in glob.glob("$TX/*.txt")]
ids=[i for i in sorted(ids) if not glob.glob(f"$OUT/{i}*")]
for k in range(4): json.dump({"heldout":ids[k::4]},open(f"data/split_synth_pending{k}.json","w"))
print(len(ids))
P
)
  echo "$(date +%m-%d\ %H:%M) pending $n done $(ls $OUT | wc -l)" >> $R
  if [ "$n" -eq 0 ]; then [ $ended = 1 ] && break; sleep 600; continue; fi
  P=(); for k in 0 1 2 3; do python3 eval/onepass_summary.py --url http://127.0.0.1:$((8650+k%2))/v1 --model q38 --prose500f --max-tokens 1200 --temperature 0.7 --seed 1 --split data/split_synth_pending$k.json --transcripts $TX --out $OUT >> logs/q38_synth_gen.log 2>&1 & P+=($!); done
  wait "${P[@]}"
done
pkill -f 'port 865[01] '; echo "$(date +%m-%d\ %H:%M) SYNTH TARGETS DONE" >> $R
