#!/usr/bin/env bash
# 2026-11-05 judge teacher targets with local Qwen3.8-27B, no thinking (bake-off kappa 0.68), one server per GPU, C=8. Resumable by chunks of 100 sessions; rerun for sessions added later. Restarts target generation when done.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
OUT=reports/synth_train_judge; mkdir -p $OUT; C=runs/teacher/q38-p500f-synth-s1; TX=data/synth_train/tx_all
for g in 0 1; do CUDA_VISIBLE_DEVICES=$g ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port $((8660+g)) --max-context 8192 --kv-capacity auto --max-concurrency 8 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/q38_judge_srv$g.log 2>&1 & S[$g]=$!; done
until curl -sf localhost:8660/v1/models >/dev/null && curl -sf localhost:8661/v1/models >/dev/null; do sleep 5; done
python3 - <<P
import glob,json,os
done=set()
for f in glob.glob("$OUT/tx_*.json"): done|={r["id"] for r in json.load(open(f,encoding="utf-8"))["rows"]}
ids=sorted(os.path.basename(f)[:-5] for f in glob.glob("$C/*.json")); ids=[i for i in ids if i not in done]
for k in range(0,len(ids),100): json.dump({"heldout":ids[k:k+100]},open(f"$OUT/chunk_{ids[k]}.json","w"))
print(len(ids),"sessions to judge")
P
work() { for s in "$OUT"/chunk_*.json; do [ -e "$s" ] || continue; mv "$s" "$s.$1" 2>/dev/null || continue; b=$(basename $s .json)
  python3 eval/judge_prose_tx.py --candidate $C --judge-url http://127.0.0.1:$((8660+$1))/v1 --judge-model q38 --parallel 8 --retrieve-uncited --split "$s.$1" --transcripts $TX --out $OUT/tx_$b.json 2>&1 | tail -n 1 | cut -c1-200 >> logs/q38_synth_judge.log
  [ -e $OUT/tx_$b.json ] && rm "$s.$1"; done; }
work 0 & a=$!; work 1 & b=$!; wait $a $b
kill ${S[0]} ${S[1]}; wait ${S[0]} ${S[1]}
echo "$(date +%m-%d\ %H:%M) JUDGE PASS DONE" >> reports/q38_synth_targets.txt
setsid nohup bash scripts/q38_synth_targets.sh > logs/q38_synth_targets.out 2>&1 < /dev/null &
