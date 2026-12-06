#!/usr/bin/env bash
# 2026-11-06 does degrading synthetic transcripts raise s2k1 contradiction toward real (33-40 %)? Student on GPU0, Qwen3.8-27B judge on GPU1, same judge as the onpol_s2k1 baseline. Starts after pairs and Dory.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
BIN=$HOME/llama.cpp-lfm3/build-cuda/bin; R=reports/synth_degrade.txt; O=reports/synth_degrade; D=data/synth_degrade; SPL=data/split_degrade100.json; mkdir -p $O logs
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
until tail -n1 reports/lfm3_s2k_masked.txt | grep -qE 'S2KM PAIRS DONE|failed' && tail -n1 reports/dory_eval.txt | grep -q 'DORY DONE' && tail -n1 reports/spark_eval.txt | grep -q 'SPARK DONE'; do sleep 60; done
tail -n1 reports/lfm3_s2k_masked.txt | grep -q 'S2KM PAIRS DONE' || { log "pairs chain failed, not starting"; exit 1; }
python3 -c "import json,random;a=sorted(json.load(open('data/split_s2kmask_1.json'))['heldout']);random.Random(0).shuffle(a);json.dump({'heldout':sorted(a[:100])},open('$SPL','w'))"
~/.venvs/pinyin/bin/python distill/degrade_synth.py data/synth_train/tx_all $SPL $D >> $R 2>&1 || { log "degrade failed"; exit 1; }
CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m runs/lfm3/s2k1-Q4_0.gguf --jinja -ngl 99 -c 196608 -fa on -ctk q4_0 -ctv q4_0 --parallel 2 --port 8720 > logs/synth_degrade_gen.log 2>&1 & G=$!
CUDA_VISIBLE_DEVICES=1 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8721 --max-context 8192 --kv-capacity auto --max-concurrency 8 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/synth_degrade_q38.log 2>&1 & Q=$!
until curl -sf localhost:8720/v1/models >/dev/null && curl -sf localhost:8721/v1/models >/dev/null; do sleep 5; kill -0 $G 2>/dev/null && kill -0 $Q 2>/dev/null || { log "server died"; kill $G $Q 2>/dev/null; exit 1; }; done
log start
for A in all asr frag diar; do
  python3 eval/onepass_summary.py --url http://127.0.0.1:8720/v1 --model lfm3 --prose500f --max-tokens 1000 --parallel 2 --seed 1 --split $SPL --transcripts $D/$A --out runs/student/degr-$A > logs/synth_degrade_$A.out 2>&1
  python3 eval/judge_prose_tx.py --candidate runs/student/degr-$A --judge-url http://127.0.0.1:8721/v1 --judge-model q38 --parallel 8 --retrieve-uncited --split $SPL --transcripts $D/$A --out $O/tx_$A.json 2>&1 | tail -n 1 | sed "s/^/$A /" >> $R
done
kill $G $Q
python3 - >> $R <<'E'
import json
ids=set(json.load(open("data/split_degrade100.json"))["heldout"])
V=[r for r in json.load(open("reports/onpol_s2k1/tx_syn1-s1.json"))["rows"] if r["id"] in ids and r["verdict"] in("supported","contradicted","unsupported")]
print(f"clean baseline, same 100 sessions: contradicted {sum(r['verdict']=='contradicted' for r in V)/len(V):.3f} ({len(V)} sentences)")
E
log "DEGRADE DONE"
