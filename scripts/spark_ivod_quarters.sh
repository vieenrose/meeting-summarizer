#!/usr/bin/env bash
# 2026-11-10 issue #1 RD targets, IVOD hole: dpo2 samples on 3 h IVOD sessions cover the first hour only (supported sentences
# per quarter, median 68.5/2/0/2; rdt2 kept 1/100 sessions). Training-data generation only (the shipped model stays one-pass):
# dpo2 summarises each quarter of the transcript (original timestamps), q38 judges, rows merge with the dpo3s pool as prefix ivu,
# then rd_regroup + the two judge filters as in spark_rd_targets.sh. Waits for dpo5a to free GPU0.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
W=/media/big-disk-2/spark; BIN=$HOME/llama.cpp-lfm3/build-cuda/bin; QD=data/ivod_q; TR=data/v2/transcripts; K=2
until grep -q "${WAIT_TAG:-dpo5b} DONE" reports/spark_dpo5.txt 2>/dev/null && ! pgrep -f "[d]po_masked.py" >/dev/null && ! pgrep -f "[l]lama-server.*port 8793" >/dev/null; do sleep 60; done
python3 - <<'PY'
import json, os, re
TS = re.compile(r"^\[(\d+(?::\d+)+)\]"); sec = lambda t: sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(":"))))
os.makedirs("data/ivod_q", exist_ok=True); ids = []
for sid in json.load(open("data/split_rft_ivod.json"))["heldout"]:
    L = open(f"data/v2/transcripts/{sid}.txt", encoding="utf-8").read().splitlines(); t = [sec(m.group(1)) if (m := TS.match(l)) else None for l in L]
    v = [x for x in t if x is not None]; t0, sp = min(v), max(1, max(v) - min(v) + 1); q = 0; parts = [[], [], [], []]
    for l, x in zip(L, t):
        if x is not None: q = max(0, min(3, (x - t0) * 4 // sp))
        parts[q].append(l)
    for i, p in enumerate(parts):
        open(f"data/ivod_q/{sid}__q{i}.txt", "w", encoding="utf-8").write("\n".join(p) + "\n"); ids.append(f"{sid}__q{i}")
json.dump({"heldout": ids}, open("data/split_ivod_q.json", "w"))
print(len(ids), "quarter transcripts")
PY
CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m $W/spark-dpo2.gguf --jinja -ngl 999 -c 131072 --parallel 4 --no-context-shift --reasoning off --port 8794 > logs/ivq/srv.log 2>&1 & G=$!
until curl -sf localhost:8794/v1/models >/dev/null; do sleep 3; kill -0 $G 2>/dev/null || { echo "server died"; exit 1; }; done
for k in $(seq 0 $((K - 1))); do C=ivq-ivod-s$k
  python3 eval/onepass_summary.py --url http://127.0.0.1:8794/v1 --model spark --prose500f --len-range "500 至 700" --max-tokens 1500 --parallel 4 --temperature 0.7 --seed $((k + 31)) --split data/split_ivod_q.json --transcripts $QD --out runs/student/${C}raw > logs/ivq/$C.out 2>&1
  python3 eval/trim_summary.py runs/student/${C}raw runs/student/$C --strip
done; kill $G; wait $G 2>/dev/null
for k in $(seq 0 $((K - 1))); do C=ivq-ivod-s$k
  python3 eval/judge_prose_tx.py --candidate runs/student/$C --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 8 --retrieve-uncited --split data/split_ivod_q.json --transcripts $QD --out reports/spark/$C.json 2>&1 | tail -n 1
done
python3 - <<PY
import json, glob
n = 0
for k in range(8):   # ivu = dpo3s samples 0-7, then each quarter sample k becomes sample 8+k with the session id restored
    json.dump(json.load(open(f"reports/spark/dpo3s-ivod-s{k}.json")), open(f"reports/spark/ivu-ivod-s{k}.json", "w"))
for k in range($K):
    d = json.load(open(f"reports/spark/ivq-ivod-s{k}.json"))
    for r in d["rows"]: r["id"] = r["id"].split("__q")[0]; n += 1
    json.dump(d, open(f"reports/spark/ivu-ivod-s{8 + k}.json", "w"))
print("quarter rows", n)
PY
T=rdt2; D=runs/student/$T-ivod; S=reports/spark/$T-ivod
python3 distill/rd_regroup.py --union --prefix ivu --k $((8 + K)) --out-prefix $T --specs ivod:$TR | grep -v REJECT
python3 -c "import json,os;json.dump({'heldout':[f[:-5] for f in os.listdir('$D')]},open('$S-split.json','w'))"
rm -rf $D-flat $D-clean $D-cf $D-c2; python3 eval/flatten_sections.py $D $D-flat
python3 eval/judge_prose_tx.py --candidate $D-flat --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --retrieve-uncited --split $S-split.json --transcripts $TR --out $S-q.json 2>&1 | tail -n 1
python3 distill/rd_filter.py $D $S-q.json $D-clean --max-drop 0.5 --transcripts $TR
python3 -c "import json,os;json.dump({'heldout':[f[:-5] for f in os.listdir('$D-clean')]},open('$S-csplit.json','w'))"
python3 eval/flatten_sections.py $D-clean $D-cf
python3 eval/judge_prose_tx.py --candidate $D-cf --judge-url haiku --judge-model haiku --parallel 4 --retrieve-uncited --split $S-csplit.json --transcripts $TR --out $S-h.json 2>&1 | tail -n 1
python3 distill/rd_filter.py $D-clean $S-h.json $D-c2 --max-drop 0.5
echo IVQ_DONE $(ls $D-c2 | wc -l)
