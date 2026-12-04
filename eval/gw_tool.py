#!/usr/bin/env python3
"""2026-12-01 Gemini Web judge helper (verdicts go to reports/v5_contr_hydroW, never mixed with agy's hydroL).
pack   SET REPORT.json MEETING_ID OUTDIR   -> OUTDIR/<MEETING_ID>__cN.txt (exact judge_hydrogen PROMPT) + .units.json
ingest SET MEETING_ID CHUNK_IDX REPLY.txt UNITS.json -> appends verdicts to reports/v5_contr_hydroW/cache.jsonl, prints missing units"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judge_hydrogen as H
os.chdir(H.REPO)
W = "reports/v5_contr_hydroW"; MODEL = "gemini-web-4-hydrogen"

def pack(st, rep, mid, out):
    rows = [r["sentence"] for r in json.load(open(rep, encoding="utf-8"))["rows"] if r["id"] == mid]
    units = list(dict.fromkeys(rows))
    tx = open(f"{H.TR[st]}/{mid}.txt", encoding="utf-8").read()
    os.makedirs(out, exist_ok=True)
    for k, (idx, txc) in enumerate(H.chunks(units, tx)):
        items = "\n".join(f"{j + 1}｜{units[i]}" for j, i in enumerate(idx))
        open(f"{out}/{mid}__c{k}.txt", "w", encoding="utf-8").write(H.PROMPT.format(tx=txc, items=items))
        json.dump([units[i] for i in idx], open(f"{out}/{mid}__c{k}.units.json", "w", encoding="utf-8"), ensure_ascii=False)
        print(f"{mid}__c{k}: {len(idx)} units, {len(H.PROMPT.format(tx=txc, items=items))} chars")

def ingest(st, mid, k, reply, ujson):
    U = json.load(open(ujson, encoding="utf-8")); txt = open(reply, encoding="utf-8").read()
    m = re.search(r"\[\s*\{.*\}\s*\]", txt, re.S)
    V = {int(v["n"]): v for v in json.loads(m.group(0))}
    os.makedirs(W, exist_ok=True); miss = []
    with open(f"{W}/cache.jsonl", "a", encoding="utf-8") as f:
        for j, s in enumerate(U):
            v = V.get(j + 1)
            if v and v.get("verdict") in H.V4:
                f.write(json.dumps(dict(set=st, id=mid, sentence=s, raw_verdict=v["verdict"], anchor_ok=v.get("anchor_ok"), why=v.get("why"), model=MODEL), ensure_ascii=False) + "\n")
            else: miss.append(j + 1)
    print(f"{mid}__c{k}: {len(U) - len(miss)}/{len(U)} ingested; missing {miss}")

if __name__ == "__main__":
    c = sys.argv[1]
    pack(*sys.argv[2:6]) if c == "pack" else ingest(*sys.argv[2:7])
