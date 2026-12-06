#!/usr/bin/env python3
"""2026-11-16 S2: rows for the listwise self-verifier.
Each row = one part: the exact generation prompt (DUMP_PROMPT_DIR), Bolt's own output (plan + prose), then a verification turn
listing the q38-judged sentences in order; target per sentence 否 if q38 said contradicted, else 是.
usage: sv_build.py OUT.jsonl RUN_DIR:JUDGE_JSON:PROMPT_DIR [...]
Pool judge rows are per part (id = part sid); dev judge rows are per meeting (id = meeting) -> sentences mapped to parts by text.
"""
import json, os, re, sys, collections

VERIFY = ("逐句檢查你上面寫的摘要：每一句的內容（是誰說的、對象、數字、結果）是否完全符合逐字稿？\n\n{lst}\n\n"
          "每句輸出一行「編號 是」或「編號 否」，不要其他文字。")


def build(run, judge, pdir):
    rows = [r for r in json.load(open(judge))["rows"] if r["verdict"] in ("supported", "contradicted", "unsupported")]
    by = collections.defaultdict(list)
    for r in rows: by[r["id"]].append(r)
    out = []
    for f in sorted(os.listdir(run)):
        if not f.endswith(".json"): continue
        sid = f[:-5]; pf = os.path.join(pdir, sid + ".txt")
        if not os.path.exists(pf): continue
        o = json.load(open(os.path.join(run, f))); prose = o.get("prose") or ""
        if not prose: continue
        meet = re.sub(r"__p\d+$", "", sid)
        cand = by.get(sid) or [r for r in by.get(meet, []) if r["sentence"].strip() and r["sentence"].strip() in prose]
        if not cand: continue
        if sid not in by:   # dev: keep prose order, drop duplicates
            seen = set(); cand = sorted([r for r in cand if not (r["sentence"] in seen or seen.add(r["sentence"]))], key=lambda r: prose.find(r["sentence"].strip()))
        asst = (o["plan"] + "\n\n" + prose) if o.get("plan") else prose
        out.append({"session": meet, "part": sid, "prompt": open(pf).read(), "assistant": asst,
                    "sentences": [r["sentence"].strip() for r in cand], "labels": [r["verdict"] for r in cand]})
    return out


def verify_msg(sents):
    return VERIFY.format(lst="\n".join(f"{i+1}. {s}" for i, s in enumerate(sents)))


if __name__ == "__main__":
    n = 0
    with open(sys.argv[1], "w") as f:
        for spec in sys.argv[2:]:
            run, judge, pdir = spec.split(":")
            for r in build(run, judge, pdir):
                f.write(json.dumps(r, ensure_ascii=False) + "\n"); n += 1
            print(spec, "parts so far", n, file=sys.stderr)
