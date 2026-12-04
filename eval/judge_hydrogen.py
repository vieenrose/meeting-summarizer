"""2026-11-28 Hydrogen judge: Gemini 4 Hydrogen (medium effort) via Sloth's agy bridge replaces the q38 first pass AND the Opus
recheck (user 2026-11-28). One call per meeting: the WHOLE transcript and every judged unit of that meeting (units = those of the
q38 report given as input, so unit splitting stays judge_prose_tx.sentences with JUDGE_SPLIT_SEMI/CITE).
Verdicts: supported / minor / contradicted / unsupported; minor -> supported in `verdict` (rule of reports/v5_contr_cite_adj),
the raw verdict kept in `raw_verdict`. Output has the judge_prose_tx shape, so eval/arm_boot.py reads it (CONTR=reports/v5_contr_hydro).
Calibration vs Opus gold: kappa ~0.71 (memory gemini-agy-bridge).
usage: judge_hydrogen.py SET REPORT.json [REPORT.json ...] [--out-dir reports/v5_contr_hydro] [--workers 3]
A cache (OUT_DIR/cache.jsonl, key set|id|sentence) reuses verdicts of identical units across arms and makes runs resumable."""
import argparse, json, os, re, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
TR = {"msdev": "data/moneyshow/transcripts", "q12": "data/v2/transcripts", "ali20": "data/alimeeting/transcripts",
      "dpivod": "data/v2/transcripts", "dpali": "data/alimeeting/transcripts", "dpa4": "data/aishell4/transcripts"}
TR.update({f"n32k_{d}": f"data/v5/n32k/{d}/transcripts" for d in ("moneyshow", "alimeeting", "aishell4", "ivod")})  # 2026-11-28 best-of-N train parts
URL = "http://127.0.0.1:18789/v1/chat/completions"
MODEL = os.environ.get("HYDRO_MODEL", "gemini-4-hydrogen-medium")
V4 = ("supported", "minor", "contradicted", "unsupported")
PROMPT = """你是會議紀要的事實查核員。下面是一場會議的完整逐字稿，以及根據它寫的紀要中的句子。請逐句對照完整逐字稿判斷。

逐字稿是語音辨識（ASR）結果，會有同音字、錯字；說話者只標 S1、S2……，名字要從主持人的介紹與上下文推斷（主持人常說「有請某某」「某某要上場了」）。句中的 [時間] 是紀要引用的位置，可能不準，請在整份逐字稿中找依據。

判定原則：
- supported：內容有依據。以下都算有依據：忠於 ASR 字面的內容（即使 ASR 本身是錯字）；把 ASR 同音錯字寫回正確用語；與介紹一致的說話者名字；內容正確但時間標記不準；合理的概括或改寫。
- minor：大致正確，但有輕微失真（漏掉不改變結論的條件、數字範圍略寬、語氣略強）。
- contradicted：與逐字稿相矛盾：主詞或數字配錯（張冠李戴）、把條件或可能寫成確定、改變意思的誇大、講者沒說的建議或結論、把過去寫成未來、自相矛盾。
- unsupported：沒有矛盾，但具體事實在整份逐字稿中都找不到。

## 完整逐字稿
{tx}

## 待查核句子（編號｜句子）
{items}

只輸出一個 JSON 陣列，每句一個物件，順序與編號相同：
[{{"n": 編號, "verdict": "supported|minor|contradicted|unsupported", "anchor_ok": true或false, "why": "簡短理由，引用逐字稿原話與時間"}}]"""
LOCK = threading.Lock()
CHUNK = int(os.environ.get("HYDRO_CHUNK", 70))


BACKEND = os.environ.get("HYDRO_BACKEND", "agy")   # agy (local agy CLI, eval/agy_local.py) | bridge; default agy since 2026-11-28 (user stopped the Dell bridge)


def call(prompt, key):
    if BACKEND == "agy":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import agy_local
        for i in range(4):
            try:
                return agy_local.call(prompt, MODEL)[0]
            except Exception as e:  # noqa: BLE001
                print(f"  agy error {type(e).__name__}: {str(e)[:160]} (try {i + 1})", file=sys.stderr, flush=True)
                time.sleep(20 * (i + 1))
        return ""
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                       "max_tokens": 16000}).encode()
    for i in range(5):
        try:
            req = urllib.request.Request(URL, body, {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=900) as r:
                return json.loads(r.read())["choices"][0]["message"]["content"] or ""
        except Exception as e:  # bridge drops (RemoteDisconnected), timeouts, 5xx
            print(f"  bridge error {type(e).__name__}: {str(e)[:120]} (try {i + 1})", file=sys.stderr, flush=True)
            time.sleep(30 * (i + 1))
    return ""


TS = re.compile(r"\[(?:(\d+):)?(\d{1,2}):(\d{2})\]")
MAXB = int(os.environ.get("HYDRO_MAXB", 180000))   # 2026-11-28: the agy bridge silently cuts messages past ~191.5 KB UTF-8
WIN = 900                                             # window margin (s) around the cited times


def secs(m):
    return int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + int(m.group(3))


def chunks(units, tx):
    """[(unit indices, transcript text)]. Full transcript in chunks of CHUNK when the prompt fits under MAXB; otherwise
    units are sorted by their first cited time and grouped so that each group's transcript window (first cited time
    - WIN .. last + WIN) fits. Units with no time go with the previous unit. The window is marked as an excerpt."""
    if len(PROMPT.format(tx=tx, items="").encode()) + 150 * CHUNK <= MAXB:
        return [(list(range(c, min(c + CHUNK, len(units)))), tx) for c in range(0, len(units), CHUNK)]
    lines = [(secs(m), l) if (m := TS.match(l)) else (None, l) for l in tx.splitlines()]
    t, last = [], 0
    for u in units:
        m = TS.search(u); last = secs(m) if m else last; t.append(last)
    order = sorted(range(len(units)), key=lambda i: t[i])

    def excerpt(a, b):
        out, cur = [], None
        for s, l in lines:
            cur = s if s is not None else cur
            if cur is not None and a - WIN <= cur <= b + WIN:
                out.append(l)
        hdr = f"（逐字稿過長，以下只是 {a // 60} 分前後到 {b // 60} 分前後的節錄，前後各多給 {WIN // 60} 分鐘；節錄外的內容未提供，找不到依據時不要因此判 contradicted。）\n"
        return hdr + "\n".join(out)

    res, grp = [], []
    for i in order:
        g = grp + [i]
        if grp and (len(g) > CHUNK or len(PROMPT.format(tx=excerpt(t[g[0]], t[g[-1]]), items="").encode()) + 150 * len(g) > MAXB):
            res.append((grp, excerpt(t[grp[0]], t[grp[-1]]))); g = [i]
        grp = g
    if grp:
        res.append((grp, excerpt(t[grp[0]], t[grp[-1]])))
    return res


def judge(units, tx, key):
    """units: list of sentences -> {index: verdict dict}. Units go in chunks of CHUNK per call (same full transcript):
    2026-11-28 a single call with 239-355 units returned no parsable JSON (ivod_16555, ivod_17515). Units missing from a
    reply are asked again (up to 2 more calls per chunk). Transcripts too long for the bridge are windowed (chunks())."""
    got = {}
    for idx, txc in chunks(units, tx):
        todo = list(idx)
        for _ in range(3):
            if not todo:
                break
            items = "\n".join(f"{j + 1}｜{units[i]}" for j, i in enumerate(todo))
            txt = call(PROMPT.format(tx=txc, items=items), key)
            m = re.search(r"\[\s*\{.*\}\s*\]", txt, re.S)
            try:
                V = {int(v["n"]): v for v in json.loads(m.group(0))}
            except Exception:
                V = {}
            for j, i in enumerate(todo):
                v = V.get(j + 1)
                if v and v.get("verdict") in V4:
                    got[i] = v
            todo = [i for i in todo if i not in got]
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set"); ap.add_argument("reports", nargs="+")
    ap.add_argument("--out-dir", default="reports/v5_contr_hydroL" if BACKEND == "agy" else "reports/v5_contr_hydro"); ap.add_argument("--workers", type=int, default=3)  # agy verdicts never mixed with bridge ones
    ap.add_argument("--split", help="meeting split (heldout list) when a positional arg is a candidate dir")
    a = ap.parse_args()
    os.chdir(REPO); os.makedirs(a.out_dir, exist_ok=True)
    key = "" if BACKEND == "agy" else open(os.path.expanduser("~/.secrets/sloth_agy_bridge_key")).read().strip()
    cpath = os.path.join(a.out_dir, "cache.jsonl"); C = {}
    if os.path.exists(cpath):
        for l in open(cpath, encoding="utf-8"):
            x = json.loads(l); C[(x["set"], x["id"], x["sentence"])] = x
    cf = open(cpath, "a", encoding="utf-8")
    R = {}
    for rp in a.reports:
        if os.path.isdir(rp):  # candidate dir runs/student/X: units = judge_prose_tx.sentences (line-bounded, ； + citation cuts)
            os.environ["JUDGE_SPLIT_SEMI"] = os.environ["JUDGE_SPLIT_CITE"] = "1"
            sys.path.insert(0, os.path.join(REPO, "eval")); import judge_prose_tx as J
            J.SPLIT_SEMI = J.SPLIT_CITE = True
            rows = []
            for sid in json.load(open(a.split))["heldout"]:
                p = os.path.join(rp, sid + ".json")
                if os.path.exists(p):
                    rows += [{"id": sid, "sentence": s} for s in J.sentences(json.load(open(p, encoding="utf-8")).get("prose", ""), True)]
            R[os.path.join(os.path.dirname(rp), os.path.basename(rp.rstrip("/")) + ".json")] = {"candidate": rp, "rows": rows}
        else:
            R[rp] = json.load(open(rp, encoding="utf-8"))
    need = {}
    for rp, rep in R.items():
        for r in rep["rows"]:
            if (a.set, r["id"], r["sentence"]) not in C:
                need.setdefault(r["id"], [])
                if r["sentence"] not in need[r["id"]]:
                    need[r["id"]].append(r["sentence"])
    print(f"{a.set}: {len(need)} meetings, {sum(map(len, need.values()))} new units", flush=True)

    def one(mid):
        U = need[mid]; t = time.time()
        tx = open(f"{TR[a.set]}/{mid}.txt", encoding="utf-8").read()
        got = judge(U, tx, key)
        with LOCK:
            for i, s in enumerate(U):
                if i in got:
                    v = got[i]
                    x = dict(set=a.set, id=mid, sentence=s, raw_verdict=v["verdict"], anchor_ok=v.get("anchor_ok"), why=v.get("why"), model=MODEL)
                    C[(a.set, mid, s)] = x; cf.write(json.dumps(x, ensure_ascii=False) + "\n")
            cf.flush()
        print(f"  {mid} {len(got)}/{len(U)} {time.time() - t:.0f}s", flush=True)
    list(ThreadPoolExecutor(a.workers).map(one, list(need)))

    for rp, rep in R.items():
        rows = []
        for r in rep["rows"]:
            x = C.get((a.set, r["id"], r["sentence"]))
            if x is None:
                rows.append({"id": r["id"], "sentence": r["sentence"], "verdict": "unparsed", "q38": r.get("verdict")})
                continue
            v = "supported" if x["raw_verdict"] == "minor" else x["raw_verdict"]
            rows.append({"id": r["id"], "sentence": r["sentence"], "verdict": v, "raw_verdict": x["raw_verdict"],
                         "anchor_ok": x.get("anchor_ok"), "why": x.get("why"), "q38": r.get("verdict")})
        out = os.path.join(a.out_dir, os.path.basename(rp))
        json.dump({"candidate": rep.get("candidate"), "judge": MODEL, "rows": rows}, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        n = len(rows); c = {k: sum(r["verdict"] == k for r in rows) for k in ("supported", "contradicted", "unsupported", "unparsed")}
        print(f"{out}: units {n} contr {c['contradicted'] / max(1, n):.1%} unsup {c['unsupported'] / max(1, n):.1%} "
              f"unparsed {c['unparsed']} | per meeting {c['contradicted'] / max(1, len({r['id'] for r in rows})):.2f}", flush=True)


if __name__ == "__main__":
    main()
