#!/usr/bin/env python3
"""Plan v5: cut every meeting into parts of at most N tokens and re-bucket the whole-meeting assets by part.

v5_parts.py N OUT            # e.g. 24000 data/v5/n24k   (sub-4B) ; 12000 data/v5/n12k (sub-2B)
Per domain D writes under OUT/D/:
  transcripts/{sid}__p{i}.txt   part transcript (original timestamps kept), k = ceil(M/N) equal-token parts cut at speaker changes
  split.json                    {"heldout": [part ids]}        parts.json {part id: {sid, i, k, t0, t1, tokens}}
  ref/{pid}.json                {"prose","units"}: Opus units of the part that q38 judged supported (pool domains only)
  qa/{pid}.json                 questionnaire items whose timestamp falls in the part (slice re-numbered in thirds of the part)
Meetings with M <= N keep one part (pid = sid__p0). Truncated ivodL60k transcripts are used as they are.
"""
import collections, glob, json, math, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from summarizer.ingest import parse_line  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

N, OUT = int(sys.argv[1]), sys.argv[2]
tok = AutoTokenizer.from_pretrained("/home/luigi/models/bolt-bf16")
AN = re.compile(r"\[(\d+(?::\d+)+)\]")
sec = lambda s: sum(int(x) * 60 ** i for i, x in enumerate(reversed(s.split(":"))))
# domain: (split, transcripts, opus units, q38 verdicts, questionnaire)
DOM = {
    "alimeeting": ("data/split_rdb_alimeeting.json", "data/alimeeting/transcripts", "pool"),
    "aishell4": ("data/split_rdb_aishell4.json", "data/aishell4/transcripts", "pool"),
    "moneyshow": ("data/split_rdb_moneyshow.json", "data/moneyshow/transcripts", "pool"),
    "ivod": ("data/opus_ref/split_ivod76.json", "data/v2/transcripts", "pool"),
    "ivodL60k": ("data/split_rdb_ivodL60k.json", "data/v2/transcripts_t60k", "pool"),
    "ali20": ("data/split_ali20.json", "data/alimeeting/transcripts", "dev"),
    "msdev": ("data/split_msdev.json", "data/moneyshow/transcripts", "dev"),
    "q12": ("data/split_rt_quick12.json", "data/v2/transcripts", "dev"),
    "msdev3": ("data/v5cat/split_msdev3.json", "data/v5cat/transcripts", "dev"),   # 2026-11-13 3 msdev meetings concatenated (~55k), distill/v5_concat.py
    # 2026-11-16 dev meetings packed into > 64k-token transcripts (>= 3 parts of 32k), distill/v5_long.py
    "mslong": ("data/v5long/split_mslong.json", "data/v5long/transcripts", "dev"),
    "alilong": ("data/v5long/split_alilong.json", "data/v5long/transcripts", "dev"),
    "ivlong": ("data/v5long/split_ivlong.json", "data/v5long/transcripts", "dev"),
    # 2026-11-16 round 5 dev+ (scripts/v5_devplus.py): meetings never seen by Bolt, contradiction only (no questionnaire)
    "dpivod": ("data/v5dp/split_dpivod.json", "data/v2/transcripts", "dev"),
    "dpali": ("data/v5dp/split_dpali.json", "data/alimeeting/transcripts", "dev"),
    "dpa4": ("data/v5dp/split_dpa4.json", "data/aishell4/transcripts", "dev"),
    # 2026-11-16 FROZEN final test (data/v5test, scripts/v5_test_freeze.py): built once the final candidate was fixed by the user
    "tms": ("data/v5test/split_ms.json", "data/moneyshow/transcripts", "dev"),
    "tivod": ("data/v5test/split_ivod.json", "data/v2/transcripts", "dev"),
    "ta4": ("data/v5test/split_a4.json", "data/aishell4/transcripts", "dev"),
    "tali": ("data/v5test/split_ali.json", "data/alimeeting/transcripts", "dev"),
}
QA = {"ali20": os.environ.get("QA_ALI20", ""), "msdev": os.environ.get("QA_MSDEV", ""), "q12": os.environ.get("QA_Q12", ""), "msdev3": "data/v5cat/qa",
      "mslong": "data/v5long/qa", "alilong": "data/v5long/qa", "ivlong": "data/v5long/qa"}
if os.environ.get("V5_DOMS"): DOM = {k: v for k, v in DOM.items() if k in os.environ["V5_DOMS"].split(",")}

for dom, (sp, tr, kind) in DOM.items():
    o = os.path.join(OUT, dom); [os.makedirs(os.path.join(o, x), exist_ok=True) for x in ("transcripts", "ref", "qa")]
    ok = collections.defaultdict(set)
    if kind == "pool":
        for r in json.load(open(f"reports/opus_test/contr-unitsfull-{dom}.json"))["rows"]:
            if r["verdict"] == "supported": ok[r["id"]].add(r["sentence"])
    qdir = f"data/qa_salpool_mcq2/{dom}" if kind == "pool" else QA.get(dom, "")
    parts, st = {}, collections.Counter()
    for sid in json.load(open(sp))["heldout"]:
        p = os.path.join(tr, sid + ".txt")
        if not os.path.exists(p): continue
        raw = []
        for l in open(p, encoding="utf-8").read().splitlines():
            if not l.strip(): continue
            if len(l) > 1500:   # giant single-turn line: split at punctuation into ~1000-char lines with the same "[ts] Sx:" prefix
                m = re.match(r"(\[[\d:]+\]\s*\S+?[:：]\s*)(.*)", l); pre, body = (m.group(1), m.group(2)) if m else ("", l); buf = ""
                for seg in re.split(r"(?<=[，。！？,.!? ])", body):
                    if len(buf) + len(seg) > 1000 and buf: raw.append(pre + buf); buf = ""
                    while len(seg) > 1000: raw.append(pre + seg[:1000]); seg = seg[1000:]
                    buf += seg
                if buf: raw.append(pre + buf)
                st["giant_lines"] += 1
            else: raw.append(l)
        L = [parse_line(l) for l in raw]; n = [len(tok(l, add_special_tokens=False).input_ids) + 1 for l in raw]; M = sum(n)
        k = max(1, math.ceil(M / N)); cuts = [0]; acc = 0
        for i in range(len(raw)):
            acc += n[i]
            if len(cuts) < k and acc >= M * len(cuts) / k:
                j = i + 1; extra = 0   # move the cut forward to the next speaker change (at most 20 lines / 400 tokens)
                while j < min(len(raw), i + 20) and L[j].speaker == L[j - 1].speaker and extra + n[j] <= 400: extra += n[j]; j += 1
                cuts.append(min(j, len(raw)))
        cuts.append(len(raw)); cuts = sorted(set(cuts)); k = len(cuts) - 1
        bounds = [(L[cuts[i]].start_s, L[cuts[i + 1]].start_s if cuts[i + 1] < len(raw) else float("inf")) for i in range(k)]
        where = lambda t: next((i for i, (a, b) in enumerate(bounds) if a <= t < b), 0 if t < bounds[0][0] else k - 1)
        U = collections.defaultdict(list)
        f = f"runs/student/opus55full-pool-{dom}-units/{sid}.json"
        if kind == "pool" and os.path.exists(f):
            for u in json.load(open(f, encoding="utf-8"))["units"]:
                x = AN.findall(u)
                if x and u in ok[sid]: U[where(sec(x[-1]))].append(u)
                st["units"] += 1; st["units_kept"] += bool(x and u in ok[sid])
        Q = collections.defaultdict(list); qd = None
        if qdir and os.path.exists(f"{qdir}/{sid}.json"):
            qd = json.load(open(f"{qdir}/{sid}.json", encoding="utf-8"))
            for q in qd["questions"]:
                if q.get("ts"): Q[where(sec(q["ts"]))].append(q)
                else: st["q_no_ts"] += 1
        for i in range(k):
            pid = f"{sid}__p{i}"; t0, t1 = bounds[i]; nt = sum(n[cuts[i]:cuts[i + 1]])
            open(os.path.join(o, "transcripts", pid + ".txt"), "w", encoding="utf-8").write("\n".join(raw[cuts[i]:cuts[i + 1]]) + "\n")
            parts[pid] = {"sid": sid, "i": i, "k": k, "t0": t0, "t1": None if t1 == float("inf") else t1, "tokens": nt}
            if kind == "pool":
                json.dump({"prose": "".join(U[i]), "units": U[i]}, open(os.path.join(o, "ref", pid + ".json"), "w", encoding="utf-8"), ensure_ascii=False)
            if qd is not None:
                end = L[cuts[i + 1] - 1].start_s; qs = []
                for q in Q[i]:
                    q = dict(q); q["slice_meeting"] = q.get("slice"); q["slice"] = min(2, int(3 * (sec(q["ts"]) - t0) / max(1, end - t0 + 1))); qs.append(q)
                json.dump({"id": pid, "slices": 3, "questions": qs}, open(os.path.join(o, "qa", pid + ".json"), "w", encoding="utf-8"), ensure_ascii=False)
                st["q"] += len(qs); st["parts_q0"] += not qs
            st["parts"] += 1; st["tok_max"] = max(st["tok_max"], nt); st["ref0"] += kind == "pool" and not U[i]
        st["meetings"] += 1; st["multi"] += k > 1
    json.dump({"heldout": sorted(parts)}, open(os.path.join(o, "split.json"), "w")); json.dump(parts, open(os.path.join(o, "parts.json"), "w"), indent=0)
    print(dom, dict(st), flush=True)
