#!/usr/bin/env python3
"""2026-11-16 per-meeting bootstrap of one or more arms against a reference arm (from the independent audit, a3_metrics.py).
usage: REF=q38-s5-SET-e4bOPD SETS=msdev,q12,ali20 JUNK=author arm_boot.py ARM [ARM ...]
An arm is "tag-n32k" (seeds = reports/v5_contr/tag-n32k-{set}-s*.json, coverage reports/dev_d3/ same name) or a pattern with SET
(single run, e.g. q38-app-SET-e4bOPD; the coverage file drops the "q38-" prefix).
Bootstrap = meetings resampled inside each set (4000 draws for one set, 3000 for pooled); pooled = equal weight per set (set-avg)
and per sentence (micro). Metrics: contradicted rate, per session, per 1000 chars, per correct answer, unsupported, coverage.
"""
import sys

import json, glob, re, collections, random, os

REPO = "/home/luigi/meeting-summarizer"
CONTR = os.path.join("/home/luigi/meeting-summarizer", os.environ.get("CONTR", "reports/v5_contr"))   # reports/v5_contr_nt = titles not judged (scripts/v5_nt_rejudge.sh)
SETS = tuple(os.environ.get("SETS", "msdev,q12,ali20").split(","))
V3 = ("supported", "contradicted", "unsupported")
ANCH = re.compile(r"[\[［]\d+(?::\d+)+[\]］]")
MV = os.environ.get("REF", "q38-s5-SET-e4bOPD")
IDS = set(json.load(open(os.environ["IDS"]))) if os.environ.get("IDS") else None


def files(arm, d):
    if "SET" in arm:
        return sorted(glob.glob(f"{CONTR}/{arm.replace('SET', d)}.json"))
    return sorted(glob.glob(f"{CONTR}/{arm}-{d}-s*.json"))


def load(arm, d):
    """list of (seed_file, row) with row dicts; only the 3 judged verdicts kept unless raw=True."""
    out = []
    for f in files(arm, d):
        for r in json.load(open(f))["rows"]:
            out.append((os.path.basename(f), r))
    return out


# ---------- junk definitions ----------
def content(s):
    """sentence text without anchors and markup."""
    t = ANCH.sub("", s)
    t = re.sub(r"[\s_\*#\-\\。.,，、:：()（）<>/️‍「」\"'`~|=+]+", "", t)
    return t


def junk_author(s):
    t = re.sub(r"\[\d+:\d+(?::\d+)?\]", "", s); t = re.sub(r"[\s_\*#\-\\。.,，、:：()（）<>/️‍]+", "", t); t = re.sub(r"(決定|待辦|无|無|重點|摘要|時間錨點|錨點)", "", t)
    return len(t) < 4 or bool(re.search(r"錨點|摘要句數|修正：|重新檢查|依要求|【註|</h\d>", s))


def junk_loose(s):
    """only lines with no lexical content at all (pure markup / anchor words)."""
    t = content(s); t = re.sub(r"(時間錨點|錨點|無|无)", "", t)
    return len(re.findall(r"[一-鿿A-Za-z0-9]", t)) < 2


META = re.compile(r"錨點|摘要句數|修正[：:）)]|重新檢查|依要求|【註|（註|\(註|</?h\d>|</?[a-z]+>|字數|句數|符合要求|最終確認|調整為|以下是|根據逐字稿|逐字稿中(?:沒有|未)|無法(?:確定|判斷)|未提及|沒有提到|待補|略[。）)]|同上|\*\*\(|\(\*\*")


def junk_strict(s):
    """author's filter + meta-commentary markers + markdown-emphasis-only shells + <6 content chars."""
    t = content(s); t2 = re.sub(r"(決定|待辦|无|無|重點|摘要|時間錨點|錨點)", "", t)
    if len(t2) < 6:
        return True
    if META.search(s):
        return True
    # lines that are mostly markup: share of [_*#] in the anchor-free string
    raw = ANCH.sub("", s).strip()
    if raw and sum(ch in "_*#\\-" for ch in raw) / len(raw) > 0.3:
        return True
    return False


JUNKS = {"all": lambda s: False, "author": junk_author, "loose": junk_loose, "strict": junk_strict}


def counts(arm, d, junk):
    """per meeting: [contradicted, unsupported, judged, chars] summed over seeds; and number of seeds."""
    by = collections.defaultdict(lambda: [0, 0, 0, 0]); fs = files(arm, d)
    for f in fs:
        for r in json.load(open(f))["rows"]:
            if r["verdict"] in V3 and not junk(r["sentence"]):
                b = by[d + "/" + r["id"]]
                b[0] += r["verdict"] == "contradicted"; b[1] += r["verdict"] == "unsupported"; b[2] += 1
                b[3] += len(ANCH.sub("", r["sentence"]))
    return by, len(fs)


def rate(by, ids, k=0):
    return sum(by[i][k] for i in ids) / max(1, sum(by[i][2] for i in ids))


def strat_sample(ids, rng):
    G = collections.defaultdict(list)
    for i in ids:
        G[i.split("/")[0]].append(i)
    return [rng.choice(g) for g in G.values() for _ in g]


def boot_stat(stat, ids, n=4000, seed=1):
    """stat(list_of_ids) -> float; stratified by set; returns point, lo, hi, P(<0), sd."""
    rng = random.Random(seed); d = []
    for _ in range(n):
        d.append(stat(strat_sample(ids, rng)))
    d.sort(); m = sum(d) / n; sd = (sum((x - m) ** 2 for x in d) / (n - 1)) ** 0.5
    return stat(ids), d[int(.025 * n)], d[int(.975 * n)], sum(x < 0 for x in d) / n, sd


JF = JUNKS[os.environ.get("JUNK", "author")]

def cov_files(arm, d):
    if "SET" in arm: return sorted(glob.glob(f"{REPO}/reports/dev_d3/{arm.replace('q38-','').replace('SET', d)}.json"))
    return sorted(glob.glob(f"{REPO}/reports/dev_d3/{arm}-{d}-s?.json"))

def table(arm, d):
    """per meeting dict: c,u,n (non junk, summed over seeds), seeds, chars (sum over seeds), correct, questions (sum over seeds), cchars (content chars of non-junk rows)"""
    by, k = counts(arm, d, JF)
    T = {i: {"c": v[0], "u": v[1], "n": v[2], "cch": v[3], "k": k, "chars": 0, "ok": 0, "q": 0, "kc": 0} for i, v in by.items()}
    fs = cov_files(arm, d)
    for f in fs:
        for r in json.load(open(f))["rows"]:
            i = d + "/" + r["id"]
            if i not in T: T[i] = {"c": 0, "u": 0, "n": 0, "cch": 0, "k": k, "chars": 0, "ok": 0, "q": 0, "kc": 0}
            T[i]["chars"] += r.get("chars", 0); T[i]["ok"] += sum(1 for v, t in zip(r["v"], r["trap"]) if v == 1 and not t); T[i]["q"] += r["n"]
            T[i]["kc"] = len(fs)
    if IDS is not None: T = {i: v for i, v in T.items() if i.split("/", 1)[1] in IDS}   # IDS=file.json: list of meeting ids kept (sensitivity strata of the frozen test)
    return T

S = lambda T, ids, f: sum(T[i][f] for i in ids)
METRICS = {
 "rate%":    lambda T, ids: 100 * S(T, ids, "c") / max(1, S(T, ids, "n")),
 "c/sess":   lambda T, ids: sum(T[i]["c"] / T[i]["k"] for i in ids) / len(ids),
 "c/1000ch": lambda T, ids: 1000 * sum(T[i]["c"] / T[i]["k"] for i in ids) / max(1, sum(T[i]["chars"] / max(1, T[i]["kc"]) for i in ids)),
 "c/correct": lambda T, ids: sum(T[i]["c"] / T[i]["k"] for i in ids) / max(1e-9, sum(T[i]["ok"] / max(1, T[i]["kc"]) for i in ids)),
 "unsup%":   lambda T, ids: 100 * S(T, ids, "u") / max(1, S(T, ids, "n")),
 "cov":      lambda T, ids: S(T, ids, "ok") / max(1, S(T, ids, "q")),
 "ok/1000ch": lambda T, ids: 1000 * S(T, ids, "ok") / max(1, S(T, ids, "chars")),
 "chars":    lambda T, ids: sum(T[i]["chars"] / max(1, T[i]["kc"]) for i in ids) / len(ids),
 "sent/sess": lambda T, ids: sum(T[i]["n"] / T[i]["k"] for i in ids) / len(ids),
}
arms = sys.argv[1:] or ["pbq-n32k", "psent3n-n32k"]
MVT = {d: table(MV, d) for d in SETS}
print("ref", MV)
for m, f in METRICS.items():
    print(f"  {m:10s} " + " / ".join(f"{f(MVT[d], sorted(MVT[d])):.3g}" for d in SETS))
for arm in arms:
    AT = {d: table(arm, d) for d in SETS}
    print(arm)
    for m, f in METRICS.items():
        out = f"  {m:10s} " + " / ".join(f"{f(AT[d], sorted(AT[d])):.3g}" for d in SETS) + "  Δ vs ref:"
        for d in SETS:
            ids = sorted(set(AT[d]) & set(MVT[d]))
            x = boot_stat(lambda s: f(AT[d], s) - f(MVT[d], s), ids, n=3000)
            out += f" {d} {x[0]:+.3g} [{x[1]:+.3g},{x[2]:+.3g}] P{x[3]:.2f} |"
        # pooled = equal-weight mean over sets of the difference; and relative difference
        allA = {i: v for d in SETS for i, v in AT[d].items()}; allM = {i: v for d in SETS for i, v in MVT[d].items()}
        ids = sorted(set(allA) & set(allM))
        def setavg(s, rel=False):
            G = collections.defaultdict(list)
            for i in s: G[i.split("/")[0]].append(i)
            return sum((f(allA, g) - f(allM, g)) / ((f(allM, g) or 1e-9) if rel else 1) for g in G.values()) / len(G)
        x = boot_stat(setavg, ids, n=3000); xr = boot_stat(lambda s: setavg(s, True), ids, n=3000)
        xm = boot_stat(lambda s: f(allA, s) - f(allM, s), ids, n=3000)
        out += f"| set-avg {x[0]:+.3g} [{x[1]:+.3g},{x[2]:+.3g}] P(<0)={x[3]:.3f} rel {xr[0]:+.0%} [{xr[1]:+.0%},{xr[2]:+.0%}] | micro {xm[0]:+.3g} [{xm[1]:+.3g},{xm[2]:+.3g}] P={xm[3]:.3f}"
        print(out)
