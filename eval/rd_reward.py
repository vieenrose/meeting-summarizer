"""2026-11-13 Question-free reward of an RD summary (memory pool-pair-labels-noisy): time-bin coverage of its anchors, length band
(current rule RD_LEN_A/B), format rules F1-F7 of docs/rd-format-spec.md, and (if a contradiction report exists) coverage counted
on supported sentences only.
  features(prose, transcript, capped, contr_rows=None) -> dict
  gate mode: rd_reward.py gate SEEDS  -> for each pool domain, best-of-k by each reward vs mean of k: MCQ (d3), contradiction, length."""
import json, os, re, statistics as S, sys
CTS = re.compile(r"^\[(\d+(?::\d+)+)\]", re.M); CAN = re.compile(r"\[(\d+(?::\d+)+)\]")
sec = lambda t: sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(":"))))
BIN = int(os.environ.get("RW_BIN", 180))
POOL = {"alimeeting": "data/alimeeting/transcripts", "aishell4": "data/aishell4/transcripts", "moneyshow": "data/moneyshow/transcripts",
        "ivod": "data/v2/transcripts", "ivodL60k": "data/v2/transcripts_t60k"}


def target(ts):
    A, B = int(os.environ.get("RD_LEN_A", 800)), float(os.environ.get("RD_LEN_B", 500))
    return min(2200, round((A + B * (max(ts) - min(ts)) / 3600) / 100) * 100)


def valid(p):
    h = [l.strip() for l in p.splitlines() if l.strip().startswith("## ")]
    return len(h) >= 5 and h[-2:] == ["## 決定", "## 待辦"] and 3 <= len(h) - 2 <= 6 and not {"## 決定", "## 待辦"} & set(h[:-2])


def bins(anchors, t0, t1):
    n = max(1, -(-(t1 - t0) // BIN))
    return len({min(n - 1, max(0, (a - t0) // BIN)) for a in anchors}) / n


def features(p, tx, capped=False, contr=None):
    ts = [sec(t) for t in CTS.findall(tx)] or [0]; t0, t1, tset = min(ts), max(ts), set(ts)
    an = [sec(a) for a in CAN.findall(p)]; tgt = target(ts)
    b = [CAN.sub("", x).strip() for l in p.splitlines() if not l.strip().startswith("#") for x in re.split(r"(?<=[。！？])", l)]
    b = [x for x in b if len(x) > 4]
    f = dict(len=len(p), ratio=len(p) / tgt, valid=valid(p), capped=bool(capped), dup=1 - len(set(b)) / max(1, len(b)),
             junk=bool(re.search(r"<\||tool_call", p)), bad_anchor=sum(a not in tset for a in an) / max(1, len(an)),
             zero=sum(a == 0 for a in an) > 1, n_anchor=len(set(an)), cov=bins(an, t0, t1), sents=len(b))
    f["fmt_ok"] = f["valid"] and not f["capped"] and not f["junk"] and not f["zero"] and f["dup"] <= 0.1 and f["bad_anchor"] <= 0.1
    f["band"] = max(0.0, 1 - max(0.0, abs(f["ratio"] - 1) - 0.3) / 0.5)          # 1 inside +-30 %, 0 beyond +-80 %
    if contr is not None:
        ok = [r for r in contr if r["verdict"] == "supported"]; bad = [r for r in contr if r["verdict"] == "contradicted"]
        f["contr"] = len(bad) / max(1, len(contr)); f["n_contr"] = len(bad)
        f["cov_sup"] = bins([sec(a) for r in ok for a in CAN.findall(r["sentence"])], t0, t1)
        f["cov_bad"] = bins([sec(a) for r in bad for a in CAN.findall(r["sentence"])], t0, t1) if bad else 0.0
    return f


REWARDS = {
    "cov": lambda f: f["cov"],
    "cov*band": lambda f: f["cov"] * f["band"] * f["fmt_ok"],
    "cov-contr": lambda f: (f["cov"] - f["contr"]) * f["band"] * f["fmt_ok"],
    "cov_sup": lambda f: f["cov_sup"] * f["band"] * f["fmt_ok"],
    "cov_sup-bad": lambda f: (f["cov_sup"] - f["cov_bad"]) * f["band"] * f["fmt_ok"],
    "len": lambda f: f["len"],
}


def load(seeds):
    """{dom: {meeting: [dict(seed, f, mcq)]}} from the pool."""
    out = {}
    for dom, tr in POOL.items():
        for s in seeds:
            tag = f"pool-bolt4gbt5s{s}-{dom}"; d3 = f"reports/pool_d3/{tag}.json"; pc = f"reports/pool_contr/{tag}.json"
            if not (os.path.exists(d3) and os.path.exists(pc)):
                continue
            mc = {}
            for r in json.load(open(d3))["items"]:
                v = [x for x, t in zip(r["v"], r["trap"]) if not t]; mc[r["id"]] = sum(x == 1 for x in v) / max(1, len(v))
            cr = {}
            for r in json.load(open(pc))["rows"]:
                cr.setdefault(r["id"], []).append(r)
            for fn in os.listdir("runs/student/" + tag):
                i = fn[:-5]
                if i not in mc or i not in cr:
                    continue
                j = json.load(open(f"runs/student/{tag}/{fn}", encoding="utf-8")); p = j.get("prose_sectioned") or j.get("prose") or ""
                f = features(p, open(f"{tr}/{i}.txt", encoding="utf-8").read(), (j.get("usage") or {}).get("completion_tokens", 0) >= 2990, cr[i])
                out.setdefault(dom, {}).setdefault(i, []).append(dict(seed=s, f=f, mcq=mc[i]))
    return out


if __name__ == "__main__" and sys.argv[1] == "gate":
    seeds = [int(x) for x in sys.argv[2].split(",")]; D = load(seeds)
    for dom, ms in D.items():
        ms = {i: v for i, v in ms.items() if len(v) == len(seeds)}
        m = lambda k: S.mean(S.mean(k(x) for x in v) for v in ms.values())
        print(f"{dom} n={len(ms)} k={len(seeds)} mean: mcq {m(lambda x: x['mcq']):.3f} contr {m(lambda x: x['f']['contr']):.3f} n_contr {m(lambda x: x['f']['n_contr']):.2f} "
              f"ratio {m(lambda x: x['f']['ratio']):.2f} cov {m(lambda x: x['f']['cov']):.2f} fmt_ok {m(lambda x: x['f']['fmt_ok']):.2f}")
        for name, R in REWARDS.items():
            w = [max(v, key=lambda x: R(x["f"])) for v in ms.values()]; g = lambda k: S.mean(k(x) for x in w)
            print(f"  best by {name:12s} mcq {g(lambda x: x['mcq']) - m(lambda x: x['mcq']):+.3f} contr {g(lambda x: x['f']['contr']) - m(lambda x: x['f']['contr']):+.3f} "
                  f"n_contr {g(lambda x: x['f']['n_contr']) - m(lambda x: x['f']['n_contr']):+.2f} ratio {g(lambda x: x['f']['ratio']):.2f} cov {g(lambda x: x['f']['cov']):.2f}")
