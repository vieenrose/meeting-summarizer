"""2026-11-13 v5 step 4 PER-PART copy of repair_targets.py (build mode only is adapted):
  python3 distill/repair_parts.py build DOM 1,2,3,4 rp32 --pairs data/v5/pairs_repair32.jsonl
reads runs/v5parts/pool32-DOM-sS, reports/v5_contr/pool32-DOM-sS.json, data/v5/n32k/DOM/{transcripts,ref,budget_800.json}; ref units are already judge-supported.

Original doc: 2026-11-13 Repaired targets and reward pairs for Bolt (memory pool-pair-labels-noisy; user: implement the data improvements).
No question is used anywhere, so the MCQ stays a held-out check.

  units REF_DIR OUT_DIR
      Teacher reference (e.g. Opus 5.5 low RD summary) -> one-anchor units "clause [m:ss]。" (format rule F3), prose = units.
      Judge OUT_DIR with eval/judge_prose_tx.py; only units judged 'supported' are used for repair.
  build DOM SEEDS OUT_TAG --ref-units DIR --ref-contr JSON [--pairs OUT.jsonl]
      For each Bolt pool sample (runs/student/pool-bolt4gbt5s{S}-{DOM}) with a contradiction report:
        1. remove sentences judged contradicted / unsupported, repeated sentences, junk;
        2. add supported teacher units for the 3-min bins left uncovered (one per bin, time order), then for the thinnest bins,
           until the original length is reached (same length +-5 %, clipped to the target band);
        3. place each unit in the topic section whose anchors are nearest in time; rebuild the plan line.
      Writes runs/student/{OUT_TAG}s{S}-{DOM}/ID.json and, with --pairs, DPO rows "repaired > original"
      (kept only when coverage of verified sentences gains >= --margin and the length ratio differs by <= 0.1).
  pool SEEDS OUT.jsonl
      Reviewer's pair rule on raw pool samples: both format-ok and in band, cov_sup margin >= --margin, length ratio within 0.1,
      winner n_contr <= loser; at most --per-meeting pairs, each sample used once."""
import argparse, glob, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["units", "build", "pool"]); ap.add_argument("args", nargs="+")
ap.add_argument("--ref-units"); ap.add_argument("--ref-contr"); ap.add_argument("--pairs"); ap.add_argument("--margin", type=float, default=0.1)
ap.add_argument("--per-meeting", type=int, default=2); ap.add_argument("--tag", default="pool-bolt4gbt5s"); ap.add_argument("--keep-unsupported", action="store_true"); ap.add_argument("--removal-only", action="store_true")
a = ap.parse_args()
os.environ.update(RD_SENT_CHARS="36", RD_LEN_A="800", RD_LEN_B="500")
_argv = sys.argv; sys.argv = ["rd_reward", "import"]; sys.path.insert(0, os.path.join(HERE, "../eval")); import rd_reward as R; sys.argv = _argv
src = open(os.path.join(HERE, "../eval/onepass_summary.py"), encoding="utf-8").read(); ns = {}; exec(src[:src.index("\nap = argparse.ArgumentParser()")], ns)
AN = re.compile(r"\[(\d+(?::\d+)+)\]"); sec = R.sec; norm = lambda s: re.sub(r"\s|。", "", s)
ITEMS = ("決定", "待辦")


def units(text):
    """Topic-section text -> ['clause [a]。', ...]: split after each anchor; a clause keeps only its last anchor."""
    out = []
    for l in text.splitlines():
        l = l.strip()
        if not l or l.startswith("#") or l.startswith("-"):
            continue
        for m in re.finditer(r"(.*?)(\[\d+(?::\d+)+\])\s*[，,；;。！？]?", l):
            c = AN.sub("", m.group(1)).strip(" ，,；;。")
            c = re.sub(r"^(並且|並|而且|而|且|但是|但|不過|同時|另外|此外|也)(?=[^，]{6,})", "", c) if out else c
            if len(c) >= 8:
                out.append(f"{c} {m.group(2)}。")
    return out


def parse(p):
    """-> [(title, [sentence, ...])] ; sentences of topic sections end with 。, items keep their '- ' form."""
    S = []
    for blk in re.split(r"^## ", p, flags=re.M)[1:]:
        ls = blk.splitlines(); t = ls[0].strip(); body = [x.strip() for x in ls[1:] if x.strip()]
        if t in ITEMS:
            S.append((t, body))
        else:
            S.append((t, [x.strip() for l in body for x in re.split(r"(?<=[。！？])", l) if len(x.strip()) > 4]))
    return S


def render(S):
    return "\n\n".join("## " + t + "\n" + ("\n".join(b) if t in ITEMS else "".join(b)) for t, b in S)


def t_of(s):
    x = AN.findall(s); return sec(x[-1]) if x else None


if a.mode == "units":
    src_dir, dst = a.args; os.makedirs(dst, exist_ok=True); n = 0
    for f in glob.glob(src_dir + "/*.json"):
        d = json.load(open(f, encoding="utf-8")); body = re.split(r"^## (?:決定|待辦)", d["prose"], flags=re.M)[0]; u = units(body); n += len(u)
        json.dump({"prose": "".join(u), "units": u}, open(os.path.join(dst, os.path.basename(f)), "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{n} units -> {dst}"); sys.exit(0)


def pair_row(sid, dom, tx, chosen, rejected, **kw):
    ns["CUR_SID"] = sid
    return dict(session=sid, dom=dom, prompt=[{"role": "user", "content": ns["PROMPT_PROSE_RD_PLAN"].format(tx=tx, len=ns["rd_len"](tx))}],
                chosen=chosen, rejected=rejected, **kw)


if a.mode == "pool":
    seeds = [int(x) for x in a.args[0].split(",")]; D = R.load(seeds); out = []
    for dom, ms in D.items():
        n = 0
        for sid, v in ms.items():
            ok = [x for x in v if x["f"]["fmt_ok"] and x["f"]["band"] == 1]; cand = []
            for w in ok:
                for l in ok:
                    g = w["f"]["cov_sup"] - l["f"]["cov_sup"]
                    if g >= a.margin and abs(w["f"]["ratio"] - l["f"]["ratio"]) <= 0.1 and w["f"]["n_contr"] <= l["f"]["n_contr"]:
                        cand.append((g, w, l))
            used = set(); k = 0; tx = open(f"{R.POOL[dom]}/{sid}.txt", encoding="utf-8").read()
            for g, w, l in sorted(cand, key=lambda x: -x[0]):
                if w["seed"] in used or l["seed"] in used or k >= a.per_meeting:
                    continue
                used |= {w["seed"], l["seed"]}; k += 1; n += 1; txt = []
                for s in (w, l):
                    j = json.load(open(f"runs/student/{a.tag}{s['seed']}-{dom}/{sid}.json", encoding="utf-8")); txt.append(j["plan"] + "\n\n" + j["prose"])
                out.append(pair_row(sid, dom, tx, txt[0], txt[1], kind="cov_sup", gap=round(g, 3), seeds=[w["seed"], l["seed"]], mcq=[w["mcq"], l["mcq"]],
                                    n_contr=[w["f"]["n_contr"], l["f"]["n_contr"]], ratio=[round(w["f"]["ratio"], 2), round(l["f"]["ratio"], 2)], weight=1.0))
        print(dom, "pairs", n, "meetings", len({o["session"] for o in out if o["dom"] == dom}))
    with open(a.args[1], "w", encoding="utf-8") as f:
        for o in out: f.write(json.dumps(o, ensure_ascii=False) + "\n")
    import statistics as S
    if out:
        print(f"{len(out)} pairs -> {a.args[1]} | winner-loser MCQ (d3, held-out: no question used) {S.mean(o['mcq'][0] - o['mcq'][1] for o in out):+.3f}, "
              f"winner better {S.mean(o['mcq'][0] > o['mcq'][1] for o in out):.2f} / worse {S.mean(o['mcq'][0] < o['mcq'][1] for o in out):.2f}")
    sys.exit(0)

# ---- build
dom, seeds, out_tag = a.args[0], [int(x) for x in a.args[1].split(",")], a.args[2]; TR = f"data/v5/n32k/{dom}/transcripts"; os.environ["RD_LEN_FILE"] = f"data/v5/n32k/{dom}/budget_800.json"; BUD = json.load(open(os.environ["RD_LEN_FILE"]))
bad_v = {"contradicted"} if a.keep_unsupported else {"contradicted", "unsupported"}
ref_ok = {}
pairs = []; st = dict(samples=0, removed=0, added=0, cov0=0.0, cov1=0.0, len0=0, len1=0, kept_pairs=0)
for s in seeds:
    tag = f"pool32-{dom}-s{s}"; pc = f"reports/v5_contr/{tag}.json"
    if not os.path.exists(pc):
        continue
    cr = {}
    for r in json.load(open(pc))["rows"]:
        cr.setdefault(r["id"], []).append(r)
    od = f"runs/v5parts/{out_tag}s{s}-{dom}"; os.makedirs(od, exist_ok=True)
    for uf in sorted(glob.glob(f"data/v5/n32k/{dom}/ref/*.json")):
        sid = os.path.basename(uf)[:-5]; sf = f"runs/v5parts/{tag}/{sid}.json"
        if not os.path.exists(sf) or sid not in cr:
            continue
        j = json.load(open(sf, encoding="utf-8")); p0 = j.get("prose") or ""; tx = open(f"{TR}/{sid}.txt", encoding="utf-8").read()
        if not R.valid(p0) or not j.get("plan"):
            continue
        ts = [sec(t) for t in R.CTS.findall(tx)] or [0]; t0, t1 = min(ts), max(ts); nb = max(1, -(-(t1 - t0) // R.BIN)); bin_ = lambda t: min(nb - 1, max(0, (t - t0) // R.BIN))
        verdict = {norm(r["sentence"]): r["verdict"] for r in cr[sid]}; S0 = parse(p0); S1 = []; seen = set(); removed = 0
        for t, b in S0:
            nbod = []
            for x in b:
                k = norm(re.sub(r"^[-*]\s*", "", x)); v = verdict.get(k)
                if v in bad_v or k in seen or re.search(r"<\||tool_call", x):
                    removed += 1; continue
                seen.add(k); nbod.append(x)
            if t in ITEMS and not nbod:
                nbod = ["- 無"]
            S1.append((t, nbod))
        pr = render([(t, b) for t, b in S1 if t in ITEMS or b])
        if a.removal_only:
            if removed >= 2 and R.valid(pr) and abs(len(pr) - len(p0)) / BUD.get(sid, R.target(ts)) <= 0.15:
                pairs.append(pair_row(sid, dom, tx, ns["rd_plan"](pr) + "\n\n" + pr, j["plan"] + "\n\n" + p0, kind="removal", gap=0.0, seeds=[s, s],
                                      removed=removed, added=0, weight=1.0)); st["kept_pairs"] += 1
            st["samples"] += 1; st["removed"] += removed; st["len0"] += len(p0); st["len1"] += len(pr); continue
        topics = [(t, b) for t, b in S1 if t not in ITEMS]
        cnt = [0] * nb
        for t, b in topics:
            for x in b:
                if t_of(x) is not None: cnt[bin_(t_of(x))] += 1
        ref = [u for u in json.load(open(uf, encoding="utf-8"))["units"] if norm(u) not in seen]
        ref = sorted(ref, key=t_of); L0 = len(p0); tgt = BUD.get(sid, R.target(ts)); goal = min(max(L0, 0.75 * tgt), 1.25 * tgt); added = 0
        cur = lambda: len(render(S1))
        def place(u):
            tu = t_of(u); best = None
            for i, (t, b) in enumerate(S1):
                if t in ITEMS: continue
                tt = [t_of(x) for x in b if t_of(x) is not None]
                d = 0 if tt and min(tt) <= tu <= max(tt) else min((abs(x - tu) for x in tt), default=10 ** 9)
                if best is None or d < best[0]: best = (d, i)
            b = S1[best[1]][1]; k = sum(1 for x in b if (t_of(x) or 0) <= tu); b.insert(k, u)
        for rnd in (0, 1, 2):                       # round 0: uncovered bins; 1-2: thinnest bins
            for u in ref:
                if cur() + len(u) > goal * 1.03: continue
                if norm(u) in seen or cnt[bin_(t_of(u))] > rnd: continue
                place(u); seen.add(norm(u)); cnt[bin_(t_of(u))] += 1; added += 1
        S1 = [(t, b) for t, b in S1 if t in ITEMS or b]
        p1 = render(S1)
        if not R.valid(p1):
            continue
        sup = lambda S: [t_of(x) for t, b in S if t not in ITEMS for x in b if t_of(x) is not None and verdict.get(norm(x), "supported") == "supported"]
        c0 = R.bins(sup(S0), t0, t1); c1 = R.bins(sup(S1), t0, t1)
        json.dump({"prose": p1, "plan": ns["rd_plan"](p1), "repair": dict(removed=removed, added=added, cov_sup=[c0, c1], len=[L0, len(p1)])},
                  open(f"{od}/{sid}.json", "w", encoding="utf-8"), ensure_ascii=False)
        st["samples"] += 1; st["removed"] += removed; st["added"] += added; st["cov0"] += c0; st["cov1"] += c1; st["len0"] += L0; st["len1"] += len(p1)
        if c1 - c0 >= a.margin and abs(len(p1) - L0) / tgt <= 0.1:
            st["kept_pairs"] += 1
            pairs.append(pair_row(sid, dom, tx, ns["rd_plan"](p1) + "\n\n" + p1, j["plan"] + "\n\n" + p0, kind="repair", gap=round(c1 - c0, 3), seeds=[s, s],
                                  removed=removed, added=added, weight=1.0))
n = max(1, st["samples"])
print(f"{dom}: samples {st['samples']} removed/sample {st['removed'] / n:.1f} added/sample {st['added'] / n:.1f} cov_sup {st['cov0'] / n:.2f} -> {st['cov1'] / n:.2f} "
      f"len {st['len0'] / n:.0f} -> {st['len1'] / n:.0f} pairs {st['kept_pairs']}")
if a.pairs:
    with open(a.pairs, "a", encoding="utf-8") as f:
        for o in pairs: f.write(json.dumps(o, ensure_ascii=False) + "\n")
