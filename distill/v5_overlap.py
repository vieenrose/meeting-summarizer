#!/usr/bin/env python3
"""R3 of docs/v5-boundary-study.md (2026-11-18): staggered 32k windows so the tail of every part is re-read as the head of the next.

build SRC_DIR OUT_DIR [N=32000] [OV=0.25]
    SRC_DIR = data/v5/n32k/<set> (its part transcripts, concatenated in order, give the meeting lines).
    Cores of at most N*(1-OV) tokens (equal tokens, cut moved to a speaker change); part i = last OV*N tokens of core i-1 + core i.
    parts.json adds core_t0 (first second of the core) and tokens = all tokens read (budget is shared by tokens read).
merge OUT_DIR RUN_PARTS RUN_OUT
    Sentences of part i whose first citation falls in the prefix re-read by part i+1 (>= t0 of part i+1, the start of its prefix) are dropped:
    that span is summarised by part i+1 from the head of its window. Empty topics are dropped. Same output as v5_budget_merge.
"""
import json, math, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
CIT = re.compile(r"\[(\d+(?::\d+)+)\]")
sec = lambda s: sum(int(x) * 60 ** i for i, x in enumerate(reversed(s.split(":"))))
spk = lambda l: (re.match(r"\[[\d:]+\]\s*(\S+?)[:：]", l) or [None, None])[1]


def build(src, out, N=32000, OV=0.25):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/home/luigi/models/bolt-bf16")
    N, OV = int(N), float(OV); C, O = int(N * (1 - OV)), int(N * OV)
    P = json.load(open(os.path.join(src, "parts.json"))); by = {}
    for pid, p in P.items(): by.setdefault(p["sid"], []).append((p["i"], pid))
    os.makedirs(os.path.join(out, "transcripts"), exist_ok=True); parts = {}; st = {"meetings": 0, "parts": 0, "tok_max": 0}
    for sid, lst in by.items():
        raw = []
        for _, pid in sorted(lst): raw += [l for l in open(os.path.join(src, "transcripts", pid + ".txt"), encoding="utf-8").read().splitlines() if l.strip()]
        n = [len(tok(l, add_special_tokens=False).input_ids) + 1 for l in raw]; M = sum(n)
        k = 1 if M <= N else math.ceil(M / C); cuts = [0]; acc = 0
        for i in range(len(raw)):
            acc += n[i]
            if len(cuts) < k and acc >= M * len(cuts) / k:
                j = i + 1; extra = 0
                while j < min(len(raw), i + 20) and spk(raw[j]) == spk(raw[j - 1]) and extra + n[j] <= 400: extra += n[j]; j += 1
                cuts.append(min(j, len(raw)))
        cuts.append(len(raw)); cuts = sorted(set(cuts)); k = len(cuts) - 1
        for i in range(k):
            a = cuts[i]
            if i > 0:   # prefix: last O tokens of the previous core, without exceeding N in all
                room = min(O, N - sum(n[cuts[i]:cuts[i + 1]])); t = 0
                while a > cuts[i - 1] and t + n[a - 1] <= room: t += n[a - 1]; a -= 1
            pid = f"{sid}__p{i}"; nt = sum(n[a:cuts[i + 1]])
            open(os.path.join(out, "transcripts", pid + ".txt"), "w", encoding="utf-8").write("\n".join(raw[a:cuts[i + 1]]) + "\n")
            parts[pid] = {"sid": sid, "i": i, "k": k, "t0": sec(CIT.match(raw[a]).group(1)), "core_t0": sec(CIT.match(raw[cuts[i]]).group(1)),
                          "tokens": nt, "prefix_tokens": sum(n[a:cuts[i]])}
            st["parts"] += 1; st["tok_max"] = max(st["tok_max"], nt)
        st["meetings"] += 1
    json.dump({"heldout": sorted(parts)}, open(os.path.join(out, "split.json"), "w")); json.dump(parts, open(os.path.join(out, "parts.json"), "w"), indent=0)
    print(out, st, "read/meeting tokens", round(sum(p["tokens"] for p in parts.values()) / sum(p["tokens"] - p["prefix_tokens"] for p in parts.values()), 3), flush=True)


def merge(pdir, rp, ro):
    sys.path.insert(0, HERE); from v5_budget_merge import split_lists
    parts = json.load(open(os.path.join(pdir, "parts.json"))); by = {}
    for pid, p in parts.items(): by.setdefault(p["sid"], []).append((p["i"], pid))
    os.makedirs(ro, exist_ok=True); n = miss = drop = keep = 0
    for sid, lst in by.items():
        lst = sorted(lst); bodies = []; L = {"決定": [], "待辦": []}
        for j, (i, pid) in enumerate(lst):
            f = os.path.join(rp, pid + ".json")
            if not os.path.exists(f): miss += 1; continue
            b, l = split_lists(json.load(open(f)).get("prose", ""))
            cut = parts[lst[j + 1][1]]["t0"] if j + 1 < len(lst) else None
            if cut is not None:
                secs = re.split(r"(?m)^(##[^\n]*)$", b); outb = []
                for s in secs:
                    if s.startswith("##"): outb.append(s); continue
                    sent = re.split(r"(?<=[。！？\n])", s)
                    kept = []
                    for x in (x for x in sent if x.strip()):
                        c = CIT.search(x)
                        if c and sec(c.group(1)) >= cut: drop += 1
                        else: kept.append(x); keep += 1
                    outb.append("".join(kept).strip())
                txt = []   # drop headings left without body
                for h, body in zip(outb[1::2], outb[2::2]):
                    if body.strip(): txt.append(h + "\n" + body)
                b = ((outb[0] + "\n\n") if outb[0].strip() else "") + "\n\n".join(txt)
            bodies.append(b.strip())
            for kk in L: L[kk] += [x for x in l.get(kk, []) if x not in L[kk]]
        if not bodies: continue
        prose = "\n\n".join(bodies) + "".join(f"\n\n## {kk}\n\n" + ("\n".join(v) if v else "- 無") for kk, v in L.items() if v)
        json.dump({"prose": prose, "parts": len(bodies)}, open(os.path.join(ro, sid + ".json"), "w"), ensure_ascii=False); n += 1
    print(f"merged {n} meetings, {miss} missing parts, overlap sentences dropped {drop} / kept {keep}")


if __name__ == "__main__":
    {"build": build, "merge": merge}[sys.argv[1]](*sys.argv[2:])
