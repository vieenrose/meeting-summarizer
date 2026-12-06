#!/usr/bin/env python3
"""R1 of docs/v5-boundary-study.md (2026-11-18): same number of parts as SRC (data/v5/n32k/<set>), but every interior cut is
moved, within +-W of the meeting's tokens around the equal-token cut, to the largest pause (gap between consecutive line
timestamps, speaker change required when one exists). No part may exceed N tokens. Output has the parts.json keys of n32k.

build SRC_DIR OUT_DIR [N=32000] [W=0.10]
"""
import json, os, re, sys

CIT = re.compile(r"\[(\d+(?::\d+)+)\]")
sec = lambda s: sum(int(x) * 60 ** i for i, x in enumerate(reversed(s.split(":"))))
spk = lambda l: (re.match(r"\[[\d:]+\]\s*(\S+?)[:：]", l) or [None, None])[1]


def build(src, out, N=32000, W=0.10):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/home/luigi/models/bolt-bf16")
    N, W = int(N), float(W)
    P = json.load(open(os.path.join(src, "parts.json"))); by = {}
    for pid, p in P.items(): by.setdefault(p["sid"], []).append((p["i"], pid))
    os.makedirs(os.path.join(out, "transcripts"), exist_ok=True); parts = {}; moved = []
    for sid, lst in by.items():
        raw = []
        for _, pid in sorted(lst): raw += [l for l in open(os.path.join(src, "transcripts", pid + ".txt"), encoding="utf-8").read().splitlines() if l.strip()]
        n = [len(tok(l, add_special_tokens=False).input_ids) + 1 for l in raw]; M = sum(n); k = len(lst)
        ts = [sec(CIT.match(l).group(1)) if CIT.match(l) else None for l in raw]
        for i in range(1, len(ts)):
            if ts[i] is None: ts[i] = ts[i - 1]
        cum = [0]
        for x in n: cum.append(cum[-1] + x)
        cuts = [0]
        for c in range(1, k):
            tgt = M * c / k; lo, hi = tgt - W * M, tgt + W * M
            cand = [j for j in range(cuts[-1] + 1, len(raw)) if lo <= cum[j] <= hi and cum[j] - cum[cuts[-1]] <= N]
            if not cand: cand = [min(range(cuts[-1] + 1, len(raw)), key=lambda j: abs(cum[j] - tgt))]
            sc = [j for j in cand if spk(raw[j]) != spk(raw[j - 1])] or cand
            j = max(sc, key=lambda j: (ts[j] - ts[j - 1], -abs(cum[j] - tgt)))
            moved.append(round((cum[j] - tgt) / M, 3)); cuts.append(j)
        cuts.append(len(raw))
        # last part may exceed N if earlier cuts moved left: pull cuts right greedily
        for i in range(k - 1, 0, -1):
            while cum[cuts[i + 1]] - cum[cuts[i]] > N: cuts[i] += 1
        for i in range(k):
            a, b = cuts[i], cuts[i + 1]; pid = f"{sid}__p{i}"
            open(os.path.join(out, "transcripts", pid + ".txt"), "w", encoding="utf-8").write("\n".join(raw[a:b]) + "\n")
            parts[pid] = {"sid": sid, "i": i, "k": k, "t0": ts[a] or 0, "t1": ts[b - 1] or 0, "tokens": cum[b] - cum[a]}
    json.dump({"heldout": sorted(parts)}, open(os.path.join(out, "split.json"), "w")); json.dump(parts, open(os.path.join(out, "parts.json"), "w"), indent=0)
    big = max(p["tokens"] for p in parts.values())
    print(out, len(by), "meetings", len(parts), "parts, tok_max", big, "cut shift (frac of meeting) median",
          sorted(moved)[len(moved) // 2] if moved else None, "abs mean", round(sum(map(abs, moved)) / max(1, len(moved)), 3), flush=True)


if __name__ == "__main__":
    {"build": build}[sys.argv[1]](*sys.argv[2:])
