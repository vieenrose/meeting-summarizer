#!/usr/bin/env python3
"""2026-11-16 long dev sets. User: every evaluated transcript must need more than two 32k windows (> 64k tokens, >= 3 parts).
Only 3 clean real meetings are that long, so the dev meetings (msdev, ali20, q12) are packed into long transcripts:
  mslong   msdev, 2 packings x 2 groups of 5 (each meeting twice, different position and neighbours)
  alilong  ali20, 5 groups of 4
  ivlong   q12: ivod_16555 alone (a real 3-window meeting) + the other 12 in groups
Each member is rebased to start where the previous one ended (+10 s); speakers renumbered so two meetings never share a label;
timestamps keep the native style (m:ss below one hour, h:mm:ss above).
Questionnaire = the members' own questions (data/qa_s40_cal), ts shifted, src = source meeting, slice = member position
(a single-member transcript keeps its own slices).
Writes data/v5long/{transcripts,qa}/{id}, split_{dom}.json, members.json {id: [{sid, dom, t0, t1, shift, spk0, tokens}]}.
"""
import json, os, random, re
from transformers import AutoTokenizer

O = "data/v5long"; MIN = 67000   # v5_parts counts tokens per line (+1 each): keep a margin above 64000
tok = AutoTokenizer.from_pretrained("/home/luigi/models/bolt-bf16")
sec = lambda s: sum(int(x) * 60 ** i for i, x in enumerate(reversed(s.split(":"))))
fmt = lambda t: f"{t // 60}:{t % 60:02d}" if t < 3600 else f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"
L = re.compile(r"^\[(\d+(?::\d+)+)\] (S(\d+): )?(.*)$")
SRC = {"msdev": ("data/split_msdev.json", "data/moneyshow/transcripts"), "ali20": ("data/split_ali20.json", "data/alimeeting/transcripts"),
       "q12": ("data/split_rt_quick12.json", "data/v2/transcripts")}
ld = lambda f: (lambda d: d["heldout"] if isinstance(d, dict) else d)(json.load(open(f)))
ntok = lambda p: sum(len(tok(l, add_special_tokens=False).input_ids) + 1 for l in open(p, encoding="utf-8").read().splitlines() if l.strip())


def pack(sids, n, seed):
    """most groups whose smallest total is >= MIN (largest first into the lightest group), member order shuffled"""
    for g in range(len(sids), 0, -1):
        G = [[] for _ in range(g)]
        for s in sorted(sids, key=lambda s: -n[s]): min(G, key=lambda x: sum(n[y] for y in x)).append(s)
        if min(sum(n[y] for y in x) for x in G) >= MIN: break
    rs = random.Random(seed)
    for x in G: rs.shuffle(x)
    return G


def write(cid, dom, group, n):
    out, qs, off, spk0, mem = [], [], 0, 0, []
    for pos, sid in enumerate(group):
        rows = [m for m in map(L.match, open(f"{SRC[dom][1]}/{sid}.txt", encoding="utf-8").read().splitlines()) if m]
        shift = off - sec(rows[0][1]); mx = 0
        for m in rows:
            t = sec(m[1]) + shift
            if m[2]: k = int(m[3]); mx = max(mx, k); out.append(f"[{fmt(t)}] S{k + spk0}: {m[4]}")
            else: out.append(f"[{fmt(t)}] {m[4]}")
        last = sec(rows[-1][1]) + shift
        qd = json.load(open(f"data/qa_s40_cal/{dom}/{sid}.json", encoding="utf-8"))
        for q in qd["questions"]:
            q = dict(q, ts=fmt(sec(q["ts"]) + shift), src=sid, slice_src=q.get("slice"))
            if len(group) > 1: q["slice"] = pos
            else: q["slice"] = int(q["slice"])
            qs.append(q)
        mem.append({"sid": sid, "dom": dom, "t0": off, "t1": last, "shift": shift, "spk0": spk0, "tokens": n[sid]})
        off = last + 10; spk0 += mx
    open(f"{O}/transcripts/{cid}.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
    json.dump({"id": cid, "slices": len(group) if len(group) > 1 else int(qd.get("slices", 3)), "questions": qs, "members": group},
              open(f"{O}/qa/{cid}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return mem


for d in ("transcripts", "qa"): os.makedirs(f"{O}/{d}", exist_ok=True)
members = {}
plan = {}
ms = ld(SRC["msdev"][0]); n = {s: ntok(f"{SRC['msdev'][1]}/{s}.txt") for s in ms}
A = pack(ms, n, "a"); B = [A[0][:3] + A[1][3:], A[1][:3] + A[0][3:]]   # second packing: 3 + 2 members of the two groups of the first
rs = random.Random("b"); [rs.shuffle(g) for g in B]; assert len(A) == 2 and min(sum(n[y] for y in x) for x in B) >= MIN
plan["mslong"] = ("msdev", n, {f"mslong_a{i}": g for i, g in enumerate(A)} | {f"mslong_b{i}": g for i, g in enumerate(B)})
al = ld(SRC["ali20"][0]); n = {s: ntok(f"{SRC['ali20'][1]}/{s}.txt") for s in al}
plan["alilong"] = ("ali20", n, {f"alilong_{i}": g for i, g in enumerate(pack(al, n, "ali"))})
iv = ld(SRC["q12"][0]); n = {s: ntok(f"{SRC['q12'][1]}/{s}.txt") for s in iv}
solo = [s for s in iv if n[s] >= MIN - 2000 and n[s] > 64500]; rest = [s for s in iv if s not in solo]
plan["ivlong"] = ("q12", n, {f"ivlong_{i}": g for i, g in enumerate([[s] for s in solo] + pack(rest, n, "iv"))})
for dom, (src, n, groups) in plan.items():
    for cid, g in groups.items():
        members[cid] = write(cid, src, g, n)
        print(cid, len(g), "members", sum(n[s] for s in g), "tokens", "k32 =", -(-sum(n[s] for s in g) // 32000), g)
    json.dump({"heldout": list(groups), "note": f"{src} meetings packed into > 64k-token transcripts, distill/v5_long.py"}, open(f"{O}/split_{dom}.json", "w"), indent=1)
json.dump(members, open(f"{O}/members.json", "w"), indent=1)
