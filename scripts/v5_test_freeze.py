#!/usr/bin/env python3
"""2026-11-16 #80 (docs/review-2026-11-16.md §7.2): freeze the list of the final test, read ONCE for the final candidate against mobile-v2.
Only lists and file sizes are read here; no transcript content, no generation, no judgement.

Strata (meeting ids; "trained" = present in a training split of that model, see scripts/v5_devplus.py):
  tms14  moneyshow, held out of both trainings (= heldout of data/split_moneyshow.json; it was the dev eval set of mobile-v2)
  tms10  moneyshow, never seen by Bolt, TRAINED by mobile-v2            -> bias in favour of mobile-v2 (conservative)
  tivod  ivod h38 - q12, held out of both trainings (h38 was the eval set of mobile-v2)
  ta4    aishell4, in no training; Bolt trained on 39 other aishell4 meetings, mobile-v2 on none -> domain bias in favour of Bolt
  tali   alimeeting, never seen by Bolt, TRAINED by mobile-v2 (it trained on 217 of the 237) -> bias in favour of mobile-v2
Sets of the "equal weight per set" bar: ms = tms14 + tms10, ivod = tivod, a4 = ta4, ali = tali.
Sensitivity subset "held out of both trainings": tms14 + tivod + ta4.
Writes data/v5test/split_{ms,ivod,a4,ali}.json + manifest.json (strata, sha256 of the sorted ids); refuses to overwrite; exits 1 on a leak.
Usage: scripts/v5_test_freeze.py [--a4 46] [--ali 25] [--seed 80] [--min-kb 15] [--dry]
"""
import argparse, hashlib, json, os, random, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap = argparse.ArgumentParser(); ap.add_argument("--a4", type=int, default=46); ap.add_argument("--ali", type=int, default=25)
ap.add_argument("--seed", type=int, default=80); ap.add_argument("--min-kb", type=int, default=15); ap.add_argument("--dry", action="store_true")
a = ap.parse_args()
inv = json.load(open("data/v5dp/inventory.json")); S = lambda x: set(x)
POOL = set().union(*map(S, inv["pool"].values())); DEV = set().union(*map(S, inv["dev"].values())); DP = set().union(*map(S, inv["devplus"].values()))
TR = {"ms": "data/moneyshow/transcripts", "ivod": "data/v2/transcripts", "a4": "data/aishell4/transcripts", "ali": "data/alimeeting/transcripts"}
txt = lambda d: {f[:-4] for f in os.listdir(d) if f.endswith(".txt") and ".chunks" not in f}
kb = lambda d, m: os.path.getsize(f"{TR[d]}/{m}.txt") // 1000
rng = random.Random(a.seed); draw = lambda s, n: set(rng.sample(sorted(s), min(n, len(s))))
ms = json.load(open("data/split_moneyshow.json")); res = inv["reserve"]
st = {"tms14": S(res["moneyshow"]) & S(ms["heldout"]), "tms10": S(res["moneyshow"]) & S(ms["train"]), "tivod": S(res["ivod_h38"])}
free = lambda d, taken: {m for m in txt(TR[d]) - POOL - DEV - DP - taken if kb(d, m) >= a.min_kb}
st["ta4"] = S(res["aishell4"]) | draw(free("a4", S(res["aishell4"])), a.a4 - len(res["aishell4"]))
st["tali"] = draw(free("ali", set()), a.ali)
sets = {"ms": st["tms14"] | st["tms10"], "ivod": st["tivod"], "a4": st["ta4"], "ali": st["tali"]}
ALL = set().union(*sets.values()); err = []
def check(name, s):
    print(f"  {name}: {len(s)}" + (f"  LEAK {sorted(s)[:5]}" if s else ""))
    if s: err.append(name)
print("leak checks (expected 0):")
check("test ∩ pool", ALL & POOL); check("test ∩ dev", ALL & DEV); check("test ∩ dev+", ALL & DP)
check("moneyshow reserve outside split_moneyshow", S(res["moneyshow"]) - S(ms["heldout"]) - S(ms["train"]))
check("strata overlap", {m for k in st for j in st if k < j for m in st[k] & st[j]})
check("tms14/tivod/ta4 in a mobile-v2 TRAINING split", (st["tms14"] | st["tivod"] | st["ta4"]) & (S(inv["mv2seen"]) - S(json.load(open("data/split_rt_bakeoff.json"))["heldout"])))
for k, d in (("tms14", "ms"), ("tms10", "ms"), ("tivod", "ivod"), ("ta4", "a4"), ("tali", "ali")):
    x = sorted(kb(d, m) for m in st[k]); print(f"  {k}: {len(x)} meetings, transcript kB min {x[0]} median {x[len(x) // 2]} max {x[-1]}")
print(f"test: {len(ALL)} meetings in {len(sets)} sets {({k: len(v) for k, v in sets.items()})}; held out of both trainings: {len(st['tms14'] | st['tivod'] | st['ta4'])}")
if err:
    print("LEAK:", err); sys.exit(1)
if a.dry: sys.exit(0)
if os.path.exists("data/v5test/manifest.json"):
    print("data/v5test/manifest.json exists: the test list is frozen, nothing written"); sys.exit(1)
os.makedirs("data/v5test", exist_ok=True)
for k, v in sets.items():
    json.dump({"heldout": sorted(v), "note": "FROZEN final test (#80): read once, for the final candidate only"}, open(f"data/v5test/split_{k}.json", "w"))
json.dump({"frozen": "2026-11-16", "seed": a.seed, "transcripts": TR, "strata": {k: sorted(v) for k, v in st.items()}, "sets": {k: sorted(v) for k, v in sets.items()},
           "sha256": hashlib.sha256("\n".join(sorted(ALL)).encode()).hexdigest(),
           "rule": "primary = contradicted per 1000 chars, equal weight per set (ms, ivod, a4, ali); rate second; non-inferiority per set +3 pts; "
                   "coverage at equal length (mobile-v2 cut to the length of Bolt); sensitivity = tms14 + tivod + ta4 (held out of both trainings)"},
          open("data/v5test/manifest.json", "w"), ensure_ascii=False, indent=0)
print("written data/v5test/ sha256", json.load(open("data/v5test/manifest.json"))["sha256"][:16])
