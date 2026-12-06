#!/usr/bin/env python3
"""2026-11-16 round 5 (docs/v5-round5-plan.md §3, §6, gate G4): inventory of the meetings, leak check, dev+ selection.

Sets (meeting ids):
  pool     = training pool of Bolt (data/v5/n32k/{moneyshow,aishell4,alimeeting,ivod,ivodL60k}), the only meetings psent3n was trained on
  dev      = msdev + q12 + ali20 (data/v5long is built from these: checked)
  h38      = frozen IVOD held-out set (q12 is a subset; h38 - q12 is read once, for the final test)
  mv2seen  = any meeting listed in a training split of the E2B/E4B agents (deliberately broad: a meeting wrongly put here only
             moves from the test reserve to dev+, which is harmless)
  reserve  = candidates of the final test (#80), never generated or read by dev+: every unseen moneyshow, h38 - q12,
             unseen ivod / alimeeting outside mv2seen, and --a4-test aishell4 meetings
  dev+     = dev + a seeded draw among the remaining unseen meetings (contradiction only, no questionnaire)
Writes data/v5dp/split_{dpivod,dpali,dpa4}.json, data/v5dp/inventory.json; exits 1 on any leak.
Usage: scripts/v5_devplus.py [--ivod 45] [--ali 45] [--a4 15] [--a4-test 40] [--seed 5] [--dry]
"""
import argparse, glob, json, os, random, re, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap = argparse.ArgumentParser(); ap.add_argument("--ivod", type=int, default=45); ap.add_argument("--ali", type=int, default=45); ap.add_argument("--a4", type=int, default=15)
ap.add_argument("--a4-test", type=int, default=40); ap.add_argument("--seed", type=int, default=5); ap.add_argument("--dry", action="store_true")
ap.add_argument("--min-kb", type=int, default=15, help="dev+ only: skip transcripts shorter than this (aborted or dead sessions)")
a = ap.parse_args()
H = lambda p, k="heldout": set(json.load(open(p)).get(k, []))
meet = lambda xs: {re.sub(r"__p\d+$", "", x) for x in xs}
txt = lambda d: {f[:-4] for f in os.listdir(d) if f.endswith(".txt") and ".chunks" not in f}

ALL = {"moneyshow": txt("data/moneyshow/transcripts"), "aishell4": txt("data/aishell4/transcripts"),
       "alimeeting": txt("data/alimeeting/transcripts"), "ivod": txt("data/v2/transcripts")}
pool = {d: meet(json.load(open(f"data/v5/n32k/{d}/parts.json"))) for d in ("moneyshow", "aishell4", "alimeeting", "ivod", "ivodL60k")}
POOL = set().union(*pool.values())
trained = set()   # meetings really present in the sentence-pair files of psent3n and of the earlier rounds
for f in glob.glob("data/v5/sent_dpo*.jsonl") + glob.glob("data/v5/sent_pairs*.jsonl") + glob.glob("data/v5/stop_pairs.jsonl") + glob.glob("data/v5/pairs_*32*.jsonl"):
    for l in open(f, encoding="utf-8"):
        trained.add(re.sub(r"__p\d+$", "", json.loads(l)["session"]))
dev = {"msdev": H("data/split_msdev.json"), "q12": H("data/split_rt_quick12.json"), "ali20": H("data/split_ali20.json")}
DEV = set().union(*dev.values()); h38 = H("data/split_rt_heldout38.json")
long_members = {m["sid"] for v in json.load(open("data/v5long/members.json")).values() for m in v}
mv2 = H("data/split_rt_train_v5.json", "train") | H("data/split_rt_train.json", "train") | H("data/split_moneyshow.json", "train")
for f in glob.glob("data/split_opd*.json") + glob.glob("data/split_onpolicy*.json") + glob.glob("data/split_r9*.json") + glob.glob("data/split_rt_dev.json") + glob.glob("data/split_rt_bakeoff.json"):
    mv2 |= meet(H(f))

err = []
def check(name, s):
    print(f"  {name}: {len(s)}" + (f"  LEAK {sorted(s)[:5]}" if s else ""))
    if s: err.append(name)
print("leak checks (expected 0):")
check("trained - pool", trained - POOL); check("pool ∩ dev", POOL & DEV); check("pool ∩ h38", POOL & h38)
check("v5long members - dev", long_members - DEV); check("q12 - h38", dev["q12"] - h38)

unseen = {d: ALL[d] - POOL - DEV - h38 for d in ALL}
rng = random.Random(a.seed); draw = lambda s, n: set(rng.sample(sorted(s), min(n, len(s))))
reserve = {"moneyshow": unseen["moneyshow"], "ivod_h38": h38 - dev["q12"], "ivod": unseen["ivod"] - mv2, "alimeeting": unseen["alimeeting"] - mv2}
reserve["aishell4"] = draw(unseen["aishell4"] - mv2, a.a4_test)
RES = set().union(*reserve.values())
if os.path.exists("data/v5test/manifest.json"):   # frozen final test (scripts/v5_test_freeze.py): never drawn into dev+
    RES |= {m for v in json.load(open("data/v5test/manifest.json"))["sets"].values() for m in v}
TR = {"ivod": "data/v2/transcripts", "alimeeting": "data/alimeeting/transcripts", "aishell4": "data/aishell4/transcripts"}
big = lambda d: {m for m in unseen[d] - RES if os.path.getsize(f"{TR[d]}/{m}.txt") >= a.min_kb * 1000}
dp = {"dpivod": draw(big("ivod"), a.ivod), "dpali": draw(big("alimeeting"), a.ali), "dpa4": draw(big("aishell4"), a.a4)}
DP = set().union(*dp.values())
check("dev+ ∩ pool", DP & POOL); check("dev+ ∩ reserve", DP & RES); check("dev+ ∩ dev", DP & DEV); check("reserve ∩ pool", RES & POOL); check("reserve ∩ dev", RES & DEV)

kb = lambda d, s: sorted(os.path.getsize(f"data/{'v2' if d == 'ivod' else d}/transcripts/{m}.txt") // 1000 for m in s)
med = lambda x: x[len(x) // 2] if x else 0
print("\ninventory (meetings):")
for d in ALL:
    print(f"  {d}: all {len(ALL[d])} | pool {len(ALL[d] & POOL)} | dev {len(ALL[d] & DEV)} | h38-q12 {len(ALL[d] & (h38 - DEV))} | unseen by Bolt {len(unseen[d])}"
          f" (of which in mv2seen {len(unseen[d] & mv2)})")
print("test reserve (candidates, final list = #80):", {k: len(v) for k, v in reserve.items()}, "total", len(RES))
for k, d in (("dpivod", "ivod"), ("dpali", "alimeeting"), ("dpa4", "aishell4")):
    x = kb(d, dp[k]); print(f"  dev+ {k}: {len(dp[k])} meetings, transcript kB median {med(x)} min {x[0] if x else 0} max {x[-1] if x else 0}")
print(f"dev+ total: dev {len(DEV)} + new {len(DP)} = {len(DEV) + len(DP)} meetings")
if err:
    print("LEAK:", err); sys.exit(1)
if not a.dry:
    os.makedirs("data/v5dp", exist_ok=True)
    for k, v in dp.items():
        json.dump({"heldout": sorted(v)}, open(f"data/v5dp/split_{k}.json", "w"))
    json.dump({"seed": a.seed, "pool": {k: sorted(v) for k, v in pool.items()}, "dev": {k: sorted(v) for k, v in dev.items()}, "h38_minus_q12": sorted(h38 - dev["q12"]),
               "reserve": {k: sorted(v) for k, v in reserve.items()}, "devplus": {k: sorted(v) for k, v in dp.items()}, "mv2seen": sorted(mv2)},
              open("data/v5dp/inventory.json", "w"), ensure_ascii=False, indent=0)
    print("written data/v5dp/")
