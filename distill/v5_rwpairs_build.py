"""2026-11-15 DPO rows from verified check+rewrite edits (data/v5/rwpairs/*.jsonl, distill/v5_rwpairs_judge.py).
Per pool32 part: chosen = original prose with ONLY the q38-verified edits applied (orig contradicted -> new supported);
rejected = original prose. Prompt rebuilt as in distill/repair_parts.py (PROMPT_PROSE_RD_PLAN, budget_800).
Usage: v5_rwpairs_build.py OUT.jsonl"""
import glob, json, os, random, re, sys
TS = re.compile(r"\[\d+:\d+(?::\d+)?\]"); SP = re.compile(r"\bS\d+")
IVOD_CAP = int(os.environ.get("IVOD_CAP", "200"))


def ok(e):  # review cond. 4: no citation change, no role -> S\d+ swap
    return sorted(TS.findall(e["orig"])) == sorted(TS.findall(e["new"])) and not (SP.search(e["new"]) and not SP.search(e["orig"]))
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.update(RD_SENT_CHARS="36", RD_LEN_A="800", RD_LEN_B="500")
src = open(os.path.join(HERE, "../eval/onepass_summary.py"), encoding="utf-8").read()
out, n_part, n_edit = [], 0, 0
for f in sorted(glob.glob("data/v5/rwpairs/pool32rw-*.jsonl")):
    run = os.path.basename(f)[:-6]; dom, seed = run.split("-")[1], int(run.split("-s")[-1])
    os.environ["RD_LEN_FILE"] = f"data/v5/n32k/{dom}/budget_800.json"
    ns = {}; exec(src[:src.index("\nap = argparse.ArgumentParser()")], ns)
    good = {}
    for l in open(f, encoding="utf-8"):
        r = json.loads(l)
        if r["v_orig"] == "contradicted" and r["v_new"] == "supported" and ok(r):
            good.setdefault(r["part"], []).append(r)
    for part, eds in good.items():
        j = json.load(open(f"runs/v5parts/pool32-{dom}-s{seed}/{part}.json", encoding="utf-8")); p0 = j["prose"]; p1 = p0; k = 0
        for e in eds:
            if e["orig"] in p1:
                p1 = p1.replace(e["orig"], e["new"], 1); k += 1
        if not k or not j.get("plan"):
            continue
        tx = open(f"data/v5/n32k/{dom}/transcripts/{part}.txt", encoding="utf-8").read(); ns["CUR_SID"] = part
        out.append(dict(session=part, dom=dom, prompt=[{"role": "user", "content": ns["PROMPT_PROSE_RD_PLAN"].format(tx=tx, len=ns["rd_len"](tx))}],
                        chosen=j["plan"] + "\n\n" + p1, rejected=j["plan"] + "\n\n" + p0, kind="rewrite", gap=float(k), seeds=[seed, seed], weight=1.0 / k))
        n_part += 1; n_edit += k
random.seed(0); iv = [r for r in out if r["dom"] == "ivod"]; random.shuffle(iv)
out = [r for r in out if r["dom"] != "ivod"] + iv[:IVOD_CAP]; n_edit = int(sum(r["gap"] for r in out))
with open(sys.argv[1], "w", encoding="utf-8") as fo:
    for r in out:
        fo.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"{len(out)} rows, {n_edit} verified edits, by dom:", {d: sum(r['dom'] == d for r in out) for d in sorted({r['dom'] for r in out})})
