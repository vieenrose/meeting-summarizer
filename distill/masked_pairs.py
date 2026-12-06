"""Masked DPO step 2 (2026-11-05): rows from repaired drafts. rejected = the student's draft; chosen = the same draft with the
edits the judge re-checked as supported. Only edited sentences carry loss: c_parts / r_parts = [[text, in_loss], ...].
No filter on meeting length. Usage: masked_pairs.py OUT.jsonl --tag p500f1 --seeds s1 s2"""
import argparse, json, os, re
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--tag", default="p500f1"); ap.add_argument("--seeds", nargs="+", default=["s1"])
ap.add_argument("--prompt", default="PROMPT_PROSE_500F"); a = ap.parse_args()
PROMPT = re.search(a.prompt + r' = """(.*?)"""', open(f"{root}/eval/onepass_summary.py", encoding="utf-8").read(), re.S).group(1)
DOMS = {"ms": "data/moneyshow/transcripts", "ali": "data/alimeeting/transcripts", "a4a": "data/aishell4/transcripts",
        "a4b": "data/aishell4/transcripts", "ivod": "data/v2/transcripts", "syn0": os.environ.get("SYN_TX", "data/synth_train/tx_all"), "syn1": os.environ.get("SYN_TX", "data/synth_train/tx_all")}
out = open(a.out, "w", encoding="utf-8"); st = dict(rows=0, edits_kept=0, edits_new_rejected=0, deletions=0, no_row=0, not_found=0)
for dom, tdir in DOMS.items():
    for seed in a.seeds:
        rep = f"{root}/runs/student/rep-{a.tag}-{dom}-{seed}"; jf = f"{root}/reports/onpol_{a.tag}/rep_{dom}-{seed}.json"
        if not os.path.exists(jf):
            continue
        ok = {(r["id"], r["sentence"]) for r in json.load(open(jf))["rows"] if r["verdict"] == "supported"}
        for f in sorted(os.listdir(rep)):
            sid = f[:-5]; edits = json.load(open(f"{rep}/{f}", encoding="utf-8"))["edits"]
            prose = json.load(open(f"{root}/runs/student/onpol-{a.tag}-{dom}-{seed}/{f}", encoding="utf-8"))["prose"]
            c, r, pos, used = [], [], 0, 0
            for e in edits:
                i = prose.find(e["old"], pos)
                if i < 0:
                    st["not_found"] += 1; continue
                if e["new"] and (sid, e["new"]) not in ok:
                    st["edits_new_rejected"] += 1; continue
                c.append([prose[pos:i], 0]); r.append([prose[pos:i], 0]); r.append([e["old"], 1])
                if e["new"]:
                    c.append([e["new"], 1]); used += 1; st["edits_kept"] += 1
                else:
                    st["deletions"] += 1
                pos = i + len(e["old"])
            if not used:
                st["no_row"] += 1; continue
            c.append([prose[pos:], 0]); r.append([prose[pos:], 0])
            tx = open(f"{root}/{tdir}/{sid}.txt", encoding="utf-8").read()
            out.write(json.dumps({"session": sid, "domain": dom, "prompt": [{"role": "user", "content": PROMPT.format(tx=tx)}],
                                  "c_parts": c, "r_parts": r}, ensure_ascii=False) + "\n"); st["rows"] += 1
print(st)
