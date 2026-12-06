"""DPO pairs (2026-11-05): chosen = Haiku-filtered teacher target (data/lfm3_p500f_rows.jsonl, Qwen3.8-27B 500F),
rejected = worst on-policy p500f1 sample of the same session (rate score as p500f_onpol_pairs.py, unparsed ignored),
kept if that sample's score >= 0.3. Prompts over --max-chars dropped. Selection-split sessions are already absent from rows.
Usage: python3 distill/p500f_teacher_pairs.py OUT.jsonl [--max-chars 60000]"""
import argparse, glob, json, os
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--max-chars", type=int, default=60000); a = ap.parse_args()
worst = {}
for jf in glob.glob(f"{root}/reports/onpol_p500f1/tx_*-s*.json"):
    dom, seed = os.path.basename(jf)[3:-5].rsplit("-", 1); bad = {}; n = {}
    for r in json.load(open(jf))["rows"]:
        if r["verdict"] == "unparsed": continue
        n[r["id"]] = n.get(r["id"], 0) + 1
        bad[r["id"]] = bad.get(r["id"], 0) + {"contradicted": 1, "unsupported": 0.5}.get(r["verdict"], 0)
    for sid in n:
        p = f"{root}/runs/student/onpol-p500f1-{dom}-{seed}/{sid}.json"
        if os.path.exists(p):
            prose = json.load(open(p))["prose"]
            s = bad[sid] / n[sid] + (0 if 250 <= len(prose) <= 1100 else 1)
            if s > worst.get(sid, (-1, ""))[0]: worst[sid] = (s, prose)
out = open(a.out, "w", encoding="utf-8"); st = dict(pairs=0, clean_student=0, long=0, nosample=0)
for l in open(f"{root}/data/lfm3_p500f_rows.jsonl"):
    r = json.loads(l); sid = r["session"]
    if sid not in worst: st["nosample"] += 1; continue
    if worst[sid][0] < 0.3: st["clean_student"] += 1; continue
    user = [m for m in r["messages"] if m["role"] == "user"]
    if len(user[0]["content"]) > a.max_chars: st["long"] += 1; continue
    chosen = [m for m in r["messages"] if m["role"] == "assistant"][-1]["content"]
    out.write(json.dumps({"session": sid, "prompt": user, "chosen": chosen, "rejected": worst[sid][1], "weight": 1.0},
                         ensure_ascii=False) + "\n"); st["pairs"] += 1
print(st)
