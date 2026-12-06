"""2026-11-11 calibrated questionnaire: keep the MCQ items that TWO q38 RD samples both answer correctly (reference = q38, user objective).
Usage: qa_cal.py MCQ_DIR SCORE_A.json SCORE_B.json OUT_DIR"""
import json, os, sys, statistics as st
src, A, B, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
L = lambda p: {r["id"]: r["v"] for r in json.load(open(p))["rows"] if "v" in r}; A, B = L(A), L(B); n = []
for f in sorted(os.listdir(src)):
    d = json.load(open(f"{src}/{f}")); i = d["id"]
    if i not in A or i not in B or len(A[i]) != len(d["questions"]) or len(B[i]) != len(d["questions"]): n.append(0); continue
    d["questions"] = [x for x, a, b in zip(d["questions"], A[i], B[i]) if a == 1 and b == 1]; n.append(len(d["questions"]))
    if d["questions"]: json.dump(d, open(f"{out}/{f}", "w"), ensure_ascii=False, indent=1)
print(out, "sessions", len(n), "items", sum(n), "median", st.median(n), "min", min(n), "empty", n.count(0))
