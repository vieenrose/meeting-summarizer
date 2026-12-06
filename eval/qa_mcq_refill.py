"""2026-11-11 salient questionnaire: qa_mcq.py's blind pass (answer guessed from the options alone) dropped ~half of the salient questions.
For each dropped question, rewrite the 3 wrong options (up to ROUNDS times, temperature 0.7, told the previous set was guessable) and re-run the
blind pass; survivors are added. Usage: qa_mcq_refill.py OPEN_DIR MCQ_DIR OUT_DIR"""
import json, os, random, re, requests, sys, zlib
from concurrent.futures import ThreadPoolExecutor
src, mcq, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True); ROUNDS = 3
s = open(os.path.join(os.path.dirname(__file__), "qa_mcq.py")).read(); g = {}
sys.argv = ["x", src, out]; exec(s[:s.index("def one(f):")], g); PD, PB, fmt, E, B, URL = g["PD"], g["PB"], g["fmt"], g["E"], g["B"], g["URL"]
EXTRA = "\n注意：上一版的錯誤選項太容易被排除（不看會議內容就能猜出正解）。這次每個錯誤選項都必須與標準答案同樣具體、同樣可信，語氣與詳略一致，不能有任何一個明顯較弱。\n"


def ask(p, mt, t):
    r = requests.post(URL + "/chat/completions", json={"model": "q38", "messages": [{"role": "user", "content": p}], "temperature": t, "max_tokens": mt, "chat_template_kwargs": {"enable_thinking": False}}, timeout=3600).json()
    c = r["choices"][0]["message"].get("content") or "" if "choices" in r else ""; m = re.search(r"\[.*\]", c, re.S)
    try: return json.loads(m.group(0)) if m else []
    except Exception: return []


def one(f):
    if os.path.exists(f"{out}/{f}"): return -1
    d = json.load(open(f"{mcq}/{f}", encoding="utf-8")); have = {x["q"] for x in d["questions"]}
    todo = [x for x in json.load(open(f"{src}/{f}", encoding="utf-8"))["questions"] if x["q"] not in have]; add = []
    for rnd in range(ROUNDS):
        if not todo: break
        ds = ask(PD.format(q="\n".join(f"{i + 1}. {x['q']}｜標準答案：{x['a']}｜原文：{x['quote']}" for i, x in enumerate(todo))).replace("只輸出 JSON 陣列", EXTRA + "只輸出 JSON 陣列", 1), 3000, 0.7)
        if len(ds) != len(todo): continue
        cand = []
        for x, w in zip(todo, ds):
            w = [str(y).strip() for y in w if str(y).strip() and str(y).strip() != x["a"]] if isinstance(w, list) else []
            if len(set(w)) < 3: continue
            o = [x["a"]] + list(dict.fromkeys(w))[:3]; random.Random(zlib.crc32((d["id"] + x["q"] + str(rnd)).encode())).shuffle(o)
            cand.append({**x, "options": o + [E], "key": "ABCD"[o.index(x["a"])]})
        b = ask(PB.format(q=fmt(cand)), 1500, 0) if cand else []
        if len(b) != len(cand): continue
        ok = [x for x, y in zip(cand, b) if str(y).strip()[:1].upper() != x["key"]]; add += ok; got = {x["q"] for x in ok}; todo = [x for x in todo if x["q"] not in got]
    tr = [x for x in d["questions"] if x.get("trap")]; d["questions"] = sorted([x for x in d["questions"] if not x.get("trap")] + add, key=lambda x: x["slice"]) + tr; d["refilled"] = len(add)
    json.dump(d, open(f"{out}/{f}", "w", encoding="utf-8"), ensure_ascii=False, indent=1); return len(d["questions"]) - len(tr)


with ThreadPoolExecutor(3) as ex: print(out, "content questions/session", list(ex.map(one, sorted(os.listdir(mcq)))))
