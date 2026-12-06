"""Edit-plan compression (2026-10-29, deep research direction 3). Free rewriting plateaus at ~0.8-0.9x length for both the
student and Haiku, so the model only decides per item what to do and code builds the list:
  i K r        keep item i verbatim, importance r (1 low .. 3 high)
  i D          drop item i (redundant or minor)
  i S r 文字    replace item i's text with a shorter wording
  i M j r 文字  merge item j into item i (text covers both; j is then dropped)
Anchors [m:ss] are always copied by code from the source items (earliest of a merge), never written by the model.
A char budget is then enforced in code by dropping the lowest-importance items, latest first.
Input/output: runs/student/<arm>/<sid>.json {"prose"}, like eval/compress_pass.py."""
import argparse, glob, json, os, re, concurrent.futures as cf
import requests

from compress_pass import chunks, items

PROMPT = """以下是一場會議重點清單的一段，每則有編號與時間。請為每一則決定處理方式，讓清單更精簡但不遺漏重要事實：

每則輸出一行，格式之一：
  編號 K 重要度            保留原句
  編號 D                   刪除（與其他項目重複，或是次要細節）
  編號 S 重要度 新句子      改寫成更短的句子（不含時間）
  編號 M 另一編號 重要度 新句子   把另一則併入此則，新句子涵蓋兩則（另一則不必再輸出）
重要度：3＝決議、數字、待辦、關鍵主張；2＝一般重點；1＝次要背景。

規則：
1. 新句子只能用原清單的內容；數字、金額、人名、公司名、誰說的都必須與原句一致，不可張冠李戴。
2. 優先合併講同一件事的項目、刪去重複內容、去掉「表示」「認為」等贅字。
3. 目標：全部保留內容合計約 {c} 字以內。
4. 只輸出這些行，不要其他文字。

清單（{n} 則）：
{items}"""

TS = re.compile(r"^\s*(\[\d+:\d{2}(?::\d{2})?\])\s*")
LINE = re.compile(r"^\s*(\d+)\s+([KDSM])\b\s*(.*)$")


def numbered(c):
    return "\n".join(f"{i + 1}. {s}" for i, s in enumerate(c))


def parse(plan, n):
    """-> {i: (op, r, text, j)}; unknown or out-of-range lines are ignored, unmentioned items are kept with r=2."""
    acts = {}
    for l in plan.splitlines():
        m = LINE.match(re.sub(r"^\s*編號\s*", "", l.replace("：", " ").replace("|", " ")))
        if not m:
            continue
        i, op, rest = int(m.group(1)) - 1, m.group(2), m.group(3).strip()
        if not 0 <= i < n or i in acts:
            continue
        j = None
        if op == "M":
            mm = re.match(r"(\d+)\s*(.*)$", rest)
            if not mm or not 0 <= int(mm.group(1)) - 1 < n:
                op = "K"
            else:
                j, rest = int(mm.group(1)) - 1, mm.group(2)
        mr = re.match(r"([123])\s*(.*)$", rest)
        r, text = (int(mr.group(1)), mr.group(2).strip()) if mr else (2, rest)
        if op in "SM" and not text:
            op = "K"
        acts[i] = (op, r, text, j)
    return acts


def apply(c, plan, budget=None):
    """Build the compressed item list from source items c and the model's plan; enforce budget (chars) by importance."""
    acts, gone, out = parse(plan, len(c)), set(), []
    for i, (op, r, t, j) in acts.items():
        if op == "M" and j is not None and j != i:
            gone.add(j)
    for i, s in enumerate(c):
        m = TS.match(s)
        anc, body = (m.group(1), s[m.end():]) if m else ("", s)
        op, r, t, j = acts.get(i, ("K", 2, "", None))
        if op == "D" or (i in gone and op != "M"):
            continue
        if op == "M" and j is not None:
            mj = TS.match(c[j])
            if mj and j < i:
                anc = mj.group(1)   # merged item keeps the earliest anchor
        if op in "SM":
            body = TS.sub("", t)
        out.append([i, r, f"{anc} {body}".strip()])
    if budget:
        while len(out) > 1 and sum(len(x[2]) for x in out) > budget:
            k = min(range(len(out)), key=lambda q: (out[q][1], -out[q][0]))
            if out[k][1] >= 3:
                break   # never drop decisions / numbers to meet the budget
            out.pop(k)
    return [x[2] for x in out]


def call(url, model, c, ratio, max_tokens, temp=0.7):
    msg = PROMPT.format(c=round(sum(map(len, c)) * ratio, -1), n=len(c), items=numbered(c))
    r = requests.post(url + "/chat/completions", timeout=1800, json={
        "model": model, "messages": [{"role": "user", "content": msg}], "temperature": temp, "top_p": 0.95, "top_k": 64,
        "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False}}).json()
    return r["choices"][0]["message"]["content"]


def run(a, f):
    sid = os.path.basename(f)[:-5]; o = os.path.join(a.out, sid + ".json")
    if os.path.exists(o):
        return sid, "skip"
    it = items(json.load(open(f))["prose"])
    got, plans, ci = [], [], 0
    for c in chunks(it, a.chunk_chars):
        p = call(a.url, a.model, c, a.ratio, a.max_tokens)
        cc = sum(map(len, c)); ci += cc
        plans.append(p); got += apply(c, p, cc * a.budget if a.budget else None)
    json.dump({"prose": "重點清單\n\n" + "\n\n".join(got), "plans": plans, "n_in": len(it), "n_out": len(got),
               "chars_in": ci, "chars_out": sum(map(len, got))}, open(o, "w"), ensure_ascii=False)
    return sid, f"{len(it)}->{len(got)} chars {sum(map(len, got)) / max(1, ci):.2f}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--out", required=True); ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="x")
    ap.add_argument("--ratio", type=float, default=0.6, help="char target stated in the prompt")
    ap.add_argument("--budget", type=float, default=0.0, help="code-enforced char budget (x input); 0 = off")
    ap.add_argument("--chunk-chars", type=int, default=1600); ap.add_argument("--max-tokens", type=int, default=2000)
    ap.add_argument("--parallel", type=int, default=4)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    with cf.ThreadPoolExecutor(a.parallel) as ex:
        for sid, s in ex.map(lambda f: run(a, f), sorted(glob.glob(os.path.join(a.src, "*.json")))):
            print(sid, s, flush=True)
