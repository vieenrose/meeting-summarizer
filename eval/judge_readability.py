"""2026-11-09 issue #1 readability judge (Claude Haiku low via eval/haiku_chat.py). Per summary: 1-5 on topic organisation
(not a chronological log), findability of decisions/actions, fluency, and overall; plus length vs the rd_len target.
Usage: judge_readability.py --candidate DIR --split S --transcripts TR --out R.json [--field prose_sectioned]"""
import argparse, json, os, re, statistics, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from haiku_chat import HaikuChat
ap = argparse.ArgumentParser(); ap.add_argument("--candidate"); ap.add_argument("--split"); ap.add_argument("--transcripts"); ap.add_argument("--out")
ap.add_argument("--field", default="prose_sectioned"); ap.add_argument("--parallel", type=int, default=6); a = ap.parse_args()
P = """你是會議摘要的讀者評審。下面是一份會議摘要（不需要對照逐字稿，只評估可讀性）。請依 1 至 5 分評分：
- topic：依主題組織、有綜合整理（5），或是依時間逐段記錄的流水帳（1）。
- findable：決定與待辦事項是否一眼就能找到（5 = 有清楚的專區，1 = 散落或不存在）。
- fluency：文句是否通順完整、不堆砌細節、不重複（5）或零碎難讀（1）。
- overall：沒參加會議的人讀完能否快速掌握重點（5）或幾乎和讀逐字稿一樣費力（1）。
只輸出 JSON，例如 {{"topic": 3, "findable": 2, "fluency": 4, "overall": 3}}。

摘要：
{s}"""
sec = lambda t: sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(":"))))
def target(tx):
    ts = [sec(m) for m in re.findall(r"^\[(\d+(?::\d+)+)\]", tx, re.M)] or [0]
    return min(2200, 400 + round(6 * (max(ts) - min(ts)) / 3600) * 100)
def one(sid):
    d = json.load(open(f"{a.candidate}/{sid}.json", encoding="utf-8")); s = d.get(a.field) or d["prose"]
    T = target(open(f"{a.transcripts}/{sid}.txt", encoding="utf-8").read()); n = len(re.sub(r"\[\d+(?::\d+)+\]|\s|#", "", s))
    for _ in range(3):
        r = HaikuChat()([{"role": "user", "content": P.format(s=s)}]) or ""
        m = re.search(r"\{.*?\}", r, re.S)
        try:
            return {"id": sid, "chars": n, "target": T, **json.loads(m.group(0))}
        except Exception:
            pass
    return {"id": sid, "chars": n, "target": T}
ids = [i for i in json.load(open(a.split))["heldout"] if os.path.exists(f"{a.candidate}/{i}.json")]
with ThreadPoolExecutor(a.parallel) as ex:
    rows = list(ex.map(one, ids))
json.dump({"rows": rows}, open(a.out, "w"), ensure_ascii=False, indent=1)
m = lambda k: statistics.mean(r[k] for r in rows if k in r)
dev = statistics.mean(abs(r["chars"] / r["target"] - 1) for r in rows)
print(f"readability {a.candidate}: n={len(rows)} topic {m('topic'):.2f} findable {m('findable'):.2f} fluency {m('fluency'):.2f} overall {m('overall'):.2f} | chars/target {statistics.mean(r['chars'] / r['target'] for r in rows):.2f} |dev| {dev:.2f}")
