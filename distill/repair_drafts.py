"""Masked DPO step 1 (2026-11-05): Qwen3.8-27B repairs each contradicted sentence of the student's on-policy drafts, from the
transcript window of that sentence. Writes, per draft, runs/student/rep-<tag>-<dom>-<seed>/<sid>.json:
{"prose": new sentences only (what the judge re-checks), "edits": [{"old", "new"}]}; new = "" means deleted.
No correction of the transcript: the repair must agree with the ASR text as it is.
Run with VIBEVOICE_PLUGIN set (judge_prose_tx imports). Usage: repair_drafts.py --url .../v1 --tag p500f1 --seeds s1 s2"""
import argparse, json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, root)
from eval.judge_prose_tx import excerpt, parse_line, retrieve  # noqa: E402
import urllib.request  # noqa: E402

DOMS = {"ms": "data/moneyshow/transcripts", "ali": "data/alimeeting/transcripts", "a4a": "data/aishell4/transcripts",
        "a4b": "data/aishell4/transcripts", "ivod": "data/v2/transcripts", "syn0": os.environ.get("SYN_TX", "data/synth_train/tx_all"), "syn1": os.environ.get("SYN_TX", "data/synth_train/tx_all")}
PROMPT = """以下句子出自一份會議摘要，經查核與逐字稿不符。請只根據逐字稿片段改寫成一句正確的句子。
規則：
- 盡量少改，保留原句的主題與句型；只修正錯誤的講者、數字、決定狀態或內容。
- 數字、金額、日期照逐字稿抄；英文詞照原文保留。
- 句尾附一個錨點「[分:秒]」，指向逐字稿中直接說出該事實的那一行。
- 如果片段中找不到可改寫的事實，只輸出「刪除」。
只輸出改寫後的句子，不要其他文字。

查核意見：{why}
原句：{sentence}

逐字稿片段：
{ex}"""
ANCHOR = re.compile(r"\[\d+:\d\d(?::\d\d)?\]")


def chat(a, prompt):
    body = dict(model=a.model, messages=[{"role": "user", "content": prompt}], max_tokens=200, temperature=0.0,
                chat_template_kwargs={"enable_thinking": False})
    req = urllib.request.Request(a.url.rstrip("/") + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]["message"]["content"].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True); ap.add_argument("--model", default="q38"); ap.add_argument("--tag", default="p500f1")
    ap.add_argument("--seeds", nargs="+", default=["s1"]); ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--doms", nargs="+", default=list(DOMS))
    a = ap.parse_args()
    excl = set(json.load(open(f"{root}/data/split_lfm3_select.json"))["heldout"])
    for dom, tdir in ((d, DOMS[d]) for d in a.doms):
        for seed in a.seeds:
            jf = f"{root}/reports/onpol_{a.tag}/tx_{dom}-{seed}.json"
            if not os.path.exists(jf):
                print("missing", jf); continue
            per = {}
            for r in json.load(open(jf))["rows"]:
                if r["verdict"] == "contradicted" and r["id"] not in excl:
                    per.setdefault(r["id"], []).append(r)
            out = f"{root}/runs/student/rep-{a.tag}-{dom}-{seed}"; os.makedirs(out, exist_ok=True)
            st = dict(sessions=0, sentences=0, deleted=0, rejected=0)

            def do(item):
                sid, rows = item
                if os.path.exists(f"{out}/{sid}.json"):
                    return
                lines = [parse_line(l) for l in open(f"{root}/{tdir}/{sid}.txt", encoding="utf-8").read().splitlines() if l.strip()]
                edits = []
                for r in rows:
                    ex = excerpt(r["sentence"], lines) or retrieve(r["sentence"], lines)
                    if not ex:
                        continue
                    new = chat(a, PROMPT.format(why=r.get("why", ""), sentence=r["sentence"], ex=ex)).splitlines()[0].strip()
                    st["sentences"] += 1
                    if new.startswith("刪除"):
                        st["deleted"] += 1; new = ""
                    elif not ANCHOR.search(new) or not 8 <= len(new) <= 120 or new == r["sentence"]:
                        st["rejected"] += 1; continue
                    edits.append({"old": r["sentence"], "new": new})
                json.dump({"prose": "".join(e["new"] for e in edits if e["new"]), "edits": edits}, open(f"{out}/{sid}.json", "w", encoding="utf-8"), ensure_ascii=False)
                st["sessions"] += 1
            with ThreadPoolExecutor(a.parallel) as ex:
                list(ex.map(do, per.items()))
            print(dom, seed, st, flush=True)


if __name__ == "__main__":
    main()
