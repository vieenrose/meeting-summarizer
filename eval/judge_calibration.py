"""Three-way judge calibration: local Gemma-31B verdicts (judge_prose_tx reports) vs Claude Haiku (low effort, same
prompt, same transcript excerpt) vs the user's annotation.

Samples units stratified by the local verdict from the given judge_prose_tx reports, re-asks Haiku, writes
<out>.jsonl (one unit: sid, sentence, excerpt, gemma, gemma_why, haiku, haiku_why) + <out>.html, a self-contained
annotation page (both model verdicts hidden until the human verdict is chosen; "download" exports the annotations
as JSON) + agreement statistics on stdout.

usage: python3 eval/judge_calibration.py --reports reports/judge_prose_tx_X.json ... --n 300 --out reports/judge_calib
"""
import argparse
import collections
import html
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from distill.haiku_list_targets import haiku  # noqa: E402
from eval.judge_prose_tx import PROMPT, excerpt  # noqa: E402
from summarizer.ingest import parse_line  # noqa: E402

TX = {"moneyshow": "data/moneyshow/transcripts", "ivod": "data/v2/transcripts", "alimeeting": "data/alimeeting/transcripts"}
SYSTEM = "你是嚴格的事實查核員。只輸出要求的 JSON。使用台灣繁體中文。"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", nargs="*", default=[])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--per-verdict", default="supported:0.4,contradicted:0.3,unsupported:0.3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cwd", default=os.path.expanduser("~/.cache/ms-tools/haiku_cwd"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--html-only", action="store_true")
    a = ap.parse_args()
    if a.html_only:
        html_page([json.loads(l) for l in open(a.out + ".jsonl", encoding="utf-8")], a.out + ".html")
        return
    pool = collections.defaultdict(list)
    for f in a.reports:
        for r in json.load(open(f, encoding="utf-8"))["rows"]:
            if r.get("verdict") in ("supported", "contradicted", "unsupported"):
                pool[r["verdict"]].append({"report": os.path.basename(f), "sid": r["id"], "sentence": r["sentence"],
                                           "gemma": r["verdict"], "gemma_why": r.get("why", "")})
    rng = random.Random(a.seed)
    units = []
    for kv in a.per_verdict.split(","):
        k, frac = kv.split(":")
        rng.shuffle(pool[k])
        units += pool[k][:round(a.n * float(frac))]
    rng.shuffle(units)
    lines_cache = {}

    def one(u):
        sid = u["sid"]
        if sid not in lines_cache:
            d = TX[sid.split("_")[0]]
            lines_cache[sid] = [parse_line(l) for l in open(os.path.join(d, sid + ".txt"), encoding="utf-8") if l.strip()]
        ex = excerpt(u["sentence"], lines_cache[sid])
        u["excerpt"] = ex or ""
        if not ex:
            u["haiku"], u["haiku_why"] = "uncited", ""
            return u
        reply, cost = haiku(a.cwd, PROMPT.format(excerpt=ex, sentence=u["sentence"]), system=SYSTEM)
        u["cost_usd"] = cost
        found = re.findall(r"\{[^{}]*\"verdict\"[^{}]*\}", reply)
        try:
            v = json.loads(found[-1])
            u["haiku"], u["haiku_why"] = v.get("verdict", "unparsed"), v.get("why", "")
        except (IndexError, json.JSONDecodeError):
            u["haiku"], u["haiku_why"] = "unparsed", reply[:200]
        return u
    units = list(ThreadPoolExecutor(a.workers).map(one, units))
    with open(a.out + ".jsonl", "w", encoding="utf-8") as f:
        for i, u in enumerate(units):
            u["n"] = i
            f.write(json.dumps(u, ensure_ascii=False) + "\n")
    ok = [u for u in units if u["haiku"] in ("supported", "contradicted", "unsupported")]
    agree = sum(u["haiku"] == u["gemma"] for u in ok)
    print(f"{len(units)} units, haiku parsed {len(ok)}, agreement {agree}/{len(ok)} = {agree / max(1, len(ok)):.2f}, "
          f"haiku cost ${sum(u.get('cost_usd', 0) for u in units):.2f}")
    conf = collections.Counter((u["gemma"], u["haiku"]) for u in ok)
    print("gemma -> haiku:", dict(conf))
    html_page(units, a.out + ".html")


def html_page(units, path):
    items = []
    for u in units:
        items.append(f"""<div class=u id=u{u['n']}><div class=h>#{u['n']} · {html.escape(u['sid'])}</div>
<pre class=ex>{html.escape(u['excerpt'])}</pre><p class=s>{html.escape(u['sentence'])}</p>
<div class=r>{''.join(f'<label><input type=radio name=v{u["n"]} value={v} onchange="ans({u["n"]},this.value)">{v}</label>' for v in ('supported', 'contradicted', 'unsupported'))}</div>
<div class=m id=m{u['n']} hidden>Gemma: <b>{u['gemma']}</b> — {html.escape(u['gemma_why'])}<br>Haiku: <b>{u['haiku']}</b> — {html.escape(u['haiku_why'])}{('<br>Sonnet: <b>' + u['sonnet'] + '</b> — ' + html.escape(u.get('sonnet_why', ''))) if u.get('sonnet') else ''}</div></div>""")
    data = json.dumps([{k: u[k] for k in ("n", "sid", "gemma", "haiku", "sonnet") if k in u} for u in units], ensure_ascii=False)
    page = f"""<!doctype html><meta charset=utf-8><title>Judge calibration</title><style>
body{{font-family:sans-serif;max-width:900px;margin:auto;padding:16px}} .u{{border:1px solid #ccc;padding:10px;margin:12px 0}}
.ex{{white-space:pre-wrap;font-size:12px;max-height:260px;overflow:auto;background:#f6f6f6;padding:6px}} .s{{font-size:16px}}
.r label{{margin-right:16px}} .m{{margin-top:6px;font-size:13px;color:#444}} #bar{{position:sticky;top:0;background:#fff;padding:8px 0}}</style>
<div id=bar><b id=cnt>0 / {len(units)}</b> annotated · <button onclick=dl()>download annotations</button>
<span id=stat></span></div>{''.join(items)}
<script>const D={data};const A=JSON.parse(localStorage.getItem('calib')||'{{}}');
for(const k in A){{const e=document.querySelector(`input[name=v${{k}}][value=${{A[k]}}]`);if(e){{e.checked=true;document.getElementById('m'+k).hidden=false}}}}
function ans(n,v){{A[n]=v;localStorage.setItem('calib',JSON.stringify(A));document.getElementById('m'+n).hidden=false;stat()}}
function stat(){{let g=0,h=0,s=0,t=0;for(const k in A){{t++;const u=D[k];if(u.gemma==A[k])g++;if(u.haiku==A[k])h++;if((u.sonnet||u.haiku)==A[k])s++}}
document.getElementById('cnt').textContent=t+' / '+D.length;document.getElementById('stat').textContent=t?` · agree with you: Gemma ${{(100*g/t).toFixed(0)}} % · Haiku ${{(100*h/t).toFixed(0)}} % · Sonnet-arbitrated ${{(100*s/t).toFixed(0)}} %`:''}}
function dl(){{const b=new Blob([JSON.stringify(A)],{{type:'application/json'}});const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='judge_calib_annotations.json';a.click()}}stat()</script>"""
    open(path, "w", encoding="utf-8").write(page)


if __name__ == "__main__":
    main()
