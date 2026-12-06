import os
"""Live results page for the Bonsai-2 one-pass CPU sweep (tailnet, port 8324). Rebuilt on every request
from reports/ and runs/student/; /s/<arm>/<sid> shows one summary with its judged contradictions."""
import glob, html, json, os, re, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
os.chdir("/home/luigi/meeting-summarizer")
DOMS = [("msdev", "MS-dev (MoneyShow, zh-TW, long)"), ("q12", "IVOD q12 (zh-TW, long)"), ("ali20", "AliMeeting ali20 (zh)")]
ARMS = [("bonsai2b1p", "Bonsai-2 2B one-pass"), ("bonsai4b1p", "Bonsai-2 4B one-pass"), ("bonsai9b1p", "Bonsai-2 9B one-pass"),
        ("e2bv1", "E2B v1 agent"), ("e2bOPD", "E2B v2 agent"), ("e4bv1", "E4B v1 agent"), ("e4bOPD", "E4B v2 agent")]
CSS = """:root{--bg:#fff;--fg:#1a1a1a;--mut:#666;--bd:#ddd;--hd:#f4f4f6;--bad:#c0392b;--ok:#1e8449}
@media(prefers-color-scheme:dark){:root{--bg:#16171a;--fg:#e6e6e6;--mut:#999;--bd:#333;--hd:#202227;--bad:#ff7b6b;--ok:#6fd08c}}
body{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1100px;padding:16px}
table{border-collapse:collapse;width:100%;margin:8px 0 24px;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid var(--bd);padding:5px 8px;text-align:right}th{background:var(--hd)}td:first-child,th:first-child{text-align:left}
a{color:inherit}.mut{color:var(--mut)}.bad{color:var(--bad)}pre{white-space:pre-wrap;background:var(--hd);padding:12px;border-radius:6px}
.wrap{overflow-x:auto}"""

def J(p):
    try: return json.load(open(p))
    except Exception: return None

def tx_rate(p):
    d = J(p)
    if not d: return None
    r = d["rows"]; return sum(x["verdict"] == "contradicted" for x in r) / max(1, len(r))

def speeds(arm, dom):
    fs = sorted(glob.glob(f"runs/student/s5-{dom}-{arm}/*.json")); pp = dc = pt = ct = w = 0; n = 0
    for f in fs:
        d = J(f); t = (d or {}).get("timings")
        if not t: continue
        n += 1; pp += t["prompt_n"]; pt += t["prompt_ms"]; dc += t["predicted_n"]; ct += t["predicted_ms"]; w += d.get("wall", 0)
    if not n: return None
    return dict(n=n, pp=pp / pt * 1000, dec=dc / ct * 1000, ptok=pp / n, otok=dc / n, wall=w / n / 60)

def rss():
    out = {}
    for l in open("reports/bonsai2b_onepass.txt", errors="ignore"):
        m = re.search(r"(\w+) peak RSS VmHWM:\s+(\d+)", l)
        if m: out[f"bonsai{m[1]}1p"] = int(m[2]) / 1048576
    return out

def page():
    R = rss(); h = [f"<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width'><title>Bonsai One-Pass</title><style>{CSS}</style>",
         "<h1>Bonsai-2 ternary one-pass vs reading agent</h1><p class=mut>RTX 3060 12 GB (training-machine), PrismML fork 909f0ca, ctx 262144, KV q4_0, FA. "
         "Coverage = fraction of gold points (Gemma-31B judge (old arms); <b>GLM-5.3 columns</b> = all arms re-judged by OpenCode Go beam-free (comparable; per-session cells show GLM-5.3 coverage)); contr. = contradicted sentences vs transcript. Auto-refresh 5 min.</p>"]
    h.append("<h2>Resources</h2><div class=wrap><table><tr><th>Model</th><th>Peak RSS GB</th>" + "".join(f"<th>{d} prefill tok/s</th><th>decode tok/s</th><th>in tok</th><th>min/session</th>" for d, _ in DOMS) + "</tr>")
    for a, name in ARMS[:3]:
        h.append(f"<tr><td>{name}</td><td>{R.get(a, float('nan')):.2f}</td>")
        for d, _ in DOMS:
            s = speeds(a, d)
            h.append("".join(f"<td>{x}</td>" for x in ([f"{s['pp']:.0f}", f"{s['dec']:.1f}", f"{s['ptok']:.0f}", f"{s['wall']:.0f}"] if s else ["–"] * 4)))
        h.append("</tr>")
    h.append("</table></div>")
    for d, title in DOMS:
        split = J({"msdev": "data/split_msdev.json", "q12": "data/split_rt_quick12.json", "ali20": "data/split_ali20.json"}[d])["heldout"]
        h.append(f"<h2>{title}</h2><div class=wrap><table><tr><th>Arm</th><th>done</th><th>coverage</th><th>errors/session</th><th>contr. %</th><th>GLM-5.3 coverage</th><th>GLM-5.3 errors/session</th><th>GLM-5.3 contr. %</th>"
                 + "".join(f"<th>{s.split('_')[-1]}</th>" for s in split) + "</tr>")
        for a, name in ARMS:
            jp = J(f"reports/judge_prose_s5-{d}-{a}.json"); tr = tx_rate(f"reports/judge_prose_tx_s5-{d}-{a}.json")
            done = len(glob.glob(f"runs/student/s5-{d}-{a}/*.json"))
            if not jp and not done: continue
            per = {r["id"]: r["coverage"] for r in (jp or {}).get("rows", [])}
            cells = "".join(f"<td><a href='/s/{a}/{d}/{s}'>{per[s]:.2f}</a></td>" if s in per else
                            (f"<td><a href='/s/{a}/{d}/{s}'>·</a></td>" if os.path.exists(f"runs/student/s5-{d}-{a}/{s}.json") else "<td class=mut>–</td>") for s in split)
            h.append(f"<tr><td>{name}</td><td>{done}/{len(split)}</td><td>{jp['coverage']:.3f}</td><td>{jp['errors_per_session']:.1f}</td>" if jp else
                     f"<tr><td>{name}</td><td>{done}/{len(split)}</td><td>–</td><td>–</td>")
            h.append(f"<td>{tr*100:.1f}</td>" if tr is not None else "<td>–</td>")
            g = J(f"reports/judge_prose_glmgo_s5-{d}-{a}.json"); bt = tx_rate(f"reports/judge_prose_tx_glmgo_s5-{d}-{a}.json")
            h.append((f"<td><b>{g['coverage']:.3f}</b></td><td>{g['errors_per_session']:.1f}</td>" if g else "<td>–</td><td>–</td>")
                     + (f"<td><b>{bt*100:.1f}</b></td>" if bt is not None else "<td>–</td>"))
            if g: per = {r["id"]: r["coverage"] for r in g.get("rows", [])}
            cells = "".join(f"<td><a href='/s/{a}/{d}/{s}'>{per[s]:.2f}</a></td>" if s in per else
                            (f"<td><a href='/s/{a}/{d}/{s}'>·</a></td>" if os.path.exists(f"runs/student/s5-{d}-{a}/{s}.json") else "<td class=mut>–</td>") for s in split)
            h.append(cells + "</tr>")
        h.append("</table></div>")
    log = open("reports/bonsai2b_onepass.txt", errors="ignore").read()[-6000:] + "\n--- GLM-5.3 judge ---\n" + (open("reports/beam_judge.txt", errors="ignore").read() if os.path.exists("reports/beam_judge.txt") else "")
    h.append(f"<h2>Log</h2><pre>{html.escape(log)}</pre><script>setTimeout(()=>location.reload(),300000)</script>")
    return "".join(h)

def session(a, d, sid):
    c = J(f"runs/student/s5-{d}-{a}/{sid}.json") or {}
    tx = J(f"reports/judge_prose_tx_glmgo_s5-{d}-{a}.json") or J(f"reports/judge_prose_tx_s5-{d}-{a}.json") or {"rows": []}
    bad = [r for r in tx["rows"] if r["id"] == sid and r["verdict"] == "contradicted"]
    h = [f"<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width'><title>{sid}</title><style>{CSS}</style>",
         f"<p><a href='/'>← back</a></p><h1>{a} · {sid}</h1><p class=mut>{html.escape(json.dumps(c.get('timings', {})))}</p>",
         f"<h2>Contradicted ({len(bad)})</h2>"]
    h += [f"<p><span class=bad>{html.escape(r['sentence'])}</span><br><span class=mut>{html.escape(r.get('why', ''))}</span></p>" for r in bad]
    h.append(f"<h2>Summary</h2><pre>{html.escape(c.get('prose', '(none)'))}</pre>")
    return "".join(h)

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path=='/note10.png':
            b=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'note10_curve.png'),'rb').read()
            self.send_response(200); self.send_header('Content-Type','image/png'); self.end_headers(); self.wfile.write(b); return
        try:
            p = self.path.split("?")[0].split("/")
            body = session(*p[2:5]) if len(p) == 5 and p[1] == "s" else page()
            code = 200
        except Exception as e:
            body, code = f"<pre>{html.escape(repr(e))}</pre>", 500
        b = body.encode(); self.send_response(code); self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def log_message(self, *a): pass

ThreadingHTTPServer((sys.argv[1] if len(sys.argv) > 1 else "100.98.177.63", 8324), H).serve_forever()
