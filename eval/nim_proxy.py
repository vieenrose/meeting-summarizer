"""Local OpenAI-compatible proxy to NVIDIA NIM (2026-11-12, key ~/.secrets/nvidia_key; user allowed transcripts).
Keeps only standard fields (drops llama.cpp grammar etc.), keeps chat_template_kwargs,
generic user agent (no project name leaves the host);
retries 429/5xx."""
import json, os, sys, time, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BASE = "https://integrate.api.nvidia.com/v1"
KEY = open(os.path.expanduser("~/.secrets/nvidia_key")).read().strip()


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        p = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        p = {k: v for k, v in p.items() if k in ("model", "messages", "max_tokens", "temperature", "top_p", "seed", "chat_template_kwargs", "stop")}
        body = json.dumps(p).encode()
        for attempt in range(8):
            req = urllib.request.Request(BASE + "/chat/completions", data=body, headers={
                "Content-Type": "application/json", "Authorization": "Bearer " + KEY,
                "User-Agent": "python-client/1.0"})
            try:
                with urllib.request.urlopen(req, timeout=900) as r:
                    out, code = r.read(), 200
                break
            except urllib.error.HTTPError as e:
                out, code = e.read(), e.code
                if code not in (429, 500, 502, 503, 504):
                    break
            except Exception as e:
                out, code = json.dumps({"error": repr(e)}).encode(), 502
            time.sleep(min(60, 5 * 2 ** attempt))
        try:
            j = json.loads(out); c = j["choices"][0]
            print(code, c.get("finish_reason"), len(c["message"].get("content") or ""), j.get("usage"), flush=True)
        except Exception:
            print(code, out[:300], flush=True)
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)

    def log_message(self, *a): pass


ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 8710), H).serve_forever()
