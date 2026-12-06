"""Local OpenAI-compatible proxy to OpenCode Go (judge use only; keeps credentials out of the judge
code). Adds the key (~/.secrets/opencode_key), a stable x-opencode-session per run and our user agent;
drops chat_template_kwargs; widens max_tokens since Go judges (e.g. beam-free) reason before answering;
retries 429/5xx."""
import json, os, sys, time, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BASE = "https://opencode.ai/inference/go/openai/v1"
KEY = open(os.path.expanduser("~/.secrets/opencode_key")).read().strip()
SESSION = f"voxsum-judge-{int(time.time())}"
MIN_TOKENS = int(os.environ.get("GO_MIN_TOKENS", "12000"))


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        p = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        p.pop("chat_template_kwargs", None)
        p["max_tokens"] = max(p.get("max_tokens") or 0, MIN_TOKENS)
        if os.environ.get("GO_EFFORT"): p["reasoning_effort"] = os.environ["GO_EFFORT"]
        body = json.dumps(p).encode()
        for attempt in range(8):
            req = urllib.request.Request(BASE + "/chat/completions", data=body, headers={
                "Content-Type": "application/json", "Authorization": "Bearer " + KEY,
                "User-Agent": "voxsum-judge/1.0", "x-opencode-session": SESSION})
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
