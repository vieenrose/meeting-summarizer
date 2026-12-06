"""OpenAI proxy in front of `litert-lm serve` for the realtime harness.

litert-lm serve only reads `max_completion_tokens`, ignores `stop`, and always reports
finish_reason "stop". A small model then rambles past NEXT to the end of the context and the
harness appends another NEXT to the history. This proxy streams from the server, cuts at the
first stop string, maps max_tokens, and reports finish_reason and token counts.

    python3 eval/litert_proxy.py --upstream http://127.0.0.1:9380 --port 9379 --tokenizer <ckpt>
"""
import argparse, json, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import requests
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--upstream", default="http://127.0.0.1:9380")
ap.add_argument("--port", type=int, default=9379)
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--llama-defaults", action="store_true")
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.tokenizer)


def complete(body):
    stops = body.pop("stop", None) or []
    stops = [stops] if isinstance(stops, str) else stops
    limit = body.pop("max_tokens", None) or body.get("max_completion_tokens")
    fwd = {k: body[k] for k in ("model", "messages", "temperature", "top_p", "top_k", "seed") if k in body}
    if a.llama_defaults:                               # llama-server samples with top_k 40 / top_p 0.95 by default
        fwd.setdefault("top_k", 40); fwd.setdefault("top_p", 0.95)
    fwd.update(stream=True, **({"max_completion_tokens": limit} if limit else {}))
    text, n, reason = "", 0, "length"
    with requests.post(a.upstream + "/v1/chat/completions", json=fwd, stream=True, timeout=1800) as r:
        for line in r.iter_lines(delimiter=b"\n"):   # not splitlines(): content may hold U+2028
            line = line.decode().rstrip("\r")
            if not line or not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ch = json.loads(line[6:])["choices"][0]
            text += ch.get("delta", {}).get("content") or ""
            n += bool(ch.get("delta", {}).get("content"))
            hit = [text.index(s) for s in stops if s in text]
            if hit:
                text, reason = text[:min(hit)], "stop"
                break                                  # closing the stream cancels the rest
            if ch.get("finish_reason"):
                reason = "length" if limit and n >= limit else "stop"
    prompt_n = len(tok.encode(tok.apply_chat_template(body["messages"], add_generation_prompt=True, tokenize=False), add_special_tokens=False))
    return {"object": "chat.completion", "created": int(time.time()), "model": body.get("model"),
            "choices": [{"index": 0, "finish_reason": reason,
                         "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": prompt_n, "completion_tokens": len(tok.encode(text, add_special_tokens=False))}}


class H(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code); self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        r = requests.get(a.upstream + self.path.replace("/v1/v1", "/v1"), timeout=60)
        self._send(r.status_code, r.json())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        try:
            self._send(200, complete(body))
        except Exception as e:
            self._send(500, {"error": str(e)})

    def log_message(self, *args):
        pass


ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
