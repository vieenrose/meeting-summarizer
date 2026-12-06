import json, sys, threading, torch
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from transformers import AutoModelForCausalLM, AutoTokenizer
MD = "/home/luigi/.cache/v8_exp1a/merged_bf16"
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8872
tok = AutoTokenizer.from_pretrained(MD)
model = AutoModelForCausalLM.from_pretrained(MD, dtype=torch.bfloat16, device_map="cuda:0").eval()
lock = threading.Lock()
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        self._send({"object": "list", "data": [{"id": "bolt", "object": "model"}]})
    def do_POST(self):
        n = int(self.headers["Content-Length"]); req = json.loads(self.rfile.read(n))
        ids = tok.apply_chat_template(req["messages"], add_generation_prompt=True, return_tensors="pt", return_dict=True).to("cuda:0")
        with lock, torch.no_grad():
            out = model.generate(**ids, max_new_tokens=int(req.get("max_tokens", 320)), do_sample=True,
                                 temperature=float(req.get("temperature", 0.2)), top_p=float(req.get("top_p", 0.95)), top_k=int(req.get("top_k", 40)))
        text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        self._send({"object": "chat.completion", "model": "bolt", "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}]})
print("READY", PORT, flush=True)
ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
