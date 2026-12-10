#!/usr/bin/env python3
"""Mode-scoped OpenAI-compatible LiteRT server for Prime8 with the BRIEF_500 v3 guard (PR #10 mfa5_v8).

Drives libmfa_parity.so (mfa_capi_v3_shim.cc; build with build_shim.sh) on the real .tflite graph, CPU only.
At start-up it extracts the SentencePiece pieces + special/byte_fallback flags of --tok deterministically
(mfa_vocab.export_vocab) and uploads them with set_vocab_text_pieces(). Per request:

  SUMMARY_BRIEF_500 -> make_brief500_v3_config()  (v3 guard: max_h2=3, frame clone, [446,488] ramp, +18 tail,
                       hard stop 496, 5-CJK duplicate block, DRY 0.8/1.75/2/128 + statutory breakers)
  TITLE             -> plain TITLE config (newline stop, no v3, no DRY)
  RAG_QA            -> plain RAG config   (no guard at all)

Mode = body["task_mode"|"mode"] (BRIEF|SUMMARY_BRIEF_500, TITLE, RAG|RAG_QA|ASKENGINE) else prompt markers
("[任務: 精簡執行簡報500字]", "[任務: 全場會議標題" / "只輸出標題"), else RAG. Endpoints: POST /v1/chat/completions,
/completion, /apply-template; GET /v1/models, /health. One request at a time. `body["guard_v3"]=false` runs BRIEF
with the legacy guards (A/B only). No GBNF grammar, no logit_bias (reported in `_ignored`).

  --deterministic : temperature 0 / top_k 1 / seed 0 and MFA_NO_REUSE=1 (full engine reset every request)
Env: OMP_NUM_THREADS / --threads cap CPU; LD_LIBRARY_PATH must contain liblitert-lm.so's directory (rpath is set).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mfa_capi as M  # noqa: E402
import mfa_vocab  # noqa: E402

BRIEF_MARK = "[任務: 精簡執行簡報500字]"
TITLE_MARKS = ("[任務: 全場會議標題", "只輸出標題")
_MODE_ALIASES = {"BRIEF": M.MODE_BRIEF, "SUMMARY_BRIEF_500": M.MODE_BRIEF, "TITLE": M.MODE_TITLE,
                 "RAG": M.MODE_RAG, "RAG_QA": M.MODE_RAG, "ASKENGINE": M.MODE_RAG}


def detect_mode(body: dict, text: str) -> int:
    explicit = str(body.get("task_mode") or body.get("mode") or "").upper()
    if explicit:
        if explicit not in _MODE_ALIASES:
            raise ValueError(f"unknown task_mode {explicit!r}")
        return _MODE_ALIASES[explicit]
    if BRIEF_MARK in text:
        return M.MODE_BRIEF
    if any(m in text for m in TITLE_MARKS):
        return M.MODE_TITLE
    return M.MODE_RAG


class Server:
    def __init__(self, args):
        from transformers import AutoTokenizer
        self.a = args
        self.tok = AutoTokenizer.from_pretrained(args.tok)
        self.eos = self.tok.eos_token_id
        turn = self.tok.convert_tokens_to_ids("<turn|>") if "<turn|>" in self.tok.get_vocab() else None
        self.stops = sorted({x for x in (self.eos, turn) if x is not None and x >= 0})
        self.lib = M.Lib(args.lib)
        self.eng = M.Engine(self.lib, args.work, args.graph or os.path.join(args.work, "model_quantized.tflite"),
                            args.threads, args.cache)
        # Harness stops must be a superset of the engine default stop set (P1-1).
        self.stops = sorted(set(self.stops) | set(self.eng.get_stops()))
        pieces, texts, flags = mfa_vocab.export_vocab(self.tok, self.eng.vocab)
        self.eng.set_vocab_text_pieces(pieces, texts, flags)
        self.vocab_fp = mfa_vocab.fingerprint(pieces, texts, flags)
        self.lock = threading.Lock()

    def template(self, b):
        return self.tok.apply_chat_template(
            b["messages"], tokenize=False, add_generation_prompt=True,
            enable_thinking=bool((b.get("chat_template_kwargs") or {}).get("enable_thinking", False)))

    def generate(self, b: dict) -> dict:
        a = self.a
        if a.deterministic:
            b = dict(b, temperature=0.0, top_k=1, seed=0)
            os.environ["MFA_NO_REUSE"] = "1"
        text = b["prompt"] if "prompt" in b else self.template(b)
        mode = detect_mode(b, text)
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        mt = int(b.get("n_predict") or b.get("max_tokens") or (512 if mode == M.MODE_BRIEF else 256))
        mt = min(mt, self.eng.context - len(ids) - 1)
        if mt <= 0:
            raise ValueError(f"prompt of {len(ids)} tokens, context {self.eng.context}")
        use_v3 = bool(b.get("guard_v3", True)) and not a.no_brief_v3
        seed = int(b.get("seed", -1))
        seed = seed if seed >= 0 else int(time.time() * 1e3) % 2**31
        ignored = [k for k in ("grammar", "logit_bias") if b.get(k)]
        out, st = self.eng.generate(
            mode, ids, use_v3=use_v3, max_new=mt, temp=float(b.get("temperature", 0.0 if a.default_greedy else 0.8)),
            top_k=int(b.get("top_k", 1 if a.default_greedy else 40)), top_p=float(b.get("top_p", 0.95)), seed=seed,
            eos=self.eos, stops=self.stops, softcap=a.softcap)
        if out and out[-1] in self.stops:
            out = out[:-1]  # strip trailing stop token even if not flagged special (would leak its piece)
        content = self.tok.decode(out, skip_special_tokens=True)
        fin = "stop" if st.reason.decode() == "stop" else "length"
        return {
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": fin}],
            "usage": {"prompt_tokens": len(ids), "completion_tokens": len(out), "total_tokens": len(ids) + len(out)},
            "timings": {"prompt_n": st.prefilled, "cache_n": st.reused, "prompt_ms": 1e3 * st.prefill_s,
                        "predicted_n": len(out), "predicted_ms": 1e3 * st.decode_s},
            "_meta": {"mode": M.MODE_NAMES[mode], "guard_v3": bool(st.v3_enabled), "softcap": bool(st.softcap_applied),
                      "stop_reason": st.reason.decode(), "vocab_text_set": self.eng.text_set,
                      "vocab_fp": self.vocab_fp[:16], "_ignored": ignored},
        }


def make_handler(srv: Server):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *x): pass

        def send(self, code, obj):
            d = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(d)))
            self.end_headers()
            self.wfile.write(d)

        def do_GET(self):
            if self.path.rstrip("/").endswith("/health"):
                return self.send(200, {"status": "ok", "vocab_text_set": srv.eng.text_set, "vocab_fp": srv.vocab_fp[:16],
                                       "context": srv.eng.context})
            self.send(200, {"object": "list", "data": [{"id": "litert-v8-guardv3", "object": "model"}]})

        def do_POST(self):
            try:
                b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path.rstrip("/").endswith("/apply-template"):
                    return self.send(200, {"prompt": srv.template(b)})
                with srv.lock:
                    r = srv.generate(b)
                m, u, tm = r["_meta"], r["usage"], r["timings"]
                print(f"mode={m['mode']} v3={'ON' if m['guard_v3'] else 'off'} | prompt {u['prompt_tokens']} tok "
                      f"(reused {tm['cache_n']}) {tm['prompt_ms'] / 1e3:.0f}s | reply {u['completion_tokens']} tok "
                      f"{tm['predicted_ms'] / 1e3:.0f}s {m['stop_reason']}", flush=True)
                if self.path.rstrip("/").endswith("/completion"):
                    r = {"content": r["choices"][0]["message"]["content"], "tokens_predicted": u["completion_tokens"],
                         "stop_type": "eos" if r["choices"][0]["finish_reason"] == "stop" else "limit",
                         "timings": tm, "_meta": m}
                self.send(200, r)
            except M.ContractError as e:
                print("CONTRACT", e, flush=True)
                self.send(409, {"error": str(e)})
            except (ValueError, KeyError, json.JSONDecodeError) as e:
                self.send(400, {"error": repr(e)[:500]})
            except Exception as e:  # noqa: BLE001
                print("ERROR", repr(e)[:300], flush=True)
                self.send(500, {"error": repr(e)[:500]})
    return H


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, help="dir with embedder/per_layer/aux .tflite + tokenizer")
    ap.add_argument("--graph", default="", help="main (split-cache) graph; default WORK/model_quantized.tflite")
    ap.add_argument("--tok", required=True, help="HF tokenizer dir (Gemma-4)")
    ap.add_argument("--lib", default=os.environ.get("MFA_PARITY_LIB", M.DEFAULT_LIB))
    ap.add_argument("--cache", default="", help="XNNPACK weight cache file")
    ap.add_argument("--port", type=int, default=8865)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--softcap", type=float, default=30.0, help="final logit softcap, 0 = off (the export has none)")
    ap.add_argument("--deterministic", action="store_true", help="temp 0 / top_k 1 / seed 0, MFA_NO_REUSE=1")
    ap.add_argument("--default-greedy", action="store_true", help="greedy when the request gives no sampling params")
    ap.add_argument("--no-brief-v3", action="store_true", help="A/B: run BRIEF with the legacy guards")
    a = ap.parse_args(argv)
    if a.port in (8831, 8832, 8833, 8834, 8851, 8871):
        ap.error(f"port {a.port} is reserved (production servers)")
    return a


def main(argv=None):
    a = parse_args(argv)
    srv = Server(a)
    httpd = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(srv))
    print(f"litert v8 guardv3 ready on :{a.port} | vocab {srv.eng.vocab} ctx {srv.eng.context} threads {a.threads} "
          f"vocab_fp {srv.vocab_fp[:16]} deterministic={a.deterministic}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        srv.eng.close()


if __name__ == "__main__":
    main()
