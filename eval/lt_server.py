#!/usr/bin/env python3
"""OpenAI-compatible server on the real LiteRT graph (stock split-cache export) through mfa::Engine's C API.

Same request handling, sampling chain (repeat penalty, DRY, top-k, top-p, min-p, temperature, seed) and GBNF grammar
(xgrammar, check after an unconstrained draw) as eval/sim_int8_server.py, so eval/onepass_summary.py runs unchanged;
only the logits come from the .tflite files the phone runs (XNNPACK, CPU). One request at a time.

usage: MFA_PREFILL=128 python eval/lt_server.py --work WORK_DIR --lib libmfa.so --tok TOKENIZER_DIR --port 8801 --threads 8
"""
import argparse, ctypes, hashlib, json, os, re, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np, torch
import xgrammar as xg
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True); ap.add_argument("--lib", required=True); ap.add_argument("--tok", required=True)
ap.add_argument("--port", type=int, default=8801); ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--cache", default="", help="XNNPACK weight cache file")
ap.add_argument("--graph", default="", help="main graph (default WORK/model_quantized.tflite); a split-cache graph with GRAPH.ids "
                "gets its reduced lm_head scattered back to the full vocabulary by the engine (-inf elsewhere)")
ap.add_argument("--softcap", type=float, default=30.0, help="final logit softcap: the split-cache export omits Gemma's 30*tanh(x/30) (2026-11-20, KL vs HF 0.24 -> 0.01); 0 = off")
a = ap.parse_args()
torch.set_num_threads(1)
tok = AutoTokenizer.from_pretrained(a.tok)
STOP = sorted({tok.eos_token_id, tok.convert_tokens_to_ids("<turn|>")})

L = ctypes.CDLL(a.lib)
L.mfa_open.restype = ctypes.c_void_p
L.mfa_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p]
for f in ("mfa_vocab", "mfa_context"): getattr(L, f).argtypes = [ctypes.c_void_p]
L.mfa_prefill.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
L.mfa_step.restype = ctypes.POINTER(ctypes.c_float); L.mfa_step.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
E = L.mfa_open(a.work.encode(), (a.graph or os.path.join(a.work, "model_quantized.tflite")).encode(), 0, a.threads, a.cache.encode())
assert E, "engine failed to open"
V = L.mfa_vocab(E); CTX = L.mfa_context(E)


def step(t, pos):
    p = L.mfa_step(E, t, pos)
    if not p: raise RuntimeError("mfa_step failed")
    x = torch.from_numpy(np.ctypeslib.as_array(p, (V,)).copy())
    return a.softcap * torch.tanh(x / a.softcap) if a.softcap else x


pieces = tok.convert_ids_to_tokens(list(range(len(tok))))
BRK = [any(c in (p or "") for c in '\n:"*') for p in pieces] + [False] * max(0, V - len(pieces))
TI = xg.TokenizerInfo.from_huggingface(tok, vocab_size=V, stop_token_ids=STOP); COMP = xg.GrammarCompiler(TI, max_threads=4); GC = {}
LOCK = threading.Lock()
ESC = {"n": 10, "t": 9, "r": 13}


def neg_class(body):
    cps = []; i = 0
    while i < len(body):
        if body[i] == "\\":
            c = body[i + 1]
            if c in "xuU": n = {"x": 2, "u": 4, "U": 8}[c]; cps.append(int(body[i + 2:i + 2 + n], 16)); i += 2 + n
            else: cps.append(ESC.get(c, ord(c))); i += 2
        else: cps.append(ord(body[i])); i += 1
    assert "-" not in body.replace("\\-", ""), f"range inside a negated class is not handled: {body}"
    f = lambda v: f"\\x{v:02X}" if v < 256 else (f"\\u{v:04X}" if v < 65536 else f"\\U{v:08X}")
    out = []; lo = 0
    for v in sorted(set(cps)) + [0x110000]:
        if v > lo: out.append(f(lo) if v - 1 == lo else f"{f(lo)}-{f(v - 1)}")
        lo = v + 1
    return "[" + "".join(out) + "]"


def to_xg(g): return re.sub(r"\[\^((?:\\.|[^\]\\])*)\]", lambda k: neg_class(k.group(1)), g)


def compiled(g):
    h = hashlib.sha1(g.encode()).hexdigest()
    if h not in GC:
        if len(GC) > 64: GC.clear()
        GC[h] = COMP.compile_grammar(xg.Grammar.from_ebnf(to_xg(g), root_rule_name="root"))
    return GC[h]


def dry(hist, last_n, allowed):
    w = hist[-last_n:] if last_n > 0 else hist; n_ = len(w); out = {}
    if n_ < 2: return out
    lim = n_
    for i in range(n_):
        if BRK[w[n_ - 1 - i]]: lim = i; break
    if lim < allowed: return out
    last = w[n_ - 1]
    for j in range(n_ - 1):
        if w[j] != last: continue
        n = 1
        while n < lim and j - n >= 0 and w[j - n] == w[n_ - 1 - n]: n += 1
        if n >= allowed and n > out.get(w[j + 1], 0): out[w[j + 1]] = n
    return out


def chain(lg, hist, b, gen):
    lg = lg.clone()
    lb = b.get("logit_bias") or []   # 2026-11-28 llama.cpp shape [[tok, false|bias]] (min-length decoding bans <turn|>/<eos>)
    for t, v in (lb.items() if isinstance(lb, dict) else lb):
        lg[int(t)] = float("-inf") if v is False else lg[int(t)] + float(v)
    rp, rn = float(b.get("repeat_penalty", 1.0)), int(b.get("repeat_last_n", 64))
    if rp != 1.0 and rn and hist:
        ix = torch.tensor(sorted(set(hist[-rn:]))); v = lg[ix]; lg[ix] = torch.where(v > 0, v / rp, v * rp)
    dm = float(b.get("dry_multiplier", 0.0))
    if dm > 0:
        base, al = float(b.get("dry_base", 1.75)), int(b.get("dry_allowed_length", 2))
        for t, n in dry(hist, int(b.get("dry_penalty_last_n", -1)), al).items(): lg[t] -= dm * base ** min(n - al, 60)
    v, ix = lg.topk(int(b.get("top_k", 40)) or lg.numel())
    p = torch.softmax(v, 0); k = int((p.cumsum(0) < float(b.get("top_p", 0.95))).sum()) + 1; v, ix = v[:k], ix[:k]
    p = torch.softmax(v, 0); keep = p >= float(b.get("min_p", 0.05)) * p[0]; v, ix = v[keep], ix[keep]
    t = float(b.get("temperature", 0.8))
    if t <= 0 or len(ix) == 1: return int(ix[0])
    return int(ix[torch.multinomial(torch.softmax(v / t, 0), 1, generator=gen)])


def template(b):
    return tok.apply_chat_template(b["messages"], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=bool((b.get("chat_template_kwargs") or {}).get("enable_thinking", False)))


def generate(b):
    t0 = time.time()
    text = b["prompt"] if "prompt" in b else template(b)   # "prompt" = raw /completion request (llama.cpp shape)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    seed = int(b.get("seed", -1)); gen = torch.Generator().manual_seed(seed if seed >= 0 else int(time.time() * 1e3) % 2 ** 31)
    mt = int(b.get("n_predict") or b.get("max_tokens") or 4096); gm = xg.GrammarMatcher(compiled(b["grammar"])) if b.get("grammar") else None
    bm = xg.allocate_token_bitmask(1, V) if gm else None
    mt = min(mt, CTX - len(ids))
    if mt <= 0: raise ValueError(f"prompt of {len(ids)} tokens, context {CTX}")
    arr = (ctypes.c_int * len(ids))(*ids)
    reused = L.mfa_prefill(E, arr, len(ids))
    if reused < 0: raise RuntimeError("mfa_prefill failed")
    pos = len(ids) - 1; lg = step(ids[-1], pos); pos += 1
    t1 = time.time(); hist = list(ids[-1024:]); out = []; fin = "length"; rej = 0
    while len(out) < mt:
        t = chain(lg, hist, b, gen)
        if gm:
            gm.fill_next_token_bitmask(bm); ok = lg.clone(); xg.apply_token_bitmask_inplace(ok[None], bm)
            if not torch.isfinite(ok[t]): t = chain(ok, hist, b, gen); rej += 1
        if t in STOP: fin = "stop"; break
        out.append(t); hist.append(t)
        if gm: assert gm.accept_token(t), f"grammar rejected an allowed token {t}"
        if pos >= CTX: fin = "length"; break
        lg = step(t, pos); pos += 1
    t2 = time.time()
    return {"choices": [{"index": 0, "message": {"role": "assistant", "content": tok.decode(out, skip_special_tokens=True)}, "finish_reason": fin}],
            "usage": {"prompt_tokens": len(ids), "completion_tokens": len(out), "total_tokens": len(ids) + len(out)},
            "timings": {"prompt_n": len(ids) - reused, "cache_n": reused, "prompt_ms": 1e3 * (t1 - t0), "predicted_n": len(out),
                        "predicted_ms": 1e3 * (t2 - t1), "grammar_redraws": rej}}


class H(BaseHTTPRequestHandler):
    def log_message(self, *x): pass

    def send(self, code, obj):
        d = json.dumps(obj, ensure_ascii=False).encode(); self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)

    def do_GET(self):
        self.send(200, {"object": "list", "data": [{"id": "litert", "object": "model"}]})

    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        try:
            if self.path.rstrip("/").endswith("/apply-template"):
                return self.send(200, {"prompt": template(b)})
            with LOCK: r = generate(b)
            u = r["usage"]; tm = r["timings"]
            print(f"prompt {u['prompt_tokens']} tok (reused {tm['cache_n']}) {tm['prompt_ms'] / 1e3:.0f}s | reply {u['completion_tokens']} tok "
                  f"{tm['predicted_ms'] / 1e3:.0f}s {r['choices'][0]['finish_reason']} redraws {tm['grammar_redraws']}", flush=True)
            if self.path.rstrip("/").endswith("/completion"):
                r = {"content": r["choices"][0]["message"]["content"], "tokens_predicted": u["completion_tokens"],
                     "stop_type": "eos" if r["choices"][0]["finish_reason"] == "stop" else "limit", "timings": tm}
            self.send(200, r)
        except Exception as e:
            print("ERROR", repr(e)[:300], flush=True); self.send(500, {"error": repr(e)[:500]})


print(f"litert ready on :{a.port} | {a.work} | {a.graph or 'model_quantized.tflite'} | vocab {V} ctx {CTX} threads {a.threads}", flush=True)
ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
