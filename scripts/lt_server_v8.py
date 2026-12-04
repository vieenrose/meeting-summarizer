#!/usr/bin/env python3
"""Mode-scoped OpenAI-compatible LiteRT server for v8 (mfa5_v8 + [446, 488] period-EOS & DRY guards).

Strictly activates the [446, 488] period-EOS logit ramp, <=6-stamp non-comma [mm:ss] FSM,
and DRY repetition breaker ONLY for TaskMode::SUMMARY_BRIEF_500 requests; leaves TITLE
and RAG_QA / AskEngine requests completely unguarded (guard=OFF).
"""
import argparse
import ctypes
import hashlib
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
import torch
import xgrammar as xg
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True)
ap.add_argument("--lib", required=True)
ap.add_argument("--tok", required=True)
ap.add_argument("--port", type=int, default=8842)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--cache", default="", help="XNNPACK weight cache file")
ap.add_argument("--graph", default="", help="main graph (default WORK/model_quantized.tflite)")
ap.add_argument("--softcap", type=float, default=30.0, help="final logit softcap (0 = off)")
ap.add_argument("--brief-dry-multiplier", type=float, default=0.8, help="DRY multiplier for BRIEF mode")
ap.add_argument("--brief-dry-base", type=float, default=1.75)
ap.add_argument("--brief-dry-allowed", type=int, default=2)
a = ap.parse_args()

torch.set_num_threads(1)
tok = AutoTokenizer.from_pretrained(a.tok)
EOS_ID = tok.eos_token_id
TURN_ID = tok.convert_tokens_to_ids("<turn|>")
STOP = sorted({x for x in (EOS_ID, TURN_ID) if x is not None and x >= 0})

L = ctypes.CDLL(a.lib)
L.mfa_open.restype = ctypes.c_void_p
L.mfa_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p]
for f in ("mfa_vocab", "mfa_context"):
    getattr(L, f).argtypes = [ctypes.c_void_p]
L.mfa_prefill.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
L.mfa_step.restype = ctypes.POINTER(ctypes.c_float)
L.mfa_step.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]

E = L.mfa_open(
    a.work.encode(),
    (a.graph or os.path.join(a.work, "model_quantized.tflite")).encode(),
    0,
    a.threads,
    a.cache.encode(),
)
assert E, "engine failed to open"
V = L.mfa_vocab(E)
CTX = L.mfa_context(E)


def step(t, pos):
    p = L.mfa_step(E, t, pos)
    if not p:
        raise RuntimeError("mfa_step failed")
    x = torch.from_numpy(np.ctypeslib.as_array(p, (V,)).copy())
    return a.softcap * torch.tanh(x / a.softcap) if a.softcap else x


pieces = [tok.decode([i], skip_special_tokens=False) if i < len(tok) else "" for i in range(V)]
raw_pieces = tok.convert_ids_to_tokens(list(range(len(tok))))
BRK = [
    any(c in (p or "") or c in (rp or "") for c in '\n:"*[|]')
    for p, rp in zip(pieces[: len(tok)], raw_pieces)
] + [False] * max(0, V - len(tok))

# Precompute token subsets for <=6-stamp non-comma [mm:ss] TimestampFsm
OPEN_BRACKET_IDS = [i for i, p in enumerate(pieces) if "[" in p]
BRACKET_BODY_IDS = [i for i, p in enumerate(pieces) if p and not p.isdigit() and p not in (":", "]")]
# Valid tokens inside bracket: digits, ':', ']', or combinations like '12', '34]', ':05', etc.
# We check exact piece validity dynamically when in_bracket or containing '['.

TI = xg.TokenizerInfo.from_huggingface(tok, vocab_size=V, stop_token_ids=STOP)
COMP = xg.GrammarCompiler(TI, max_threads=4)
GC = {}
LOCK = threading.Lock()
ESC = {"n": 10, "t": 9, "r": 13}


def neg_class(body):
    cps = []
    i = 0
    while i < len(body):
        if body[i] == "\\":
            c = body[i + 1]
            if c in "xuU":
                n = {"x": 2, "u": 4, "U": 8}[c]
                cps.append(int(body[i + 2 : i + 2 + n], 16))
                i += 2 + n
            else:
                cps.append(ESC.get(c, ord(c)))
                i += 2
        else:
            cps.append(ord(body[i]))
            i += 1
    assert "-" not in body.replace("\\-", ""), f"range inside a negated class is not handled: {body}"
    f = lambda v: f"\\x{v:02X}" if v < 256 else (f"\\u{v:04X}" if v < 65536 else f"\\U{v:08X}")
    out = []
    lo = 0
    for v in sorted(set(cps)) + [0x110000]:
        if v > lo:
            out.append(f(lo) if v - 1 == lo else f"{f(lo)}-{f(v - 1)}")
        lo = v + 1
    return "[" + "".join(out) + "]"


def to_xg(g):
    return re.sub(r"\[\^((?:\\.|[^\]\\])*)\]", lambda k: neg_class(k.group(1)), g)


def compiled(g):
    h = hashlib.sha1(g.encode()).hexdigest()
    if h not in GC:
        if len(GC) > 64:
            GC.clear()
        GC[h] = COMP.compile_grammar(xg.Grammar.from_ebnf(to_xg(g), root_rule_name="root"))
    return GC[h]


def detect_task_mode(b: dict, text: str) -> str:
    explicit = str(b.get("task_mode") or b.get("mode") or "").upper()
    if explicit in ("SUMMARY_BRIEF_500", "BRIEF"):
        return "BRIEF"
    if explicit == "TITLE":
        return "TITLE"
    if explicit in ("RAG_QA", "RAG", "ASKENGINE"):
        return "RAG"
    if "[任務: 精簡執行簡報500字]" in text:
        return "BRIEF"
    if "[任務: 全場會議標題" in text or "只輸出標題" in text:
        return "TITLE"
    return "RAG"


def ends_with_sentence_period(s: str) -> bool:
    s = s.rstrip(" \t\r\n\"')」』”）")
    if not s:
        return False
    return s[-1] in (".", "!", "?", "。", "！", "？")


class TimestampFsm:
    """<= 6-stamp non-comma [mm:ss] FSM matching mfa_guards.cc."""

    OUTSIDE = 0
    IN_MIN = 1
    IN_SEC = 2

    def __init__(self, max_stamps: int = 6, max_min_digits: int = 3):
        self.max_stamps = max_stamps
        self.max_min_digits = max_min_digits
        self.state = self.OUTSIDE
        self.min_digits = 0
        self.sec_digits = 0
        self.stamp_count = 0

    def in_bracket(self) -> bool:
        return self.state != self.OUTSIDE

    def _sim(self, piece: str):
        st, md, sd, sc = self.state, self.min_digits, self.sec_digits, self.stamp_count
        for ch in piece:
            if st == self.OUTSIDE:
                if ch == "[":
                    if sc >= self.max_stamps:
                        return None
                    st = self.IN_MIN
                    md = 0
                    sd = 0
                elif ch == "]":
                    return None
            elif st == self.IN_MIN:
                if "0" <= ch <= "9":
                    if md >= self.max_min_digits:
                        return None
                    md += 1
                elif ch == ":":
                    if md == 0:
                        return None
                    st = self.IN_SEC
                    sd = 0
                else:
                    return None
            elif st == self.IN_SEC:
                if "0" <= ch <= "9":
                    if sd >= 2:
                        return None
                    sd += 1
                elif ch == "]":
                    if sd != 2:
                        return None
                    st = self.OUTSIDE
                    md = 0
                    sd = 0
                    sc += 1
                else:
                    return None
        return (st, md, sd, sc)

    def advance(self, piece: str) -> None:
        res = self._sim(piece)
        if res is not None:
            self.state, self.min_digits, self.sec_digits, self.stamp_count = res

    def apply_mask(self, lg: torch.Tensor) -> None:
        if self.state == self.OUTSIDE:
            if self.stamp_count >= self.max_stamps:
                for tid in OPEN_BRACKET_IDS:
                    lg[tid] = float("-inf")
        else:
            # Inside bracket: only allow tokens that keep FSM valid (or STOP)
            for tid in range(V):
                if tid in STOP:
                    continue
                p = pieces[tid]
                if not p or self._sim(p) is None:
                    lg[tid] = float("-inf")


def period_eos_boost(c_live: int, generated_text: str, in_bracket: bool) -> float:
    if in_bracket:
        return 0.0
    if c_live >= 500:
        return 32.0
    if c_live < 446 or not ends_with_sentence_period(generated_text):
        return 0.0
    alpha = min(1.0, max(0.0, (c_live - 446) / 42.0))
    return 1.5 + alpha * (24.0 - 1.5)


def dry(hist, last_n, allowed):
    w = hist[-last_n:] if last_n > 0 else hist
    n_ = len(w)
    out = {}
    if n_ < 2:
        return out
    last = w[n_ - 1]
    if BRK[last]:
        return out
    for j in range(n_ - 1):
        if w[j] != last:
            continue
        nxt = w[j + 1]
        if BRK[nxt]:
            continue
        n = 1
        while j - n >= 0 and (n_ - 1 - n) >= 0 and w[j - n] == w[n_ - 1 - n] and not BRK[w[j - n]]:
            n += 1
        if n >= allowed and n > out.get(nxt, 0):
            out[nxt] = n
    return out


def chain(lg, hist, b, gen, guard_on: bool, fsm: TimestampFsm | None, gen_text: str):
    lg = lg.clone()
    lb = b.get("logit_bias") or []
    for t, v in (lb.items() if isinstance(lb, dict) else lb):
        lg[int(t)] = float("-inf") if v is False else lg[int(t)] + float(v)

    if guard_on:
        if fsm is not None:
            fsm.apply_mask(lg)
            in_b = fsm.in_bracket()
        else:
            in_b = False
        boost = period_eos_boost(len(gen_text), gen_text, in_b)
        if boost > 0.0:
            for sid in STOP:
                if 0 <= sid < V:
                    lg[sid] += boost

    rp, rn = float(b.get("repeat_penalty", 1.0)), int(b.get("repeat_last_n", 64))
    if rp != 1.0 and rn and hist:
        ix = torch.tensor(sorted(set(hist[-rn:])))
        v = lg[ix]
        lg[ix] = torch.where(v > 0, v / rp, v * rp)

    dm = float(b.get("dry_multiplier", a.brief_dry_multiplier if guard_on else 0.0))
    if dm > 0:
        base = float(b.get("dry_base", a.brief_dry_base))
        al = int(b.get("dry_allowed_length", a.brief_dry_allowed))
        for t, n in dry(hist, int(b.get("dry_penalty_last_n", 0)), al).items():
            lg[t] -= dm * base ** min(n - al, 60)

    v, ix = lg.topk(int(b.get("top_k", 40)) or lg.numel())
    p = torch.softmax(v, 0)
    k = int((p.cumsum(0) < float(b.get("top_p", 0.95))).sum()) + 1
    v, ix = v[:k], ix[:k]
    p = torch.softmax(v, 0)
    keep = p >= float(b.get("min_p", 0.05)) * p[0]
    v, ix = v[keep], ix[keep]
    t = float(b.get("temperature", 0.8))
    if t <= 0 or len(ix) == 1:
        return int(ix[0])
    return int(ix[torch.multinomial(torch.softmax(v / t, 0), 1, generator=gen)])


def template(b):
    return tok.apply_chat_template(
        b["messages"],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=bool((b.get("chat_template_kwargs") or {}).get("enable_thinking", False)),
    )


def generate(b):
    t0 = time.time()
    text = b["prompt"] if "prompt" in b else template(b)
    mode = detect_task_mode(b, text)
    guard_on = mode == "BRIEF"
    fsm = TimestampFsm(max_stamps=6, max_min_digits=3) if guard_on else None

    ids = tok(text, add_special_tokens=False)["input_ids"]
    seed = int(b.get("seed", -1))
    gen = torch.Generator().manual_seed(seed if seed >= 0 else int(time.time() * 1e3) % 2**31)
    mt = int(b.get("n_predict") or b.get("max_tokens") or 4096)
    gm = xg.GrammarMatcher(compiled(b["grammar"])) if b.get("grammar") else None
    bm = xg.allocate_token_bitmask(1, V) if gm else None
    mt = min(mt, CTX - len(ids))
    if mt <= 0:
        raise ValueError(f"prompt of {len(ids)} tokens, context {CTX}")
    arr = (ctypes.c_int * len(ids))(*ids)
    reused = L.mfa_prefill(E, arr, len(ids))
    if reused < 0:
        raise RuntimeError("mfa_prefill failed")
    pos = len(ids) - 1
    lg = step(ids[-1], pos)
    pos += 1
    t1 = time.time()
    hist = list(ids[-1024:])
    out = []
    gen_text = ""
    fin = "length"
    rej = 0
    while len(out) < mt:
        t = chain(lg, hist, b, gen, guard_on, fsm, gen_text)
        if gm:
            gm.fill_next_token_bitmask(bm)
            ok = lg.clone()
            xg.apply_token_bitmask_inplace(ok[None], bm)
            if not torch.isfinite(ok[t]):
                t = chain(ok, hist, b, gen, guard_on, fsm, gen_text)
                rej += 1
        if t in STOP:
            fin = "stop"
            break
        out.append(t)
        hist.append(t)
        piece = pieces[t] if 0 <= t < len(pieces) else ""
        gen_text += piece
        if fsm is not None and piece:
            fsm.advance(piece)
        if gm:
            assert gm.accept_token(t), f"grammar rejected an allowed token {t}"
        if pos >= CTX:
            fin = "length"
            break
        lg = step(t, pos)
        pos += 1
    t2 = time.time()
    return {
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": tok.decode(out, skip_special_tokens=True)},
                "finish_reason": fin,
            }
        ],
        "usage": {"prompt_tokens": len(ids), "completion_tokens": len(out), "total_tokens": len(ids) + len(out)},
        "timings": {
            "prompt_n": len(ids) - reused,
            "cache_n": reused,
            "prompt_ms": 1e3 * (t1 - t0),
            "predicted_n": len(out),
            "predicted_ms": 1e3 * (t2 - t1),
            "grammar_redraws": rej,
        },
        "_mode": mode,
        "_guard_on": guard_on,
    }


class H(BaseHTTPRequestHandler):
    def log_message(self, *x):
        pass

    def send(self, code, obj):
        d = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(d)))
        self.end_headers()
        self.wfile.write(d)

    def do_GET(self):
        self.send(200, {"object": "list", "data": [{"id": "litert", "object": "model"}]})

    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        try:
            if self.path.rstrip("/").endswith("/apply-template"):
                return self.send(200, {"prompt": template(b)})
            with LOCK:
                r = generate(b)
            mode = r.pop("_mode", "?")
            guard_on = r.pop("_guard_on", False)
            u = r["usage"]
            tm = r["timings"]
            print(
                f"mode={mode} guard={'ON' if guard_on else 'OFF'} | prompt {u['prompt_tokens']} tok "
                f"(reused {tm['cache_n']}) {tm['prompt_ms'] / 1e3:.0f}s | reply {u['completion_tokens']} tok "
                f"{tm['predicted_ms'] / 1e3:.0f}s {r['choices'][0]['finish_reason']} redraws {tm['grammar_redraws']}",
                flush=True,
            )
            if self.path.rstrip("/").endswith("/completion"):
                r = {
                    "content": r["choices"][0]["message"]["content"],
                    "tokens_predicted": u["completion_tokens"],
                    "stop_type": "eos" if r["choices"][0]["finish_reason"] == "stop" else "limit",
                    "timings": tm,
                }
            self.send(200, r)
        except Exception as e:
            print("ERROR", repr(e)[:300], flush=True)
            self.send(500, {"error": repr(e)[:500]})


print(
    f"litert v8 ready on :{a.port} | {a.work} | {a.graph or 'model_quantized.tflite'} | vocab {V} ctx {CTX} threads {a.threads}",
    flush=True,
)
ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
