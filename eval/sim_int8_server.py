#!/usr/bin/env python3
"""OpenAI-compatible server on the PyTorch simulator of the phone's int8 graph (docs/v5-qat-plan.md, gate G3).

Model = an exported mobile checkpoint (distill/export_mobile.py --mobile-out). Emulation = the G0 parity harness:
static int8 activations around every QuantizedLinear, shared q/k/v and gate/up inputs on one scale, int8
per_layer_model_projection (--plmp IN,OUT: the scales the injector calibrated, "PLMP calib" line of its log),
int8 K (after RoPE) and V caches (--kvscales, constants of the graph).
Sampling = the llama.cpp chain eval/onepass_summary.py asks for (repeat penalty, DRY, top-k 40, top-p 0.95, min-p 0.05,
temperature, seed; the prompt tail counts in the penalty windows, as in llama-server) and its GBNF grammar through xgrammar.
As in llama.cpp the grammar is checked after an unconstrained draw; a rejected draw is redone on the allowed tokens.
One request at a time. --mock: no model, random logits (grammar + sampler check on CPU).

usage: CUDA_VISIBLE_DEVICES=0 ~/.venvs/vllm/bin/python eval/sim_int8_server.py --ckpt DIR --plmp 0.0426,0.2913 --port 8797
"""
import argparse, collections, hashlib, json, os, re, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np, torch
import xgrammar as xg
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--port", type=int, default=8797)
ap.add_argument("--plmp", default="", help="IN,OUT int8 scales of per_layer_model_projection (empty: float)")
ap.add_argument("--kv", default="kv", help="which caches are int8: kv, k, v or empty")
ap.add_argument("--kvscales", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "../distill/kvscales_mobile.json"))
ap.add_argument("--act", choices=["on", "off", "dyn"], default="on", help="off: float activations (the GGUF behaviour); dyn: dynamic per-token int8 on every QuantizedLinear (control D)")
ap.add_argument("--float-act", default="", help="regex of QuantizedLinear names whose activations stay float (mixed-activation arms)")
ap.add_argument("--kv-tok", action="store_true", help="int8 KV with a dynamic per-token scale instead of the graph constants")
ap.add_argument("--dtype", default="float32"); ap.add_argument("--pre-chunk", type=int, default=2048)
ap.add_argument("--cache-w", action="store_true", help="keep the dequantized weights (faster decode, ~16 GB more)")
ap.add_argument("--cache-w-gb", type=float, default=0, help="keep dequantized weights up to this many GiB (a 32k prompt peaks at 20 GB without any)")
ap.add_argument("--mock", action="store_true")
ap.add_argument("--wover", default="", help="safetensors from distill/gptq_block.py: block-scale weights replace the checkpoint's")
a = ap.parse_args()
DEV = "cuda:0" if torch.cuda.is_available() and not a.mock else "cpu"
tok = AutoTokenizer.from_pretrained(a.ckpt)
STOP = sorted({tok.eos_token_id, tok.convert_tokens_to_ids("<turn|>")})


def fit_rows(w, bits=8):
    """per-row scale minimizing rounding MSE, ints in [-127, 127] (same as the injector)"""
    q = 2 ** (bits - 1) - 1; amax = np.abs(w).max(1, keepdims=True).clip(1e-12); best = bs = None
    for al in np.linspace(0.3, 1.0, 15):
        s = al * amax / q; err = ((np.clip(np.round(w / s), -q, q) * s - w) ** 2).sum(1, keepdims=True)
        if best is None: best, bs = err, s
        else:
            mk = err < best; best, bs = np.where(mk, err, best), np.where(mk, s, bs)
    return np.clip(np.round(w / bs), -q, q).astype(np.int8), bs.ravel().astype(np.float32)


def q8(x, s):
    if a.kv_tok: s = (x.float().abs().amax(-1, keepdim=True) / 127).clamp_min(1e-12)
    return (torch.clamp(torch.round(x.float() / s), -128, 127) * s).to(x.dtype)


CW = [0, 0]   # dequantized-weight cache: bytes kept, budget
if a.mock:
    m = None; V = len(tok)
else:
    from transformers import AutoModelForCausalLM
    from transformers.integrations import gemma_quant as gq
    from transformers.models.gemma4 import modeling_gemma4 as mg
    m = AutoModelForCausalLM.from_pretrained(a.ckpt, dtype=getattr(torch, a.dtype), device_map={"": DEV}).eval()
    G = collections.defaultdict(list)   # shared int8 inputs of the graph: q/k/v and gate/up -> one scale, as the injector writes
    for n, mod in m.named_modules():
        k = re.search(r"language_model\.layers\.(\d+)\.(?:self_attn\.([qkv])_proj|mlp\.(gate|up)_proj)$", n)
        if k and isinstance(mod, gq.QuantizedLinear): G[(k.group(1), "qkv" if k.group(2) else "gu")].append(mod)
    for ms in G.values():
        v = torch.stack([x.input_activation_scale.detach().float() for x in ms])
        for x in ms: x.input_activation_scale.data.fill_(float(v.median() if len(ms) % 2 else v.mean()))
    if a.act == "off": gq.apply_srq = lambda x, *aa, **kk: x
    if a.act == "dyn":
        def _dyn(x, *aa, **kk):
            s = (x.float().abs().amax(-1, keepdim=True) / 127).clamp_min(1e-12)
            return (torch.clamp(torch.round(x.float() / s), -128, 127) * s).to(x.dtype)
        gq.apply_srq = _dyn
    if a.float_act:   # mixed activations: QuantizedLinear modules matching the regex keep float inputs/outputs, the rest as --act says
        FP = {id(mod.input_activation_scale) for n, mod in m.named_modules()
              if isinstance(mod, gq.QuantizedLinear) and re.search(a.float_act, n)}
        FP |= {id(mod.output_activation_scale) for n, mod in m.named_modules()
               if isinstance(mod, gq.QuantizedLinear) and re.search(a.float_act, n) and getattr(mod, "output_activation_scale", None) is not None}
        print(f"float activations on {len(FP)} scale tensors matching {a.float_act!r}", flush=True)
        _srq = gq.apply_srq
        gq.apply_srq = lambda x, s, *aa, **kk: x if id(s) in FP else _srq(x, s, *aa, **kk)
    if a.plmp and a.act == "on":
        pl = [mod for n, mod in m.named_modules() if n.endswith("per_layer_model_projection")][0]
        wq, ws = fit_rows(pl.weight.detach().float().cpu().numpy()); si, so = [float(v) for v in a.plmp.split(",")]
        pl.weight.data = torch.tensor(wq.astype(np.float32) * ws[:, None]).to(pl.weight); f0 = pl.forward
        pl.forward = lambda x: q8(f0(q8(x, si)), so)
    if a.kv and a.act != "off":
        KS = json.load(open(a.kvscales))["google"]; CUR = [0]; rope0 = mg.apply_rotary_pos_emb
        def rope(x, cos, sin, unsqueeze_dim=1):   # K is the call with few heads; the graph stores it in int8 after RoPE
            y = rope0(x, cos, sin, unsqueeze_dim=unsqueeze_dim)
            return q8(y, KS[f"kv_cache_k_{CUR[0]}"]) if (unsqueeze_dim == 2 and x.shape[2] < 4 and "k" in a.kv) else y
        mg.apply_rotary_pos_emb = rope
        for n, mod in m.named_modules():
            k = re.search(r"language_model\.layers\.(\d+)\.self_attn$", n)
            if k and f"kv_cache_k_{k.group(1)}" in KS:
                L = int(k.group(1)); mod.register_forward_pre_hook(lambda mod, aa, L=L: CUR.__setitem__(0, L))
                if "v" in a.kv: mod.v_norm.register_forward_hook(lambda mod, aa, out, L=L: q8(out, KS[f"kv_cache_v_{L}"]))
    if a.wover:   # block-scale grid (distill/gptq_block.py): <name>.q int8 + <name>.s [rows, cols/group]; activations as --act says
        from safetensors.torch import load_file as _lf
        WO = _lf(a.wover); nwo = 0
        for n, mod in m.named_modules():
            if isinstance(mod, gq.QuantizedLinear) and n + ".q" in WO:
                mod._woq, mod._wos = WO.pop(n + ".q").to(DEV), WO.pop(n + ".s").to(DEV).float(); nwo += 1
                mod.weight.data = torch.empty(0, dtype=mod.weight.dtype, device=mod.weight.device)
        if WO: print(f"--wover: ignored (not a QuantizedLinear here, stays as the checkpoint has it): {sorted({k.rsplit('.', 1)[0] for k in WO})}", flush=True)
        dw0 = gq.QuantizedLinear._dequantize_weights
        def dwo(self, dtype=None):
            if getattr(self, "_woq", None) is None: return dw0(self, dtype)
            r, c = self._woq.shape
            return (self._woq.float().view(r, self._wos.shape[1], -1) * self._wos[:, :, None]).view(r, c).to(dtype or torch.float32)
        gq.QuantizedLinear._dequantize_weights = dwo
        print(f"--wover: {nwo} linears on block scales", flush=True)
    if a.cache_w or a.cache_w_gb:
        d0 = gq.QuantizedLinear._dequantize_weights; CW[1] = (a.cache_w_gb or 1e6) * 2 ** 30
        def dq(self, dtype=None):   # exact same tensor as without the cache: kept in call order until the budget is full
            w = getattr(self, "_wc", None)
            if w is not None and w.dtype == (dtype or torch.float32): return w
            w = d0(self, dtype); n = w.numel() * w.element_size()
            if CW[0] + n <= CW[1]: self._wc = w; CW[0] += n
            return w
        gq.QuantizedLinear._dequantize_weights = dq
    _oe = m.get_output_embeddings(); V = (_oe._woq.shape[0] if getattr(_oe, "_woq", None) is not None else _oe.weight.shape[0]) if _oe is not None else len(tok)

pieces = tok.convert_ids_to_tokens(list(range(len(tok))))
BRK = [any(c in (p or "") for c in '\n:"*') for p in pieces] + [False] * max(0, V - len(pieces))   # DRY sequence breakers (llama.cpp defaults)
TI = xg.TokenizerInfo.from_huggingface(tok, vocab_size=V, stop_token_ids=STOP); COMP = xg.GrammarCompiler(TI, max_threads=8); GC = {}
LOCK = threading.Lock()


ESC = {"n": 10, "t": 9, "r": 13}


def neg_class(body):
    """[^...] of llama.cpp GBNF as a positive class of code-point ranges.
    xgrammar 0.2.6 drops the non-ASCII members of a negated class ('。' was accepted inside [^。]); positive ranges are exact."""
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


def to_xg(g):
    """llama.cpp GBNF -> xgrammar EBNF (only the negated character classes differ for the grammars of onepass_summary.py)"""
    return re.sub(r"\[\^((?:\\.|[^\]\\])*)\]", lambda k: neg_class(k.group(1)), g)


def compiled(g):
    h = hashlib.sha1(g.encode()).hexdigest()
    if h not in GC:
        if len(GC) > 64: GC.clear()
        GC[h] = COMP.compile_grammar(xg.Grammar.from_ebnf(to_xg(g), root_rule_name="root"))
    return GC[h]


def dry(hist, last_n, allowed):
    """{token: length of the longest repeat it would continue}; a match cannot cross the last sequence breaker (llama.cpp)"""
    w = hist[-last_n:] if last_n > 0 else hist; L = len(w); out = {}
    if L < 2: return out
    lim = L
    for i in range(L):
        if BRK[w[L - 1 - i]]: lim = i; break
    if lim < allowed: return out
    last = w[L - 1]
    for j in range(L - 1):
        if w[j] != last: continue
        n = 1
        while n < lim and j - n >= 0 and w[j - n] == w[L - 1 - n]: n += 1
        if n >= allowed and n > out.get(w[j + 1], 0): out[w[j + 1]] = n
    return out


def chain(lg, hist, b, gen):
    lg = lg.clone()
    rp, rn = float(b.get("repeat_penalty", 1.0)), int(b.get("repeat_last_n", 64))
    if rp != 1.0 and rn and hist:
        ix = torch.tensor(sorted(set(hist[-rn:])), device=lg.device); v = lg[ix]; lg[ix] = torch.where(v > 0, v / rp, v * rp)
    dm = float(b.get("dry_multiplier", 0.0))
    if dm > 0:
        base, al = float(b.get("dry_base", 1.75)), int(b.get("dry_allowed_length", 2))
        for t, n in dry(hist, int(b.get("dry_penalty_last_n", -1)), al).items(): lg[t] -= dm * base ** min(n - al, 60)
    v, ix = lg.topk(int(b.get("top_k", 40)) or lg.numel())
    p = torch.softmax(v, 0); k = int((p.cumsum(0) < float(b.get("top_p", 0.95))).sum()) + 1; v, ix = v[:k], ix[:k]
    p = torch.softmax(v, 0); keep = p >= float(b.get("min_p", 0.05)) * p[0]; v, ix = v[keep], ix[keep]
    t = float(b.get("temperature", 0.8))
    if t <= 0 or len(ix) == 1: return int(ix[0])
    return int(ix[torch.multinomial(torch.softmax(v / t, 0).cpu(), 1, generator=gen)])


@torch.inference_mode()
def generate(b):
    t0 = time.time()
    text = tok.apply_chat_template(b["messages"], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=bool((b.get("chat_template_kwargs") or {}).get("enable_thinking", False)))
    ids = tok(text, add_special_tokens=False)["input_ids"]
    seed = int(b.get("seed", -1)); gen = torch.Generator().manual_seed(seed if seed >= 0 else int(time.time() * 1e3) % 2 ** 31)
    mt = int(b.get("max_tokens") or 4096); gm = xg.GrammarMatcher(compiled(b["grammar"])) if b.get("grammar") else None
    bm = xg.allocate_token_bitmask(1, V) if gm else None
    past = None; T = lambda x: torch.tensor([x], device=DEV)
    if m is None: lg = torch.randn(V, generator=gen) * 4
    else:
        for k in range(0, len(ids), a.pre_chunk):
            o = m(input_ids=T(ids[k:k + a.pre_chunk]), past_key_values=past, use_cache=True); past = o.past_key_values
        lg = o.logits[0, -1].float()
    t1 = time.time(); hist = list(ids[-1024:]); out = []; fin = "length"; rej = 0
    while len(out) < mt:
        t = chain(lg, hist, b, gen)
        if gm:
            gm.fill_next_token_bitmask(bm); ok = lg.clone(); xg.apply_token_bitmask_inplace(ok[None], bm.to(ok.device))
            if not torch.isfinite(ok[t]): t = chain(ok, hist, b, gen); rej += 1
        if t in STOP: fin = "stop"; break
        out.append(t); hist.append(t)
        if gm: assert gm.accept_token(t), f"grammar rejected an allowed token {t}"
        if m is None: lg = torch.randn(V, generator=gen) * 4
        else:
            o = m(input_ids=T([t]), past_key_values=past, use_cache=True); past = o.past_key_values; lg = o.logits[0, -1].float()
    t2 = time.time(); del past
    return {"choices": [{"index": 0, "message": {"role": "assistant", "content": tok.decode(out, skip_special_tokens=True)}, "finish_reason": fin}],
            "usage": {"prompt_tokens": len(ids), "completion_tokens": len(out), "total_tokens": len(ids) + len(out)},
            "timings": {"prompt_n": len(ids), "prompt_ms": 1e3 * (t1 - t0), "predicted_n": len(out), "predicted_ms": 1e3 * (t2 - t1),
                        "grammar_redraws": rej}}


class H(BaseHTTPRequestHandler):
    def log_message(self, *x): pass

    def send(self, code, obj):
        d = json.dumps(obj, ensure_ascii=False).encode(); self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)

    def do_GET(self):
        self.send(200, {"object": "list", "data": [{"id": "sim-int8", "object": "model"}]})

    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if os.environ.get("SIM_DUMP"): json.dump(b, open(os.environ["SIM_DUMP"], "w"), ensure_ascii=False)   # last request body (debug)
        try:
            oom = False
            try:
                with LOCK: r = generate(b)
            except torch.OutOfMemoryError: oom = True
            if oom:   # outside the handler (its traceback holds the KV cache): drop the weight cache for good, one retry
                with LOCK:
                    for mod in m.modules():
                        if getattr(mod, "_wc", None) is not None: mod._wc = None
                    CW[0] = CW[1] = 0; torch.cuda.empty_cache(); print("OOM: weight cache dropped, retry without it", flush=True)
                    r = generate(b)
            u = r["usage"]; tm = r["timings"]
            print(f"prompt {u['prompt_tokens']} tok {tm['prompt_ms'] / 1e3:.0f}s | reply {u['completion_tokens']} tok {tm['predicted_ms'] / 1e3:.0f}s "
                  f"{r['choices'][0]['finish_reason']} redraws {tm['grammar_redraws']}", flush=True)
            self.send(200, r)
        except Exception as e:   # the client prints the error and goes on with the next meeting
            if DEV != "cpu": torch.cuda.empty_cache()
            print("ERROR", repr(e)[:300], flush=True); self.send(500, {"error": repr(e)[:500]})


print(f"sim-int8 ready on :{a.port} | {a.ckpt} | act {a.act} plmp {a.plmp or 'float'} kv {a.kv or 'float'} | {DEV} {a.dtype} | vocab {V}", flush=True)
ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
