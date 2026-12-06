#!/usr/bin/env python3
"""2026-11-18 mission 1: where does the LiteRT grid lose vs the Q4_K_M GGUF? KL(float || variant) of the next-token distribution on
forced g0mc summary tokens (dev parts, never v5test), one process, every variant built on the mobile checkpoint by swapping
(a) the weight source: RCO grid (ckpt) or GGUF Q4_K_M dequantized (gguf-py), (b) activations: off / dynamic per-token int8 /
static (ckpt scales), (c) float activations on one module family, (d) int8 KV, (e) lm_head from GGUF Q6_K.

quant_kl.py --ckpt /dev/shm/g0m_rco475 --ref ~/models/v5g0m/hf --gguf /media/big-disk-2/v5g0/g0m-q4km.gguf --n 8 --out reports/quant_kl_rco475.json
"""
import argparse, collections, glob, json, os, re, sys, time
import numpy as np, torch

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--ref", required=True); ap.add_argument("--gguf", required=True)
ap.add_argument("--n", type=int, default=8); ap.add_argument("--maxtok", type=int, default=7000); ap.add_argument("--out", required=True)
ap.add_argument("--sets", default="dpali,dpivod,dpa4"); ap.add_argument("--only", default="")
ap.add_argument("--kvscales", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "../distill/kvscales_mobile.json"))
a = ap.parse_args()
DEV = "cuda:0"
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(a.ckpt)

# ---- data: small dev parts + g0mc part summary (seed 1) ----
items = []
for s in a.sets.split(","):
    P = json.load(open(f"data/v5/n32k/{s}/parts.json")); cand = []
    for pid, p in P.items():
        f = f"runs/v5parts/g0mc-n32k-{s}-s1/{pid}.json"
        if os.path.exists(f) and 1500 <= p.get("tokens", 0) <= a.maxtok: cand.append((p["tokens"], pid, f))
    cand.sort(); step = max(1, len(cand) // max(1, a.n // len(a.sets.split(","))))
    for t, pid, f in cand[::step][: a.n // len(a.sets.split(","))]:
        tr = open(f"data/v5/n32k/{s}/transcripts/{pid}.txt", encoding="utf-8").read()
        su = json.load(open(f))["prose"]
        msgs = [{"role": "user", "content": "請用繁體中文摘要以下會議逐字稿，分主題，每句附時間戳。\n\n" + tr}]
        pre = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ip = tok(pre, add_special_tokens=False).input_ids; ia = tok(su, add_special_tokens=False).input_ids[:600]
        items.append((pid, torch.tensor([ip + ia]), len(ia)))
print(f"{len(items)} items, assistant tokens {sum(x[2] for x in items)}", flush=True)

# ---- reference: float model ----
ref = AutoModelForCausalLM.from_pretrained(a.ref, dtype=torch.bfloat16, device_map={"": DEV}).eval(); REF = []
with torch.no_grad():
    for pid, ids, k in items:
        lg = ref(ids.to(DEV), logits_to_keep=k + 1).logits[0, :-1].float()
        REF.append(torch.log_softmax(lg, -1).half().cpu())
del ref; torch.cuda.empty_cache()

# ---- quantized model + switches ----
from transformers.integrations import gemma_quant as gq
from transformers.models.gemma4 import modeling_gemma4 as mg
m = AutoModelForCausalLM.from_pretrained(a.ckpt, dtype=torch.float32, device_map={"": DEV}).eval()
QL = {n: mod for n, mod in m.named_modules() if isinstance(mod, gq.QuantizedLinear)}
print(f"{len(QL)} QuantizedLinear; lm_head quantized: {any(n.endswith('lm_head') for n in QL)}", flush=True)
G = collections.defaultdict(list)
for n, mod in QL.items():
    k = re.search(r"language_model\.layers\.(\d+)\.(?:self_attn\.([qkv])_proj|mlp\.(gate|up)_proj)$", n)
    if k: G[(k.group(1), "qkv" if k.group(2) else "gu")].append(mod)
for ms in G.values():
    v = torch.stack([x.input_activation_scale.detach().float() for x in ms])
    for x in ms: x.input_activation_scale.data.fill_(float(v.median() if len(ms) % 2 else v.mean()))
S = {"act": "off", "fp": set(), "kv": False, "gw": set()}
srq0 = gq.apply_srq


def srq(x, s, *aa, **kk):
    if S["act"] == "off" or id(s) in S["fp"]: return x
    if S["act"] == "on": return srq0(x, s, *aa, **kk)
    q = 32767 if id(s) in S.get("a16", ()) else 127
    sc = (x.float().abs().amax(-1, keepdim=True) / q).clamp_min(1e-12)
    return (torch.clamp(torch.round(x.float() / sc), -q - 1, q) * sc).to(x.dtype)


gq.apply_srq = srq
dw0 = gq.QuantizedLinear._dequantize_weights
def dw(self, dtype=None):
    g = getattr(self, "_gw", None)
    if g is not None and self._name in S["gw"]: return g.to(dtype or torch.float32)
    return dw0(self, dtype)
gq.QuantizedLinear._dequantize_weights = dw
for n, mod in QL.items(): mod._name = n

KS = json.load(open(a.kvscales))["google"]; CUR = [0]; rope0 = mg.apply_rotary_pos_emb
def q8(x, s):
    if S["kv"] == "tok": s = (x.float().abs().amax(-1, keepdim=True) / 127).clamp_min(1e-12)
    return (torch.clamp(torch.round(x.float() / s), -128, 127) * s).to(x.dtype)
def rope(x, cos, sin, unsqueeze_dim=1):
    y = rope0(x, cos, sin, unsqueeze_dim=unsqueeze_dim)
    return q8(y, KS[f"kv_cache_k_{CUR[0]}"]) if (S["kv"] and unsqueeze_dim == 2 and x.shape[2] < 4) else y
mg.apply_rotary_pos_emb = rope
for n, mod in m.named_modules():
    k = re.search(r"language_model\.layers\.(\d+)\.self_attn$", n)
    if k and f"kv_cache_k_{k.group(1)}" in KS:
        L = int(k.group(1)); mod.register_forward_pre_hook(lambda mod, aa, L=L: CUR.__setitem__(0, L))
        mod.v_norm.register_forward_hook(lambda mod, aa, out, L=L: q8(out, KS[f"kv_cache_v_{L}"]) if S["kv"] else out)

# ---- GGUF weights (dequantized) onto the same modules ----
sys.path.insert(0, "/home/luigi/llama.cpp-lfm3/gguf-py")
import gguf
from gguf.quants import dequantize
MAP = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
       "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj", "inp_gate": "per_layer_input_gate", "proj": "per_layer_projection"}
rd = gguf.GGUFReader(a.gguf); ng = 0; cos = []; TY = collections.Counter()
by = {n.split("language_model.", 1)[-1]: n for n in QL}
for t in rd.tensors:
    mt = re.match(r"blk\.(\d+)\.(\w+)\.weight$", t.name); hn = None
    if mt and mt.group(2) in MAP: hn = f"layers.{mt.group(1)}.{MAP[mt.group(2)]}"
    if t.name == "token_embd.weight": hn = "lm_head"
    full = by.get(hn) if hn != "lm_head" else next((n for n in QL if n.endswith("lm_head")), None)
    if not full: continue
    mod = QL[full]; ref_w = dw0(mod, torch.float32)
    w = torch.from_numpy(np.ascontiguousarray(dequantize(t.data, t.tensor_type))).float().reshape(ref_w.shape)
    cos.append(float(torch.nn.functional.cosine_similarity(w.flatten().to(DEV), ref_w.flatten(), 0)))
    mod._gw = w.to(DEV, torch.bfloat16); ng += 1; TY[t.tensor_type.name] += 1
print(f"GGUF weights on {ng} modules {dict(TY)}; cos vs grid min {min(cos):.4f} median {np.median(cos):.4f}", flush=True)
ALLG = {n for n, mod in QL.items() if getattr(mod, "_gw", None) is not None and not n.endswith("lm_head")}
LMG = {n for n in QL if n.endswith("lm_head") and getattr(QL[n], "_gw", None) is not None}


def fpset(rx):
    return {id(p) for n, mod in QL.items() if re.search(rx, n) for p in (mod.input_activation_scale, getattr(mod, "output_activation_scale", None)) if p is not None}


FAM = {"qkv": r"self_attn\.[qkv]_proj$", "o": r"o_proj$", "gu": r"mlp\.(gate|up)_proj$", "down": r"down_proj$", "ple": r"per_layer_(input_gate|projection)$", "lmh": r"lm_head$"}
V = [("R-off", "off", "", False, set()), ("R-dyn", "dyn", "", False, set()), ("R-dyn-kv", "dyn", "", True, set()), ("R-static-kv", "on", "", True, set()),
     ("G-off", "off", "", False, ALLG | LMG), ("G-dyn", "dyn", "", False, ALLG | LMG), ("G-dyn-kv", "dyn", "", True, ALLG | LMG),
     ("R-off+Glmh", "off", "", False, LMG), ("R-dyn+Glmh", "dyn", "", False, LMG)]
V += [(f"R-dyn-float:{k}", "dyn", rx, False, set()) for k, rx in FAM.items()]
V += [(f"R-dyn-only:{k}", "dyn", "^(?!.*(" + rx.rstrip("$") + ")$)", False, set()) for k, rx in FAM.items()]
V += [("R-dyn-fdown+Glmh", "dyn", FAM["down"], False, LMG), ("R-dyn-fdown+Gall", "dyn", FAM["down"], False, ALLG | LMG),
      ("R-dyn-fdown-kv", "dyn", FAM["down"], True, set()), ("R-dyn-fdown-kvtok", "dyn", FAM["down"], "tok", set()),
      ("R-dyn-fdown-kvtok+Glmh", "dyn", FAM["down"], "tok", LMG)]
A16 = {"R-dyn-a16down-kvtok": "down", "R-dyn-a16down-kvtok+Glmh": "down", "R-dyn-a16all-kvtok": "all", "R-dyn-a16gu+down-kvtok": "gud"}
FAM["all"] = r"."; FAM["gud"] = r"mlp\.(gate|up|down)_proj$"
V += [("R-dyn-a16all-kvtok", "dyn", "", "tok", set()), ("R-dyn-a16gu+down-kvtok", "dyn", "", "tok", set()), ("R-off-kvtok", "off", "", "tok", set()),
      ("R-dyn-a16down-kvtok", "dyn", "", "tok", set()), ("R-dyn-a16down-kvtok+Glmh", "dyn", "", "tok", LMG)]
if a.only: V = [v for v in V if re.search(a.only, v[0])]
res = {}
for name, act, rx, kv, gw in V:
    S.update(act=act, fp=fpset(rx) if rx else set(), kv=kv, gw=gw, a16=fpset(FAM[A16[name]]) if name in A16 else set()); t0 = time.time(); kl = []; top1 = []
    with torch.no_grad():
        for (pid, ids, k), R in zip(items, REF):
            lg = m(ids.to(DEV), logits_to_keep=k + 1).logits[0, :-1].float(); lq = torch.log_softmax(lg, -1); lr = R.to(DEV).float()
            kl.append(float((lr.exp() * (lr - lq)).sum(-1).mean())); top1.append(float((lr.argmax(-1) == lq.argmax(-1)).float().mean()))
    res[name] = {"kl": float(np.mean(kl)), "kl_items": kl, "top1": float(np.mean(top1))}
    print(f"{name:24s} KL {np.mean(kl):.4f}  top1 {np.mean(top1):.3f}  ({time.time()-t0:.0f}s)", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
print("QUANT KL DONE", flush=True)
