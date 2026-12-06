"""2026-11-16 QAT of the final candidate g0m on Google's mobile grid (LiteRT-LM + ML Drift target), docs/v5-qat-plan.md.
Self-distillation on the deployment distribution: rows = exact 12-32k-token prompts + the float candidate's own answer; the
student is a packed mobile checkpoint (GPTQ init). Trainable (class QL): LoRA on the integer grid (latent in float32, rounded
weight cached per optimizer step, straight-through gradient), one gain per weight ROW scale (exact at export), one gain per static
int8 ACTIVATION scale (tied where the graph shares the tensor: q/k/v input, gate/up input). Loss: CE to the float teacher's top-k
distribution with a rest bucket + a small CE to the sampled token, on the answer positions AND on one window of the prompt
(--pwin tokens after --plead lead-in tokens, with gradient: it supervises the prompt-encoding path). Memory recipe of
distill/dpo_long.py: prompt prefix without gradient in 2k chunks into the KV cache, answer with gradient in --ans-chunk tokens,
cache detached between chunks.

  teacher pass : qat_long.py --base FLOAT_HF --rows R.jsonl --teacher-out T.pt            (top-k log-probs per answer position)
  training     : qat_long.py --base MOBILE --rows R.jsonl --kd T.pt --out DIR [--act on|off|mix]
  validation   : qat_long.py --base MOBILE --rows R.jsonl --kd T.pt --eval-only                  (KD / CE, activations int8 on and off)
Rows: {"session", "seed", "prompt" (messages), "answer"}. Validation rows = held-out MEETINGS (session before "__p").
Data-parallel: WORLD_SIZE / RANK / LOCAL_RANK as distill/sft_mobile_qat.py.
"""
import argparse, json, math, os, random, sys, time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--rows", required=True); ap.add_argument("--out")
ap.add_argument("--teacher-out"); ap.add_argument("--k", type=int, default=32)
ap.add_argument("--kd"); ap.add_argument("--kd-weight", type=float, default=0.9)
ap.add_argument("--epochs", type=float, default=2); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--accum", type=int, default=2); ap.add_argument("--val-meetings", type=int, default=24)
ap.add_argument("--ans-chunk", type=int, default=500); ap.add_argument("--pre-chunk", type=int, default=2048)
ap.add_argument("--act", choices=["on", "off", "mix"], default="on", help="int8 activation fake-quant during training (mix: per row, p=0.5)")
ap.add_argument("--weight-fq", choices=["on", "off"], default="on")
ap.add_argument("--scale-lr", type=float, default=2e-3, help="lr of the weight-row and activation scale gains (0: frozen scales)")
ap.add_argument("--pwin", type=int, default=384, help="prompt window with KD loss (0: answer positions only)"); ap.add_argument("--plead", type=int, default=128)
ap.add_argument("--pw", type=float, default=0.5, help="weight of the prompt-window loss"); ap.add_argument("--eval-only", action="store_true")
ap.add_argument("--max-rows", type=int, default=0); ap.add_argument("--max-steps", type=int, default=0)
ap.add_argument("--saves-per-epoch", type=int, default=2); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from transformers.integrations import gemma_quant as gq
import distill.sft_mobile_qat as Q

world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
if world > 1:
    import torch.distributed as dist
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dev = "cuda"; random.seed(a.seed); torch.manual_seed(a.seed)
tok = AutoTokenizer.from_pretrained(a.base)
rows = [json.loads(l) for l in open(a.rows, encoding="utf-8")]
if a.max_rows: rows = rows[:a.max_rows]


def enc(r):
    p = tok(tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)["input_ids"]
    return {"session": r["session"], "p": p, "c": tok(r["answer"] + "<turn|>", add_special_tokens=False)["input_ids"]}


data = [enc(r) for r in rows]
for j, x in enumerate(data): x["j"] = j
meet = lambda s: s.split("__p")[0]
meetings = sorted({meet(x["session"]) for x in data}); val_m = set(random.Random(0).sample(meetings, min(a.val_meetings, max(1, len(meetings) // 5))))
train = [x for x in data if meet(x["session"]) not in val_m]; val = [x for x in data if meet(x["session"]) in val_m]

# activation fake-quant switch: every static-range quantisation of the checkpoint goes through srq (straight-through rounding;
# the stock torch.round has a zero gradient), wrapped linears and the others (KV cache, per-layer gates, lm_head) alike
ACT = [True]
_srq = Q.srq_ste
srq = lambda x, s, bits=8: _srq(x, s, bits) if ACT[0] else x
gq.apply_srq = srq; Q.srq_ste = srq

model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, device_map={"": torch.cuda.current_device()}, attn_implementation="sdpa")


# int8 KV cache of the graph: K (after RoPE) and V are stored in int8 with the static scales the checkpoint carries; HF ignores them.
# Measured 2026-11-17 (layer 0, graph vs simulator): without this the attention output of Bolt is at cos 0.975, with it at 1.000.
if os.environ.get("KV_FQ", "1") == "1":
    import glob, re
    from safetensors import safe_open
    from transformers.models.gemma4 import modeling_gemma4 as mg
    KVS, KVC = {}, [0, 0]   # KVC = [layer, RoPE calls in this attention forward]: the 1st is the query, the 2nd the key
    for f in glob.glob(os.path.join(a.base, "*.safetensors")):
        with safe_open(f, "pt") as st:
            for k in st.keys():
                mm = re.search(r"layers\.(\d+)\.self_attn\.([kv])_cache_scale$", k)
                if mm: KVS[(int(mm.group(1)), mm.group(2))] = st.get_tensor(k).float().flatten()[0].to(dev)
    kvq = lambda x, s: srq(x.float(), s).to(x.dtype)
    _rope = mg.apply_rotary_pos_emb
    def rope(x, cos, sin, unsqueeze_dim=1):
        y = _rope(x, cos, sin, unsqueeze_dim=unsqueeze_dim); KVC[1] += 1
        return kvq(y, KVS[(KVC[0], "k")]) if KVC[1] == 2 else y
    mg.apply_rotary_pos_emb = rope; nkv = 0
    for n, mod in model.named_modules():
        mm = re.search(r"language_model\.layers\.(\d+)\.self_attn$", n)
        if mm and getattr(mod, "v_norm", None) is not None and (int(mm.group(1)), "k") in KVS:
            L = int(mm.group(1)); nkv += 1
            mod.register_forward_pre_hook(lambda mod, args, L=L: KVC.__setitem__(slice(0, 2), [L, 0]))
            mod.v_norm.register_forward_hook(lambda mod, args, out, L=L: kvq(out, KVS[(L, "v")]))
        elif mm: mod.register_forward_pre_hook(lambda mod, args: KVC.__setitem__(1, -9))   # shared-KV layer: query only
    if rank == 0: print(f"KV cache int8 fake-quant on {nkv} layers", flush=True)

# TABLE_FQ="embed:8,ple:8,head:2" (eval of a float base): round-trip the tables through symmetric int-N, one scale per row
# (per row x 256-wide layer block for the PLE, as Google's Section3). lm_head is untied from embed_tokens first.
if os.environ.get("TABLE_FQ"):
    def rt(w, bits, blk=None):
        with torch.no_grad():
            for i in range(0, w.shape[0], 8192):
                x = w[i:i + 8192].to(dev, torch.float32); R, C = x.shape; xb = x.view(R, C // (blk or C), blk or C)
                qm = 2 ** (bits - 1) - 1; s = xb.abs().amax(-1, keepdim=True).clamp_min(1e-12) / qm
                w[i:i + 8192] = (torch.clamp(torch.round(xb / s), -qm - 1, qm) * s).view(R, C).to(w.dtype).to(w.device)
    lmx = model.model.language_model
    spec = dict(kv.split(":") for kv in os.environ["TABLE_FQ"].split(","))
    if "head" in spec:
        model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone(), requires_grad=False)
        rt(model.lm_head.weight.data, int(spec["head"]))
    elif "embed" in spec:
        model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone(), requires_grad=False)
    if "embed" in spec: rt(lmx.embed_tokens.weight.data, int(spec["embed"]))
    if "ple" in spec: rt(lmx.embed_tokens_per_layer.weight.data, int(spec["ple"]), 256)
    if rank == 0: print("TABLE_FQ", spec, flush=True)


class CpuEmb(torch.nn.Module):   # frozen lookup table kept in RAM
    def __init__(s, e): super().__init__(); s.e = e.to("cpu")
    def forward(s, ids): return s.e(ids.cpu()).to(dev)
    def __getattr__(s, k):
        try: return super().__getattr__(k)
        except AttributeError: return getattr(super().__getattr__("e"), k)


lm = model.model.language_model; lm.embed_tokens_per_layer = CpuEmb(lm.embed_tokens_per_layer)
for t in ("audio_tower", "vision_tower"):
    if hasattr(model.model, t): getattr(model.model, t).to("cpu")
torch.cuda.empty_cache()
cap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
T = lambda v: torch.tensor([v], device=dev)


def logits_of(h):
    z = model.lm_head(h).float()[0]
    return torch.tanh(z / cap) * cap if cap else z


def window(x):   # deterministic prompt window of the row: (first input of the block, first position with a loss), or None
    L = len(x["p"]) - 1
    if not a.pwin or L < a.pre_chunk + a.plead + a.pwin: return None
    w0 = random.Random(x["j"]).randrange(a.pre_chunk, L - a.pwin)
    return w0 - a.plead, w0


def prefix(p, win=None, fn=None, grad=False):
    """Cache over p[:-1] (the last prompt token is the first input of the answer). With win: the block [b0, w0 + pwin) is one
    forward (with gradient if grad) and fn(hidden states of the window, start position) is called, then the cache is detached."""
    past, L, k = None, len(p) - 1, 0
    while k < L:
        blk = win is not None and k == win[0]
        e = win[1] + a.pwin if blk else min(L, k + a.pre_chunk, win[0] if win is not None and k < win[0] else L)
        with torch.set_grad_enabled(blk and grad):
            o = model.model(input_ids=T(p[k:e]), past_key_values=past, use_cache=True); past = o.past_key_values
            if blk:
                fn(o.last_hidden_state[:, a.plead:], win[1]); detach(past)
        del o; k = e
    return past


def detach(past):
    for ly in past.layers:
        for at in ("keys", "values"):
            if getattr(ly, at, None) is not None: setattr(ly, at, getattr(ly, at).detach())


if a.teacher_out:   # float teacher: top-k log-probs at every answer position
    assert not any(isinstance(m, gq.QuantizedLinear) for m in model.modules()), "the teacher must be the float checkpoint"
    model.eval(); items = []; t0 = time.time()
    with torch.no_grad():
        for n, x in enumerate(data):
            wk = {}
            def grab(h, w0):
                v, i = torch.log_softmax(logits_of(h), -1).topk(a.k, -1); wk.update(wid=i.int().cpu(), wlp=v.half().cpu(), w0=w0)
            past = prefix(x["p"], window(x), grab); inp = [x["p"][-1]] + x["c"][:-1]; ids, lps, nll = [], [], 0.0
            for k in range(0, len(inp), a.ans_chunk):
                o = model.model(input_ids=T(inp[k:k + a.ans_chunk]), past_key_values=past, use_cache=True); past = o.past_key_values
                lp = torch.log_softmax(logits_of(o.last_hidden_state), -1); v, i = lp.topk(a.k, -1)
                nll -= lp.gather(1, torch.tensor(x["c"][k:k + a.ans_chunk], device=dev)[:, None]).sum().item()
                ids.append(i.int().cpu()); lps.append(v.half().cpu())
            items.append({"ids": torch.cat(ids), "lp": torch.cat(lps), "n": len(x["c"]), "np": len(x["p"]), **wk})
            if n % 20 == 0: print(f"{n}/{len(data)} prompt {len(x['p'])} answer {len(x['c'])} teacher nll/tok {nll / len(x['c']):.3f} {time.time() - t0:.0f}s", flush=True)
    torch.save({"items": items, "k": a.k, "rows": a.rows, "pwin": a.pwin, "plead": a.plead, "pre_chunk": a.pre_chunk}, a.teacher_out); sys.exit(0)

_kd = torch.load(a.kd); kd = _kd["items"]
assert len(kd) >= len(data) and all(kd[x["j"]]["n"] == len(x["c"]) and kd[x["j"]]["np"] == len(x["p"]) for x in data), "teacher file does not match the rows"
assert not a.pwin or (_kd.get("pwin"), _kd.get("plead"), _kd.get("pre_chunk")) == (a.pwin, a.plead, a.pre_chunk), "teacher window settings differ"


class FQ(torch.autograd.Function):
    """Static-range int8 quantisation y = clamp(round(x / s), -128, 127) * s. Backward: straight-through for x inside the range,
    LSQ for the scale (dy/ds = q - x/s inside, q outside). One Function instead of five ops: it keeps only x and y for backward."""

    @staticmethod
    def forward(ctx, x, s):
        y = torch.clamp(torch.round(x / s), -128, 127) * s; ctx.save_for_backward(x, y, s)
        return y

    @staticmethod
    def backward(ctx, g):
        x, y, s = ctx.saved_tensors; r = x / s; m = (r >= -128.5) & (r <= 127.5)
        gs = (g.float() * (y / s - r * m).float()).sum().to(s.dtype) if ctx.needs_input_grad[1] else None
        return g * m, gs


def fq(x, s):
    return FQ.apply(x, s.to(x.dtype))


class QL(torch.nn.Module):
    """A gemma_quant.QuantizedLinear under QAT. Forward value = the exact exported layer: integers
    clamp(round(int + LoRA / s)) computed in float32 at refresh() (once per optimizer step), times the row scale s * exp(g).
    Gradients: LoRA by straight-through (d out / d delta = x), row gain g through the output, activation gains through fq."""

    def __init__(s, base, rank, alpha):
        super().__init__()
        s.base, s.bits, s.scaling = base, base.num_bits, alpha / rank
        s.qmin, s.qmax = -(2 ** (s.bits - 1)), 2 ** (s.bits - 1) - 1
        d = base.weight.device
        s.lora_A = torch.nn.Parameter(torch.randn(rank, base.in_features, device=d) / math.sqrt(base.in_features))
        s.lora_B = torch.nn.Parameter(torch.zeros(base.out_features, rank, device=d))
        s.g = torch.nn.Parameter(torch.zeros(base.out_features, device=d)); s.register_buffer("g0", torch.zeros(base.out_features, device=d))
        s.in_on, s.out_on = float(base.input_activation_scale.detach()) != 0.0, float(base.output_activation_scale.detach()) != 0.0
        s.gains = {}   # "in" / "out" -> shared gain parameter (set by the caller, not registered here)
        s.s0 = {"in": base.input_activation_scale.detach().float(), "out": base.output_activation_scale.detach().float()}
        s.W = None

    int_weights = Q.QATLoRA.int_weights

    def ints(s):
        sw = s.base.weight_scale.float().clamp_min(1e-12)
        return torch.clamp(torch.round(s.int_weights().float() + s.scaling * (s.lora_B.float() @ s.lora_A.float()) / sw), s.qmin, s.qmax)

    @torch.no_grad()
    def refresh(s, count=False):
        s.g.clamp_(-0.5, 0.5); q = s.ints(); s.g0.copy_(s.g)
        s.W = (q * s.base.weight_scale.float() * torch.exp(s.g)[:, None]).to(torch.bfloat16)
        return int((q != s.int_weights()).sum()) if count else 0

    def act(s, x, which):
        sc = s.s0[which]
        return fq(x, sc * torch.exp(s.gains[which]) if which in s.gains else sc)

    def forward(s, x):
        if ACT[0] and s.in_on: x = s.act(x, "in")
        out = F.linear(x, s.W.to(x.dtype), s.base.bias)
        if torch.is_grad_enabled():
            lo = s.scaling * F.linear(F.linear(x.detach(), s.lora_A.to(x.dtype)), s.lora_B.to(x.dtype))
            out = out * torch.exp(s.g - s.g0).to(x.dtype) + (lo - lo.detach())
        return s.act(out, "out") if ACT[0] and s.out_on else out


import re
wrapped = {}
for name, mod in list(model.named_modules()):
    if re.search(Q.TARGETS, name) and isinstance(mod, gq.QuantizedLinear):
        q = QL(mod, a.rank, 2 * a.rank); setattr(model.get_submodule(name.rsplit(".", 1)[0]), name.rsplit(".", 1)[1], q); wrapped[name] = q
for p in model.parameters(): p.requires_grad_(False)
gains = {}   # one gain per quantised activation tensor of the graph: q/k/v read one tensor, gate/up read one tensor
for name, q in wrapped.items():
    ly, leaf = re.search(r"layers\.(\d+)\.", name).group(1), name.rsplit(".", 1)[1]
    for which, on in (("in", q.in_on), ("out", q.out_on)):
        if not on: continue
        key = (ly, "qkv_in" if which == "in" and leaf in ("q_proj", "k_proj", "v_proj") else "gu_in" if which == "in" and leaf in ("gate_proj", "up_proj") else leaf + "_" + which)
        if key not in gains: gains[key] = torch.nn.Parameter(torch.zeros((), device=dev))
        q.gains[which] = gains[key]
ndis = 0
for key, gp in gains.items():   # the graph holds ONE scale for a shared input: the injector writes the median of the modules' scales
    if key[1] in ("qkv_in", "gu_in"):
        ms = [q for q in wrapped.values() if q.gains.get("in") is gp]; v = torch.stack([q.base.input_activation_scale.detach().float() for q in ms])
        ndis += int(v.max() / v.min() > 1.0001)
        for q in ms: q.s0["in"] = v.median() if len(ms) % 2 else v.mean()
lora = [p for q in wrapped.values() for p in (q.lora_A, q.lora_B)]; scales = [q.g for q in wrapped.values()] + list(gains.values())
for p in lora + scales: p.requires_grad_(True)
params = lora + (scales if a.scale_lr else [])
groups = [{"params": lora, "lr": a.lr}] + ([{"params": scales, "lr": a.scale_lr}] if a.scale_lr else [])
N_INT = sum(q.base.out_features * q.base.in_features for q in wrapped.values())


def refresh(count=False):
    return sum(q.refresh(count) for q in wrapped.values())


def save(path):   # LoRA (merged on the grid by distill/export_mobile.py --lora) + the final scales (--scales)
    Q.save(wrapped, path, a.rank, 2 * a.rank); t = {}
    for n, q in wrapped.items():
        b = q.base
        t[n + ".weight_scale"] = (b.weight_scale.float() * torch.exp(q.g.detach())[:, None]).cpu().contiguous()
        for which in ("in", "out"):
            sc = q.s0[which]
            t[f"{n}.{which}put_activation_scale"] = (sc * torch.exp(q.gains[which].detach()) if which in q.gains else sc).reshape(getattr(b, which + "put_activation_scale").shape).cpu().contiguous()
    from safetensors.torch import save_file
    save_file(t, os.path.join(path, "qat_scales.safetensors"))


refresh()
if world > 1: dist.init_process_group("nccl")


def chunk_loss(h, y, ti, tl):   # sum over the chunk of w * CE(teacher top-k + rest) + (1 - w) * CE(actual token); also returns both parts
    def f(hh, yy, ii, ll):   # teacher mass outside its top-k goes to one "rest" bucket
        lq = torch.log_softmax(logits_of(hh), -1); g = lq.gather(1, ii.long()); tp = ll.float().exp()
        rest = torch.log1p(-g.exp().sum(1).clamp(max=1 - 1e-6))
        ce = F.nll_loss(lq, yy, reduction="sum"); soft = -(tp * g).sum() - ((1 - tp.sum(1)).clamp_min(0) * rest).sum()
        return torch.stack([a.kd_weight * soft + (1 - a.kd_weight) * ce, soft.detach(), ce.detach()])
    return sum(checkpoint(f, h[:, k:k + 128], y[k:k + 128], ti[k:k + 128], tl[k:k + 128], use_reentrant=False) for k in range(0, y.shape[0], 128))


def row_loss(x, scale=None):   # with scale: backward(scale * loss) per chunk. Returns (loss, soft, ce, window soft) sums and the token count
    it = kd[x["j"]]; tot = torch.zeros(4); win = window(x)
    def wfn(h, w0):
        assert it["w0"] == w0
        l = chunk_loss(h, torch.tensor(x["p"][w0 + 1:w0 + 1 + a.pwin], device=dev), it["wid"].to(dev), it["wlp"].to(dev))
        if scale is not None: (scale * a.pw * l[0]).backward()
        tot[3] += l[1].item()
    past = prefix(x["p"], win, wfn, scale is not None); inp = [x["p"][-1]] + x["c"][:-1]
    with torch.set_grad_enabled(scale is not None):
        for k in range(0, len(inp), a.ans_chunk):
            o = model.model(input_ids=T(inp[k:k + a.ans_chunk]), past_key_values=past, use_cache=True); past = o.past_key_values
            s = slice(k, k + a.ans_chunk)
            l = chunk_loss(o.last_hidden_state, torch.tensor(x["c"][s], device=dev), it["ids"][s].to(dev), it["lp"][s].to(dev))
            if scale is not None:
                (scale * l[0]).backward(); detach(past)
            tot[:3] += l.detach().float().cpu(); del o, l
    return tot, len(x["c"])


def evaluate(tag):
    model.eval(); out = []
    for on in (True, False):
        ACT[0] = on; t = torch.zeros(6, dtype=torch.float64)
        with torch.no_grad():
            for x in val[rank::world]:
                l, n = row_loss(x); t[:4] += l.double(); t[4] += n; t[5] += a.pwin if window(x) else 0
        if world > 1:
            t = t.cuda(); dist.all_reduce(t); t = t.cpu()
        out += [(t[1] / t[4]).item(), (t[2] / t[4]).item(), (t[3] / max(1, t[5])).item()]
    ACT[0] = True; model.train()
    if rank == 0: print(f"{tag} val act-int8 KD {out[0]:.4f} CE {out[1]:.4f} prompt-window KD {out[2]:.4f} | act-float KD {out[3]:.4f} CE {out[4]:.4f} "
                        f"prompt-window KD {out[5]:.4f} ({len(val)} rows)", flush=True)
    return out


if rank == 0:
    print(f"rows train {len(train)} val {len(val)} (val meetings {len(val_m)}), wrapped {len(wrapped)}, LoRA {sum(p.numel() for p in lora) / 1e6:.1f} M, row gains {sum(q.g.numel() for q in wrapped.values())}, activation gains {len(gains)} ({ndis} shared inputs set to the median of differing scales), "
          f"prompt tokens max {max(len(x['p']) for x in data)}", flush=True)
evaluate("step 0")
if a.eval_only: sys.exit(0)
opt = torch.optim.AdamW(groups, weight_decay=0.0)
per_ep = math.ceil(len(train) / a.accum); steps = a.max_steps or math.ceil(per_ep * a.epochs)
sched = get_cosine_schedule_with_warmup(opt, min(20, max(1, steps // 10)), steps)
save_at = {round(per_ep * (i + 1) / a.saves_per_epoch) for i in range(math.ceil(a.epochs * a.saves_per_epoch))} | {steps}
model.train(); step = 0; rs = random.Random(a.seed); t0 = time.time()
while step < steps:
    order = list(range(len(train))); rs.shuffle(order)
    for b in range(0, len(order), a.accum):
        batch = [train[j] for j in order[b:b + a.accum]]; denom = sum(len(x["c"]) for x in batch); run = torch.zeros(4)
        modes = [a.act == "on" or (a.act == "mix" and rs.random() < 0.5) for _ in batch]
        for x, on in list(zip(batch, modes))[rank::world]:
            ACT[0] = on; l, _ = row_loss(x, 1.0 / denom); run += l
        ACT[0] = True
        if world > 1:
            for p in params:
                if p.grad is None: p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad)
            t = run.cuda().double(); dist.all_reduce(t); run = t.cpu()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
        log = rank == 0 and (step % 5 == 0 or step == 1); ch = refresh(log)
        if log:
            print(f"step {step}/{steps} loss {run[0] / denom:.4f} KD {run[1] / denom:.4f} CE {run[2] / denom:.4f} window KD {run[3] / (a.pwin * len(batch)):.4f} "
                  f"gnorm {gn:.3f} lr {sched.get_last_lr()[0]:.2e} ints changed {ch / N_INT:.3%} row gain |mean| {sum(q.g.abs().mean().item() for q in wrapped.values()) / len(wrapped):.4f} "
                  f"act gain |mean| {sum(g.abs().item() for g in gains.values()) / len(gains):.4f} {time.time() - t0:.0f}s", flush=True)
        if step in save_at:
            evaluate(f"step {step}")
            if rank == 0: save(os.path.join(a.out, f"step{step}"))
        if step >= steps: break
if world > 1: dist.destroy_process_group()
