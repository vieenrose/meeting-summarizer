"""2026-11-12 DPO for one-pass summaries with 11k-60k-token prompts on one 32 GB GPU (Bolt / Gemma-4 E4B, BF16 + LoRA).
Memory recipe (measured, job c489e4e2): frozen embed_tokens_per_layer + vision/audio towers on CPU (GPU weights 14.8 -> 8.7 GB,
logits identical); prompt prefix without gradient in 2k chunks into the KV cache (cache vs full loss within 0.015); answer with
gradient in --ans-chunk tokens, backward per chunk, cache detached between chunks -> 60k prompt = 21 GB, ~9 s. The gradient flows
through answer positions only (cosine 0.67-0.80 vs exact on NLL at 8-16k). --exact = full backprop with layer checkpointing
(fits up to ~20k tokens) for the A/B; --grad-check N prints the DPO-gradient cosine detached vs exact on N pairs and exits.
Loss as distill/dpo_hf.py: label-smoothed DPO on the margin vs the base + NLL anchor on the whole chosen incl. <turn|>.
Rows: {"session", "prompt" (messages), "chosen", "rejected", "weight"}. Reference log-probs cached in ROWS.ref.<md5 of the base path>.json.
"""
import argparse, copy, hashlib, json, math, os, random, time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--rows", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=float, default=2); ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--rank", type=int, default=16); ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--beta", type=float, default=0.1); ap.add_argument("--nll", type=float, default=0.2)
ap.add_argument("--label-smooth", type=float, default=0.1); ap.add_argument("--val-sessions", type=int, default=12)
ap.add_argument("--targets", default=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj)$")
ap.add_argument("--ans-chunk", type=int, default=500); ap.add_argument("--pre-chunk", type=int, default=2048)
ap.add_argument("--exact", action="store_true"); ap.add_argument("--grad-check", type=int, default=0)
ap.add_argument("--max-prompt", type=int, default=0, help="keep only pairs whose prompt has at most this many tokens (0 = all)")
ap.add_argument("--shuffle-labels", action="store_true", help="control arm: swap chosen/rejected in a random half of the pairs")
ap.add_argument("--saves-per-epoch", type=int, default=2); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model
random.seed(a.seed); torch.manual_seed(a.seed); dev = "cuda:0"
tok = AutoTokenizer.from_pretrained(a.base)
rows = [json.loads(l) for l in open(a.rows)]


def enc(r):
    p = tok(tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)["input_ids"]
    if "prefix" in r:   # sentence-level pair: the prompt continues with the model's own summary up to the sentence; no end token
        p = p + tok(r["prefix"], add_special_tokens=False)["input_ids"] if r["prefix"] else p
        c, j = (tok(r[k], add_special_tokens=False)["input_ids"] for k in ("chosen", "rejected"))
    else:
        c, j = (tok(r[k] + "<turn|>", add_special_tokens=False)["input_ids"] for k in ("chosen", "rejected"))
    # key = the whole context (prompt + prefix) and both continuations: the same pair after two different prefixes has two reference log-probs
    h = hashlib.md5(chr(0).join([json.dumps(r["prompt"], ensure_ascii=False, sort_keys=True), r.get("prefix") or "", r["chosen"], r["rejected"]]).encode()).hexdigest()[:14]
    return {"key": f"{r['session']}|{h}", "session": r["session"], "p": p, "c": c, "r": j, "w": r.get("weight", 1.0)}


data = [enc(r) for r in rows]
if a.max_prompt: data = [x for x in data if len(x["p"]) <= a.max_prompt]
if a.shuffle_labels:
    rs = random.Random(1)
    for x in data:
        if rs.random() < 0.5: x["c"], x["r"] = x["r"], x["c"]; x["key"] += "|sw"
meet = lambda s: s.split("__p")[0]   # held out by MEETING: the parts of a meeting share speakers and topics (review finding 2026-11-16)
sessions = sorted({meet(x["session"]) for x in data}); val_s = set(random.Random(0).sample(sessions, min(a.val_sessions, max(1, len(sessions) // 5))))
train = [x for x in data if meet(x["session"]) not in val_s]; val = [x for x in data if meet(x["session"]) in val_s]

model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")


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
model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, target_modules=a.targets, lora_dropout=0.0))
b = model.base_model.model; params = [p for p in model.parameters() if p.requires_grad]; model.train()
print(f"pairs train {len(train)} val {len(val)} (val meetings {len(val_s)}), trainable {sum(p.numel() for p in params) / 1e6:.1f} M, prompt tokens max {max(len(x['p']) for x in data)}", flush=True)
T = lambda v: torch.tensor([v], device=dev)


def lp_sum(h, y, step=256):   # sum of target log-probs; lm_head (262k vocab) chunked and recomputed at backward
    f = lambda hh, yy: -F.cross_entropy(b.lm_head(hh).float()[0], yy, reduction="sum")
    return sum(checkpoint(f, h[:, k:k + step], y[k:k + step], use_reentrant=False) for k in range(0, y.shape[0], step))


def prefix(p):   # cache over p[:-1]; the last prompt token is the first input of the answer step
    past = None
    with torch.no_grad():
        for k in range(0, len(p) - 1, a.pre_chunk):
            past = b.model(input_ids=T(p[k:min(len(p) - 1, k + a.pre_chunk)]), past_key_values=past, use_cache=True).past_key_values
    return past


def answer(past, p, c, coef=None):   # log p(c | p); with coef: backward(coef * logp) per chunk, cache detached between chunks
    inp = [p[-1]] + c[:-1]; tot = 0.0; past = copy.deepcopy(past)
    with torch.set_grad_enabled(coef is not None):
        for k in range(0, len(c), a.ans_chunk):
            o = b.model(input_ids=T(inp[k:k + a.ans_chunk]), past_key_values=past, use_cache=True); past = o.past_key_values
            l = lp_sum(o.last_hidden_state, torch.tensor(c[k:k + a.ans_chunk], device=dev)); tot += l.item()
            if coef is not None:
                (coef * l).backward()
                for ly in past.layers:
                    for at in ("keys", "values"):
                        if getattr(ly, at, None) is not None: setattr(ly, at, getattr(ly, at).detach())
            del o, l
    return tot


def exact(p, c, coef=None):   # full backprop (layer checkpointing must be enabled by the caller when coef is given)
    with torch.set_grad_enabled(coef is not None):
        h = b.model(input_ids=T(p + c[:-1]), use_cache=False).last_hidden_state[:, len(p) - 1:]
        l = lp_sum(h, torch.tensor(c, device=dev))
        if coef is not None: (coef * l).backward()
    return l.item()


rf = a.rows + f".ref.{hashlib.md5(os.path.realpath(a.base).encode()).hexdigest()[:8]}.json"; ref = json.load(open(rf)) if os.path.exists(rf) else {}   # one cache per base model
todo = [x for x in data if x["key"].replace("|sw", "") not in ref]
if todo:
    t0 = time.time()
    with model.disable_adapter():
        for i, x in enumerate(todo):
            past = prefix(x["p"]); k = x["key"].endswith("|sw"); c, r = (x["r"], x["c"]) if k else (x["c"], x["r"])
            ref[x["key"].replace("|sw", "")] = [answer(past, x["p"], c), answer(past, x["p"], r)]; del past
            if i % 20 == 0: print(f"ref {i}/{len(todo)} {time.time() - t0:.0f}s", flush=True); json.dump(ref, open(rf, "w"))
    json.dump(ref, open(rf, "w"))
for x in data:
    v = ref[x["key"].replace("|sw", "")]; x["ref"] = v[::-1] if x["key"].endswith("|sw") else v


def coefs(x, pc, pr, scale):   # d loss / d logp for chosen and rejected
    mg = (pc - x["ref"][0]) - (pr - x["ref"][1]); e = a.label_smooth; s = lambda z: 1 / (1 + math.exp(-z)); ls = lambda z: -math.log1p(math.exp(-z)) if z > -30 else z
    loss = -((1 - e) * ls(a.beta * mg) + e * ls(-a.beta * mg)) * x["w"] + a.nll * (-pc) / len(x["c"])
    g = -x["w"] * a.beta * ((1 - e) * s(-a.beta * mg) - e * s(a.beta * mg))
    return loss, mg, (g - a.nll / len(x["c"])) * scale, -g * scale


def step_pair(x, scale, mode=None):   # accumulates gradients; returns loss, margin
    if (mode or ("exact" if a.exact else "det")) == "exact":
        with torch.no_grad(): pc, pr = exact(x["p"], x["c"]), exact(x["p"], x["r"])
        loss, mg, cc, cr = coefs(x, pc, pr, scale); exact(x["p"], x["c"], cc); exact(x["p"], x["r"], cr)
    else:
        past = prefix(x["p"]); pc, pr = answer(past, x["p"], x["c"]), answer(past, x["p"], x["r"])
        loss, mg, cc, cr = coefs(x, pc, pr, scale); answer(past, x["p"], x["c"], cc); answer(past, x["p"], x["r"], cr); del past
    return loss, mg


def evaluate(tag):
    if not val: return
    m = acc = ls = 0.0
    for x in val:
        past = prefix(x["p"]); l, g, _, _ = coefs(x, answer(past, x["p"], x["c"]), answer(past, x["p"], x["r"]), 1.0); del past; m += g; acc += g > 0; ls += l
    print(f"  val[{tag}] loss {ls / len(val):.4f} margin {m / len(val):.3f} acc {acc / len(val):.3f}", flush=True)


ck = {"use_reentrant": False}
if a.grad_check:
    flat = lambda: torch.cat([p.grad.float().flatten() for n, p in model.named_parameters() if "lora_B" in n])
    for x in sorted(train, key=lambda x: len(x["p"]))[:a.grad_check]:
        step_pair(x, 1.0, "det"); gd = flat().clone(); model.zero_grad()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=ck); step_pair(x, 1.0, "exact"); ge = flat().clone(); model.zero_grad(); model.gradient_checkpointing_disable()
        print(f"grad-check prompt {len(x['p'])} chosen {len(x['c'])} rejected {len(x['r'])}: DPO grad cos {F.cosine_similarity(gd, ge, dim=0).item():.3f} norm det/exact {(gd.norm() / ge.norm()).item():.3f}", flush=True)
    raise SystemExit
if a.exact: model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=ck); model.enable_input_require_grads()
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0); per = math.ceil(len(train) / a.accum); steps = math.ceil(per * a.epochs)
sched = get_cosine_schedule_with_warmup(opt, max(1, steps // 10), steps); save_at = {round(per * (i + 1) / a.saves_per_epoch) for i in range(a.saves_per_epoch)}
if a.exact: model.gradient_checkpointing_disable()
evaluate("init"); step = 0; t0 = time.time()
if a.exact: model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=ck)
for ep in range(math.ceil(a.epochs)):
    random.shuffle(train)
    for i in range(0, len(train), a.accum):
        if step >= steps: break
        bt = train[i:i + a.accum]; run = mg = 0.0
        for x in bt:
            l, g = step_pair(x, 1.0 / len(bt)); run += l; mg += g
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item(); opt.step(); sched.step(); opt.zero_grad(); step += 1
        print(f"ep {ep} step {step}/{steps} loss {run / len(bt):.4f} margin {mg / len(bt):.3f} gnorm {gn:.3f} {time.time() - t0:.0f}s", flush=True)
        if (step - ep * per) in save_at or step == steps:
            if a.exact: model.gradient_checkpointing_disable()
            evaluate(f"step {step}"); model.save_pretrained(f"{a.out}/step{step}"); print("saved", f"{a.out}/step{step}", flush=True)
            if a.exact: model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=ck)
