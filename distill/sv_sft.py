"""2026-11-16 S2: listwise self-verifier LoRA for Bolt (one pass per part, reusing the generation KV cache).
Sequence = [gen prompt + Bolt's own output] (PREFIX: adapter OFF, no grad = exactly the phone's cached KV from the base generator)
         + [verification turn + verdict lines] (SUFFIX: adapter ON, grad; loss only on the 是/否 tokens).
Memory recipe from distill/dpo_long.py (CPU per-layer embeddings, prefix in chunks, suffix in chunks with detached cache).
--eval-only: AUC on --dev with the adapter (or base with --base-only), P(否) = softmax over {是, 否} at each verdict position.
rows: distill/sv_build.py. Weighted loss: --pos-weight on 否 targets (contradicted share ~19 %).
"""
import argparse, copy, json, math, os, random, sys, time
import torch, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.dirname(__file__)); from sv_build import verify_msg

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="/home/luigi/models/bolt-bf16"); ap.add_argument("--rows"); ap.add_argument("--dev", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--epochs", type=float, default=1); ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--rank", type=int, default=16); ap.add_argument("--accum", type=int, default=8); ap.add_argument("--pos-weight", type=float, default=2.0)
ap.add_argument("--targets", default=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$")
ap.add_argument("--ans-chunk", type=int, default=1024); ap.add_argument("--pre-chunk", type=int, default=2048)
ap.add_argument("--max-prompt", type=int, default=34000); ap.add_argument("--evals", type=int, default=3); ap.add_argument("--dev-max", type=int, default=0)
ap.add_argument("--adapter"); ap.add_argument("--eval-only", action="store_true"); ap.add_argument("--base-only", action="store_true")
ap.add_argument("--shuffle-labels", action="store_true"); ap.add_argument("--seed", type=int, default=0)
# eval context for the earlier verdict lines: true = q38 labels (teacher forcing, LEAKS the part's base rate), yes = all 是 (no decode
# needed on the phone), self = own thresholded verdicts (free-running, what a decoding phone produces)
ap.add_argument("--ctx", default="true", choices=["true", "yes", "self"]); ap.add_argument("--ctx-thr", type=float, default=0.5)
a = ap.parse_args()
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, PeftModel
random.seed(a.seed); torch.manual_seed(a.seed); dev = "cuda:0"
tok = AutoTokenizer.from_pretrained(a.base)
YES, NO = tok("是", add_special_tokens=False)["input_ids"], tok("否", add_special_tokens=False)["input_ids"]
assert len(YES) == 1 and len(NO) == 1, (YES, NO); YES, NO = YES[0], NO[0]
tmpl = lambda m, g: tok.apply_chat_template(m, tokenize=False, add_generation_prompt=g, enable_thinking=False)


def enc(r, rs=None):
    u1, a1 = {"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["assistant"]}
    labs = [l == "contradicted" for l in r["labels"]]
    if rs is not None: rs.shuffle(labs)
    pre_t = tmpl([u1, a1], False); full_t = tmpl([u1, a1, {"role": "user", "content": verify_msg(r["sentences"])}], True)
    assert full_t.startswith(pre_t), "template prefix mismatch"
    p = tok(pre_t, add_special_tokens=False)["input_ids"]; s = tok(full_t[len(pre_t):], add_special_tokens=False)["input_ids"]
    ans, tgt = [], []   # verdict lines; tgt marks the 是/否 token positions inside ans
    for i, bad in enumerate(labs):
        ids = tok(f"{i+1} ", add_special_tokens=False)["input_ids"]; ans += ids; tgt.append(len(ans)); ans.append(NO if bad else YES)
        ans += tok("\n", add_special_tokens=False)["input_ids"]
    ans += tok("<turn|>", add_special_tokens=False)["input_ids"]
    return {"session": r["session"], "part": r["part"], "p": p, "s": s + ans, "tpos": [len(s) + t for t in tgt], "bad": labs, "labels": r["labels"]}


model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")


class CpuEmb(torch.nn.Module):
    def __init__(s, e): super().__init__(); s.e = e.to("cpu")
    def forward(s, ids): return s.e(ids.cpu()).to(dev)
    def __getattr__(s, k):
        try: return super().__getattr__(k)
        except AttributeError: return getattr(super().__getattr__("e"), k)


lm = model.model.language_model; lm.embed_tokens_per_layer = CpuEmb(lm.embed_tokens_per_layer)
for t in ("audio_tower", "vision_tower"):
    if hasattr(model.model, t): getattr(model.model, t).to("cpu")
torch.cuda.empty_cache()
if a.adapter: model = PeftModel.from_pretrained(model, a.adapter, is_trainable=not a.eval_only)
else: model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, target_modules=a.targets, lora_dropout=0.0))
b = model.base_model.model; params = [p for p in model.parameters() if p.requires_grad]
T = lambda v: torch.tensor([v], device=dev)


def prefix(p):   # base weights (adapter off), no grad: identical to the generator's KV cache
    past = None
    with torch.no_grad(), model.disable_adapter():
        for k in range(0, len(p), a.pre_chunk):
            past = b.model(input_ids=T(p[k:k + a.pre_chunk]), past_key_values=past, use_cache=True).past_key_values
    return past


def suffix(past, x, train, scale=1.0):   # returns per-verdict P(否); with train: backward of weighted CE on verdict tokens
    s, tp = x["s"], x["tpos"]; inp = s[:-1]; probs = []; past = copy.deepcopy(past) if not train else past; tot = 0.0
    w = [a.pos_weight if bad else 1.0 for bad in x["bad"]]; wsum = sum(w)
    ctx = model.disable_adapter() if a.base_only else torch.enable_grad() if train else torch.no_grad()
    with ctx:
        if a.base_only: torch.set_grad_enabled(False)
        for k in range(0, len(inp), a.ans_chunk):
            o = b.model(input_ids=T(inp[k:k + a.ans_chunk]), past_key_values=past, use_cache=True); past = o.past_key_values
            sel = [(j, t) for j, t in enumerate(tp) if k <= t - 1 < k + a.ans_chunk]
            if sel:
                h = o.last_hidden_state[0, [t - 1 - k for _, t in sel]]
                lg = b.lm_head(h).float()[:, [YES, NO]]; lp = F.log_softmax(lg, -1)
                probs += lp[:, 1].exp().tolist()
                if train:
                    y = torch.tensor([int(x["bad"][j]) for j, _ in sel], device=dev); ww = torch.tensor([w[j] for j, _ in sel], device=dev)
                    l = -(lp.gather(1, y[:, None])[:, 0] * ww).sum() / wsum
                    (l * scale).backward(); tot += l.item()
            if train:
                for ly in past.layers:
                    for at in ("keys", "values"):
                        if getattr(ly, at, None) is not None: setattr(ly, at, getattr(ly, at).detach())
            del o
        torch.set_grad_enabled(True)
    return probs, tot


def suffix_free(past, x):   # eval only: verdict i never sees a q38 label (see --ctx)
    s, probs, prev = list(x["s"]), [], 0; past = copy.deepcopy(past)
    with torch.no_grad():
        for t in x["tpos"]:
            o = b.model(input_ids=T(s[prev:t]), past_key_values=past, use_cache=True); past = o.past_key_values
            p = F.softmax(b.lm_head(o.last_hidden_state[0, -1:]).float()[:, [YES, NO]], -1)[0, 1].item(); probs.append(p)
            s[t] = NO if (a.ctx == "self" and p >= a.ctx_thr) else YES; prev = t; del o
    return probs


def auc(pos, neg):
    if not pos or not neg: return float("nan")
    v = sorted([(p, 1) for p in pos] + [(q, 0) for q in neg]); r = [0.0] * len(v); i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[j + 1][0] == v[i][0]: j += 1
        for k in range(i, j + 1): r[k] = (i + j) / 2 + 1
        i = j + 1
    return (sum(r[k] for k in range(len(v)) if v[k][1]) - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def evaluate(tag, devset, dump=None):
    model.eval(); out = []
    for x in devset:
        past = prefix(x["p"]); pr = suffix(past, x, False)[0] if a.ctx == "true" else suffix_free(past, x); del past
        out += [{"part": x["part"], "label": l, "p_no": p} for l, p in zip(x["labels"], pr)]
    model.train()
    con = [o["p_no"] for o in out if o["label"] == "contradicted"]; sup = [o["p_no"] for o in out if o["label"] == "supported"]
    uns = [o["p_no"] for o in out if o["label"] == "unsupported"]; n = len(out)
    msg = f"  dev[{tag}] n={n} AUC contr-vs-sup {auc(con, sup):.3f} contr-vs-rest {auc(con, sup + uns):.3f}"
    for t in (0.3, 0.5, 0.7):
        keep = [o for o in out if o["p_no"] < t]; kc = sum(o["label"] == "contradicted" for o in keep)
        msg += f" | thr{t}: drop contr {1 - kc / max(1, len(con)):.0%} sup {1 - sum(o['label'] == 'supported' for o in keep) / max(1, len(sup)):.0%} share {kc / max(1, len(keep)):.1%}"
    print(msg, flush=True)
    if dump: json.dump(out, open(dump, "w"))


devset = [enc(json.loads(l)) for l in open(a.dev)]
devset = [x for x in devset if len(x["p"]) <= a.max_prompt]
if a.dev_max: devset = random.Random(0).sample(devset, min(a.dev_max, len(devset)))
print(f"dev parts {len(devset)} sentences {sum(len(x['bad']) for x in devset)}", flush=True)
os.makedirs(a.out, exist_ok=True)
if a.eval_only:
    evaluate("base" if a.base_only else "adapter", devset, os.path.join(a.out, "dev_probs.json")); raise SystemExit
rs = random.Random(1) if a.shuffle_labels else None
train = [x for x in (enc(json.loads(l), rs) for l in open(a.rows)) if len(x["p"]) <= a.max_prompt]
print(f"train parts {len(train)} sentences {sum(len(x['bad']) for x in train)} max prompt {max(len(x['p']) for x in train)}", flush=True)
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0); per = math.ceil(len(train) / a.accum); steps = math.ceil(per * a.epochs)
sched = get_cosine_schedule_with_warmup(opt, max(1, steps // 10), steps); ev_at = {round(steps * (i + 1) / a.evals) for i in range(a.evals)}
model.train(); step = 0; t0 = time.time()
for ep in range(math.ceil(a.epochs)):
    random.shuffle(train)
    for i in range(0, len(train), a.accum):
        if step >= steps: break
        bt = train[i:i + a.accum]; run = 0.0
        for x in bt:
            past = prefix(x["p"]); _, l = suffix(past, x, True, 1.0 / len(bt)); run += l; del past
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item(); opt.step(); sched.step(); opt.zero_grad(); step += 1
        print(f"ep {ep} step {step}/{steps} loss {run / len(bt):.4f} gnorm {gn:.3f} {time.time() - t0:.0f}s", flush=True)
        if step in ev_at:
            model.save_pretrained(f"{a.out}/step{step}"); evaluate(f"step {step}", devset, f"{a.out}/step{step}/dev_probs.json")
