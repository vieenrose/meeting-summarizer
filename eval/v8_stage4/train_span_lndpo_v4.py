#!/usr/bin/env python3
"""Prime8 g2_stage4 step 4.5: Span-LN-DPO with a g1_v4 quadratic KL barrier.

Loss (Carbon arbitration, section C of carbon_prime8_v3_s40_arb.md), per optimizer step on a
batch B of 16 pairs:

    dpo_i  = -log sigmoid( beta * ( sum_t ww_t (lp_theta - lp_ref)(y_w,t) / sum_t ww_t
                                  - sum_t wl_t (lp_theta - lp_ref)(y_l,t) / sum_t wl_t ) )
    nll_i  =  sum_t u_t (-lp_theta(y_w,t)) / sum_t u_t
    L      =  mean_i( dpo_i + lambda_i * nll_i )  +  25 * max(0, KL_hat(theta || g1_v4) - 0.075)^2

KL_hat is the k3 estimator mean over every response token of the batch (y_w and y_l), computed
from the precomputed per-token g1_v4 log-probs (``g1_v4_logprobs.pt``), so training needs no
second model in VRAM.

Token weights:
  * brief_repair : difflib alignment of y_w/y_l token ids, w = 5.0 on repaired (y_w) / erroneous
                   (y_l) tokens, 1.0 elsewhere; NLL u = 2.0 on repaired tokens, 1.0 elsewhere.
  * brief_spark  : w_w = 1.0 uniform, w_l = 5.0 on Spark-flagged sentences / chars beyond 450
                   stripped chars, 1.0 elsewhere (char spans stored in the pair, mapped to tokens).
  * rag_abs      : w = 3.0 on response tokens t < 10 (abstain switch), 0.5 afterwards, on both
                   sides; NLL u = 2.0 on t < 10, 1.0 elsewhere.
  * rag_ans_cite / title : uniform 1.0.
  lambda_NLL = 0.35 brief_repair / 0.25 brief_spark (Carbon W_CLEAN arbitration), 0.50 others.

Gradient: the batch loss is non-linear (sigmoid margins + batch-level barrier), so it is done in two
passes. Pass 1 (no grad) gets every response log-prob; ``autograd.grad`` of the loss with respect to
those detached per-token log-probs gives exact per-token coefficients; pass 2 recomputes each
sequence with grad and back-propagates ``sum(coeff * lp)``. This is the exact gradient of L.

CPU-only paths: ``--dry-run`` and the unit tests never touch a GPU. The real run needs exactly one
visible GPU (set CUDA_VISIBLE_DEVICES yourself).
"""
import argparse
import difflib
import json
import math
import os
import pathlib
import random
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

STAGE4_DIR = "/media/big-disk-2/bolt/tmp/v8_brief_g2_stage4"
STEP_DIR = os.path.join(STAGE4_DIR, "step44_45")
DEFAULT_PAIRS = os.path.join(STEP_DIR, "g2_span_lndpo_288_v4.jsonl")
DEFAULT_REF = os.path.join(STEP_DIR, "ref_logprobs.pt")
DEFAULT_G1 = os.path.join(STEP_DIR, "g1_v4_logprobs.pt")
DEFAULT_INIT_CKPT = os.path.join(STAGE4_DIR, "r5_sft_ckpt", "step_100")
DEFAULT_OUT = os.path.join(STAGE4_DIR, "g2_stage4_ckpts")

# ---- hyper-parameters fixed by the Carbon arbitration ---------------------------------------
STEPS = 36
BATCH = 16
LR = 1.2e-6
MIN_LR = 2.0e-7
WARMUP = 4
BETA = 0.25
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
SAVE_STEPS = (18, 24, 30, 36)
EXPECTED_LORA_TENSORS = 516
KL_THRESHOLD = 0.075
KL_COEF = 25.0
W_EDIT = 5.0          # difflib repaired / error tokens
W_CLEAN_REPAIR = 0.15  # Carbon binding arbitration (PR #11 P1-2)
W_CLEAN_SPARK = 0.20
W_CLEAN = W_CLEAN_REPAIR  # legacy alias = repair default
W_ABS_HEAD = 3.0
W_ABS_TAIL = 0.5
ABS_PREFIX_TOKENS = 10
U_EDIT = 2.0          # NLL boost on repaired tokens (the "2x repaired-span boost")
U_OTHER = 0.50
U_ABS_HEAD = 2.0

# stratified batch: 12 BRIEF_500 (7 surgical repair + 5 Spark-gated) + 2 RAG_ABS + 1 RAG_ANS_CITE + 1 TITLE
STRATUM_QUOTAS = {"brief_repair": 7, "brief_spark": 5, "rag_abs": 2, "rag_ans_cite": 1, "title": 1}
STRATUM_CFG = {
    "brief_repair": {"mode": "span_repair", "lam": 0.35},
    "brief_spark": {"mode": "span_spark", "lam": 0.25},
    "rag_abs": {"mode": "prefix", "lam": 0.50},
    "rag_ans_cite": {"mode": "uniform", "lam": 0.50},
    "title": {"mode": "uniform", "lam": 0.50},
}


# =============================================================================================
# Pure math (unit-tested on CPU)
# =============================================================================================
def diff_token_weights(w_ids, l_ids, w_edit=W_EDIT, w_clean=W_CLEAN_REPAIR):
    """difflib token-span alignment between the chosen and rejected response token ids.

    y_w tokens in ``replace``/``insert`` opcodes (the repair) and y_l tokens in ``replace``/``delete``
    opcodes (the error) get ``w_edit``; ``equal`` tokens get ``w_clean``.
    Returns (ww, wl, w_mask, l_mask) with float weight tensors and boolean edit masks.
    """
    w_ids = [int(x) for x in w_ids]
    l_ids = [int(x) for x in l_ids]
    sm = difflib.SequenceMatcher(a=w_ids, b=l_ids, autojunk=False)
    w_mask = [False] * len(w_ids)
    l_mask = [False] * len(l_ids)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        for i in range(i1, i2):
            w_mask[i] = True
        for j in range(j1, j2):
            l_mask[j] = True
    ww = torch.tensor([w_edit if m else w_clean for m in w_mask], dtype=torch.float32)
    wl = torch.tensor([w_edit if m else w_clean for m in l_mask], dtype=torch.float32)
    return ww, wl, torch.tensor(w_mask, dtype=torch.bool), torch.tensor(l_mask, dtype=torch.bool)


def prefix_weights(n, k=ABS_PREFIX_TOKENS, w_head=W_ABS_HEAD, w_tail=W_ABS_TAIL):
    """RAG_ABS abstain-switch weights: w_head on response tokens t < k, w_tail afterwards."""
    t = torch.arange(n)
    return torch.where(t < k, torch.tensor(float(w_head)), torch.tensor(float(w_tail)))


def char_spans_to_token_weights(offsets, spans, w_in=W_EDIT, w_out=W_CLEAN_SPARK):
    """Weight tokens whose [start, end) char offset overlaps any [s, e) span.

    ``offsets`` are per-token (start, end) char offsets relative to the response text; empty tokens
    (start == end) never match. Returns (weights, mask).
    """
    mask = []
    for (a, b) in offsets:
        hit = b > a and any(a < e and b > s for (s, e) in spans)
        mask.append(bool(hit))
    w = torch.tensor([w_in if m else w_out for m in mask], dtype=torch.float32)
    return w, torch.tensor(mask, dtype=torch.bool)


def stratified_batches(by_stratum, quotas=None, steps=STEPS, seed=42):
    """Deterministic stratified minibatches.

    ``by_stratum`` maps stratum -> list of pair ids. Every batch holds exactly ``quotas[s]`` distinct
    ids of every stratum. Each stratum is consumed as a stream of seeded permutations (one per
    epoch), items repeated within a batch are pushed to the end of the next permutation.
    Returns a list of ``steps`` lists of (stratum, id).
    """
    quotas = dict(quotas or STRATUM_QUOTAS)
    rng = random.Random(seed)
    order = {}
    pos = {}
    for s in sorted(quotas):
        items = list(by_stratum[s])
        if not (len(set(items)) == len(items)):
            raise ValueError(f'duplicate ids in stratum {s}')
        if not (len(items) >= quotas[s]):
            raise ValueError(f'stratum {s}: {len(items)} pairs < quota {quotas[s]}')
        order[s] = []
        pos[s] = 0
    batches = []
    for _ in range(steps):
        batch = []
        for s in sorted(quotas):
            items = list(by_stratum[s])
            taken = []
            while len(taken) < quotas[s]:
                if pos[s] >= len(order[s]):
                    perm = items[:]
                    rng.shuffle(perm)
                    seen = set(taken)
                    perm = [x for x in perm if x not in seen] + [x for x in perm if x in seen]
                    order[s], pos[s] = perm, 0
                x = order[s][pos[s]]
                pos[s] += 1
                if x in taken:  # only possible at an epoch boundary; defer to later in this epoch
                    order[s].append(x)
                    continue
                taken.append(x)
            batch.extend((s, x) for x in taken)
        batches.append(batch)
    return batches


def lr_at(step0, lr=LR, min_lr=MIN_LR, warmup=WARMUP, total=STEPS):
    """Linear warmup over ``warmup`` steps, then cosine decay to ``min_lr`` (step0 is 0-based)."""
    if step0 < warmup:
        return lr * (step0 + 1) / warmup
    prog = (step0 - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def kl_k3(lp_theta, lp_g1):
    """Mean k3 estimator of the REVERSE KL(student || g1_v4) over pair tokens: r - 1 - log r, r = pi_g1/pi_theta.
    Training-side barrier proxy only; Gate G5 measures the FORWARD KL(g1_v4 || student) on greedy
    g1_v4 continuations (eval_stage4_7gates.py). The two bound different divergences/token sets."""
    log_r = lp_g1 - lp_theta
    return (torch.exp(log_r) - 1.0 - log_r).mean()


def kl_barrier(kl, threshold=KL_THRESHOLD, coef=KL_COEF):
    """Quadratic hinge: coef * max(0, kl - threshold)^2."""
    return coef * torch.clamp(kl - threshold, min=0.0) ** 2


def weighted_mean(x, w):
    return (w * x).sum() / w.sum()


def span_lndpo_loss(items, beta=BETA, kl_threshold=KL_THRESHOLD, kl_coef=KL_COEF):
    """Batch loss. Each item: dict with lw, ll (lp_theta over y_w / y_l response tokens), rw, rl
    (ref = r5_sft), gw, gl (g1_v4), ww, wl, uw (weights), lam (float). Returns (loss, stats)."""
    per_item = []
    dpo_vals, nll_vals, margins = [], [], []
    all_theta, all_g1 = [], []
    for it in items:
        dw = weighted_mean(it["lw"] - it["rw"], it["ww"])
        dl = weighted_mean(it["ll"] - it["rl"], it["wl"])
        margin = beta * (dw - dl)
        dpo = -F.logsigmoid(margin)
        nll = weighted_mean(-it["lw"], it["uw"])
        per_item.append(dpo + it["lam"] * nll)
        dpo_vals.append(dpo.detach())
        nll_vals.append(nll.detach())
        margins.append(margin.detach())
        all_theta.extend([it["lw"], it["ll"]])
        all_g1.extend([it["gw"], it["gl"]])
    main = torch.stack(per_item).mean()
    kl = kl_k3(torch.cat(all_theta), torch.cat(all_g1))
    barrier = kl_barrier(kl, kl_threshold, kl_coef)
    loss = main + barrier
    stats = {
        "loss": float(loss.detach()),
        "dpo": float(torch.stack(dpo_vals).mean()),
        "nll": float(torch.stack(nll_vals).mean()),
        "margin": float(torch.stack(margins).mean()),
        "kl_hat": float(kl.detach()),
        "barrier": float(barrier.detach()),
        "barrier_active": bool(kl.detach() > kl_threshold),
    }
    return loss, stats


def per_token_grads(items, **kw):
    """Exact d loss / d lp_theta for every response token (leaf copies), plus the stats.

    Returns (grads, stats) with grads = list of (g_w, g_l) tensors aligned with ``items``.
    """
    leaves = []
    leaf_items = []
    for it in items:
        lw = it["lw"].detach().clone().requires_grad_(True)
        ll = it["ll"].detach().clone().requires_grad_(True)
        leaves.extend([lw, ll])
        d = dict(it)
        d["lw"], d["ll"] = lw, ll
        leaf_items.append(d)
    loss, stats = span_lndpo_loss(leaf_items, **kw)
    grads = torch.autograd.grad(loss, leaves)
    return [(grads[2 * i], grads[2 * i + 1]) for i in range(len(items))], stats


# =============================================================================================
# Pair -> weights
# =============================================================================================
def build_weights(stratum, w_resp_ids, l_resp_ids, l_offsets=None, l_spans=None,
                  w_edit=W_EDIT, w_clean=None):
    """Returns dict(ww, wl, uw, lam) for one pair, from its stratum."""
    cfg = STRATUM_CFG[stratum]
    if w_clean is None:
        w_clean = W_CLEAN_REPAIR if stratum == "brief_repair" else W_CLEAN_SPARK if stratum == "brief_spark" else 1.0
    nw, nl = len(w_resp_ids), len(l_resp_ids)
    if cfg["mode"] == "span_repair":
        ww, wl, wm, lm = diff_token_weights(w_resp_ids, l_resp_ids, w_edit, w_clean)
        if not (bool(wm.any()) and bool(lm.any())):
            raise ValueError('span_repair pair without any difflib edit')
        uw = torch.where(wm, torch.tensor(U_EDIT), torch.tensor(U_OTHER))
    elif cfg["mode"] == "span_spark":
        ww = torch.ones(nw)
        if not (l_offsets is not None and l_spans):
            raise ValueError('span_spark pair needs token offsets and bad spans')
        wl, lm = char_spans_to_token_weights(l_offsets, l_spans, w_edit, w_clean)
        if not (bool(lm.any())):
            raise ValueError('span_spark pair: no rejected token overlaps a flagged span')
        uw = torch.ones(nw)
    elif cfg["mode"] == "prefix":
        ww, wl = prefix_weights(nw), prefix_weights(nl)
        uw = torch.where(torch.arange(nw) < ABS_PREFIX_TOKENS, torch.tensor(U_ABS_HEAD), torch.tensor(1.0))
    else:
        ww, wl, uw = torch.ones(nw), torch.ones(nl), torch.ones(nw)
    return {"ww": ww, "wl": wl, "uw": uw, "lam": cfg["lam"]}


# =============================================================================================
# Model plumbing
# =============================================================================================
def response_logprobs(model, ids, p_len, device):
    """Per-token log-probs of ids[p_len:] given the prefix (float32, shape [n_resp])."""
    ids = ids.unsqueeze(0).to(device)
    pos = torch.arange(p_len - 1, ids.shape[1] - 1, device=device)
    logits = model(input_ids=ids, use_cache=False, logits_to_keep=pos).logits[0].float()
    lp = F.log_softmax(logits, dim=-1)
    return lp.gather(1, ids[0, p_len:].unsqueeze(1)).squeeze(1)


def assert_ple_frozen(model, expected=EXPECTED_LORA_TENSORS):
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    if not (len(trainable) == expected):
        raise ValueError(f'expected {expected} trainable tensors, got {len(trainable)}')
    bad = [n for n in trainable if "per_layer" in n or "embed" in n.lower()]
    if not (not bad):
        raise ValueError(f'PLE/embedding tensors are trainable: {bad[:3]}')
    return len(trainable)


def train_loop(model, device, batches, data, opt, steps, save_fn=None, log=print,
               kl_threshold=KL_THRESHOLD, kl_coef=KL_COEF, beta=BETA):
    """Runs ``steps`` optimizer steps. ``data[pair_id]`` holds ids, p_len, ref/g1 log-probs, weights."""
    t0 = time.time()
    hist = []
    for step, batch in enumerate(batches[:steps], start=1):
        lr = lr_at(step - 1, total=steps)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        # pass 1: forward without grad -> per-token log-probs
        with torch.no_grad():
            items = []
            for _, pid in batch:
                d = data[pid]
                lw = response_logprobs(model, d["w_ids"], d["p_len"], device).cpu()
                ll = response_logprobs(model, d["l_ids"], d["p_len"], device).cpu()
                items.append({"lw": lw, "ll": ll, "rw": d["rw"], "rl": d["rl"], "gw": d["gw"], "gl": d["gl"],
                              "ww": d["ww"], "wl": d["wl"], "uw": d["uw"], "lam": d["lam"]})
        grads, stats = per_token_grads(items, beta=beta, kl_threshold=kl_threshold, kl_coef=kl_coef)
        # pass 2: forward with grad, back-propagate sum(coeff * lp)
        for (_, pid), (g_w, g_l) in zip(batch, grads):
            d = data[pid]
            lw = response_logprobs(model, d["w_ids"], d["p_len"], device)
            (g_w.to(device) * lw).sum().backward()
            del lw
            ll = response_logprobs(model, d["l_ids"], d["p_len"], device)
            (g_l.to(device) * ll).sum().backward()
            del ll
        gnorm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], GRAD_CLIP)
        opt.step()
        stats.update({"step": step, "lr": lr, "grad_norm": float(gnorm)})
        hist.append(stats)
        log(f"step={step}/{steps} lr={lr:.2e} loss={stats['loss']:.4f} dpo={stats['dpo']:.4f} "
            f"nll={stats['nll']:.4f} margin={stats['margin']:+.4f} kl_hat={stats['kl_hat']:.4f} "
            f"barrier={'ON' if stats['barrier_active'] else 'off'} gnorm={stats['grad_norm']:.3f} "
            f"elapsed={time.time() - t0:.1f}s")
        if save_fn is not None and (step in SAVE_STEPS or step == steps):
            save_fn(step)
    return hist


def prepare_data(rows, tok, ref, g1, w_edit=W_EDIT, w_clean=None, w_clean_repair=None, w_clean_spark=None, encode=None):
    # w_clean (legacy --clean-weight, when explicitly passed/not None) overrides W_CLEAN_REPAIR only.
    """Tokenise pairs, check them against the stored log-prob files and build all weights."""
    from precompute_stage4_logprobs import encode_pair
    encode = encode or encode_pair
    data = {}
    for r in rows:
        e = encode(tok, r["messages"], r["chosen"], r["rejected"])
        pid = r["id"]
        rd, gd = ref["items"][pid], g1["items"][pid]
        if not (torch.equal(rd['w_ids'], e['w_ids']) and torch.equal(rd['l_ids'], e['l_ids'])):
            raise ValueError(f'{pid}: token ids differ from ref_logprobs.pt (tokenizer/template drift)')
        if not (gd['ids_sha'] == rd['ids_sha']):
            raise ValueError(f'{pid}: g1_v4 log-probs were computed on other ids')
        p = e["p_len"]
        w_resp, l_resp = e["w_ids"][p:], e["l_ids"][p:]
        if not (rd['w_lp'].numel() == w_resp.numel() and gd['w_lp'].numel() == w_resp.numel()):
            raise ValueError("validation failed: rd['w_lp'].numel() == w_resp.numel() and gd['w_lp'].numel() == w_resp.numel()")
        if not (rd['l_lp'].numel() == l_resp.numel() and gd['l_lp'].numel() == l_resp.numel()):
            raise ValueError("validation failed: rd['l_lp'].numel() == l_resp.numel() and gd['l_lp'].numel() == l_resp.numel()")
        _wc = w_clean
        if _wc is None:
            _wc = w_clean_repair if r["stratum"] == "brief_repair" else w_clean_spark if r["stratum"] == "brief_spark" else None
        wts = build_weights(r["stratum"], w_resp.tolist(), l_resp.tolist(),
                            l_offsets=e.get("l_offsets"), l_spans=r.get("l_bad_spans"),
                            w_edit=w_edit, w_clean=_wc)
        data[pid] = {"w_ids": e["w_ids"], "l_ids": e["l_ids"], "p_len": p,
                     "rw": rd["w_lp"].float(), "rl": rd["l_lp"].float(),
                     "gw": gd["w_lp"].float(), "gl": gd["l_lp"].float(), **wts}
    return data


# =============================================================================================
# Dry run (CPU, synthetic) and real entry point
# =============================================================================================
class _ToyOut:
    def __init__(self, logits):
        self.logits = logits


class ToyLM(torch.nn.Module):
    """Tiny causal LM with the HF call signature used by ``response_logprobs`` (CPU tests)."""

    def __init__(self, vocab=64, dim=16, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.emb = torch.nn.Parameter(torch.randn(vocab, dim, generator=g) * 0.3)
        self.mix = torch.nn.Parameter(torch.randn(dim, dim, generator=g) * 0.3)
        self.out = torch.nn.Parameter(torch.randn(dim, vocab, generator=g) * 0.3)

    def forward(self, input_ids, use_cache=False, logits_to_keep=None):
        h = torch.tanh(self.emb[input_ids] @ self.mix)
        h = h.cumsum(dim=1) / torch.arange(1, h.shape[1] + 1).view(1, -1, 1)
        logits = h @ self.out
        if logits_to_keep is not None:
            logits = logits[:, logits_to_keep]
        return _ToyOut(logits)


def synthetic_pairs(counts=None, seed=0):
    """288 synthetic pair rows with the production strata counts (120/96/32/24/16)."""
    counts = counts or {"brief_repair": 120, "brief_spark": 96, "rag_abs": 32, "rag_ans_cite": 24, "title": 16}
    rng = random.Random(seed)
    rows = []
    for stratum, n in counts.items():
        for i in range(n):
            base = "".join(rng.choice("甲乙丙丁戊己庚辛壬癸") for _ in range(30))
            if stratum == "brief_repair":
                chosen, rejected = base + "。保留第五條。", base + "。通過第五條。"
                spans = None
            elif stratum == "brief_spark":
                chosen, rejected = base + "。本案照案通過。", base + "。本案已完成三讀。"
                spans = [[len(base) + 1, len(rejected)]]
            elif stratum == "rag_abs":
                chosen = "會議記錄中沒有提到相關內容，無法確認。"
                rejected = "根據會議，答案是三成 [M1 | 2026-08-15 | 0:20]。"
                spans = None
            elif stratum == "rag_ans_cite":
                chosen = base + " [M1 | 2026-08-15 | 0:20]"
                rejected = "M1 | 2026-08-15 | 0:20"
                spans = None
            else:
                chosen, rejected = "能源轉型對談", "## 能源轉型對談"
                spans = None
            row = {"id": f"syn_{stratum}_{i}", "stratum": stratum, "task_type": "SYN",
                   "messages": [{"role": "user", "content": f"q{i}"}],
                   "chosen": chosen, "rejected": rejected}
            if spans:
                row["l_bad_spans"] = spans
            rows.append(row)
    return rows


def dry_run():
    """Verifies batch composition, weights, loss, barrier and optimiser on synthetic CPU tensors."""
    from precompute_stage4_logprobs import CharTokenizerStub, encode_pair

    torch.manual_seed(0)
    rows = synthetic_pairs()
    if not (len(rows) == 288):
        raise ValueError("validation failed: len(rows) == 288")
    by = {}
    for r in rows:
        by.setdefault(r["stratum"], []).append(r["id"])
    batches = stratified_batches(by, steps=STEPS, seed=101)
    if not (len(batches) == 36):
        raise ValueError("validation failed: len(batches) == 36")
    for b in batches:
        counts = {}
        for s, _ in b:
            counts[s] = counts.get(s, 0) + 1
        if not (counts == STRATUM_QUOTAS):
            raise ValueError(counts)
        if not (len(b) == BATCH):
            raise ValueError("validation failed: len(b) == BATCH")
        brief = counts["brief_repair"] + counts["brief_spark"]
        if not ((brief, counts['rag_abs'], counts['rag_ans_cite'], counts['title']) == (12, 2, 1, 1)):
            raise ValueError("validation failed: (brief, counts['rag_abs'], counts['rag_ans_cite'], counts['title']) == (12, 2, 1, 1)")
    if not (sum((len(b) for b in batches)) == 576):
        raise ValueError("validation failed: sum((len(b) for b in batches)) == 576")

    tok = CharTokenizerStub()
    model = ToyLM()
    ref_model = ToyLM(seed=1)
    g1_model = ToyLM(seed=2)
    data, ref_items = {}, {}
    for r in rows:
        e = encode_pair(tok, r["messages"], r["chosen"], r["rejected"])
        p = e["p_len"]
        with torch.no_grad():
            rw = response_logprobs(ref_model, e["w_ids"], p, "cpu")
            rl = response_logprobs(ref_model, e["l_ids"], p, "cpu")
            gw = response_logprobs(g1_model, e["w_ids"], p, "cpu")
            gl = response_logprobs(g1_model, e["l_ids"], p, "cpu")
        wts = build_weights(r["stratum"], e["w_ids"][p:].tolist(), e["l_ids"][p:].tolist(),
                            l_offsets=e["l_offsets"], l_spans=r.get("l_bad_spans"))
        data[r["id"]] = {"w_ids": e["w_ids"], "l_ids": e["l_ids"], "p_len": p,
                         "rw": rw, "rl": rl, "gw": gw, "gl": gl, **wts}
        ref_items[r["id"]] = None
    # force the barrier ON in the first steps (tiny threshold) and OFF in the control run
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    hist = train_loop(model, "cpu", batches, data, opt, 6, log=lambda s: None,
                      kl_threshold=0.0, kl_coef=KL_COEF)
    if not (all((math.isfinite(h['loss']) for h in hist))):
        raise ValueError("validation failed: all((math.isfinite(h['loss']) for h in hist))")
    if not (all((h['barrier_active'] for h in hist))):
        raise ValueError('barrier should be active with threshold 0')
    if not (all((h['grad_norm'] > 0 for h in hist))):
        raise ValueError('zero gradient')
    model2 = ToyLM()
    opt2 = torch.optim.AdamW(model2.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    hist2 = train_loop(model2, "cpu", batches, data, opt2, 2, log=lambda s: None, kl_threshold=10.0)
    if not (not any((h['barrier_active'] for h in hist2))):
        raise ValueError("validation failed: not any((h['barrier_active'] for h in hist2))")
    lrs = [lr_at(s) for s in range(STEPS)]
    if not (abs(lrs[0] - LR / WARMUP) < 1e-12 and abs(lrs[WARMUP - 1] - LR) < 1e-12 and (lrs[-1] > MIN_LR)):
        raise ValueError("validation failed: abs(lrs[0] - LR / WARMUP) < 1e-12 and abs(lrs[WARMUP - 1] - LR) < 1e-12 and (lrs[-1] > MIN_LR)")
    print(f"DRY_RUN_OK: pairs={len(rows)} steps={len(batches)} batch={BATCH} quotas={STRATUM_QUOTAS} "
          f"lr={LR:.1e} beta={BETA} kl_thr={KL_THRESHOLD} save_steps={SAVE_STEPS} "
          f"loss0={hist[0]['loss']:.4f} gnorm0={hist[0]['grad_norm']:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="CPU-only check on synthetic tensors (no model, no GPU)")
    ap.add_argument("--pairs", default=DEFAULT_PAIRS)
    ap.add_argument("--ref", default=DEFAULT_REF)
    ap.add_argument("--g1", default=DEFAULT_G1)
    ap.add_argument("--init-ckpt", default=DEFAULT_INIT_CKPT, help="r5_sft adapter (also the reference policy)")
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--clean-weight", type=float, default=None,
                    help="legacy override: when passed explicitly, overrides W_CLEAN_REPAIR (Carbon default 0.15)")
    ap.add_argument("--clean-weight-repair", type=float, default=W_CLEAN_REPAIR)
    ap.add_argument("--clean-weight-spark", type=float, default=W_CLEAN_SPARK)
    args = ap.parse_args()

    if args.dry_run:
        dry_run()
        return

    for _p in [os.environ.get("DRY_MFA_V3_DIR"), str(pathlib.Path(HERE).resolve().parents[2] / "tools/litert_fused/mfa5_v8/parity/reference")] + [x for x in os.environ.get("STAGE4_SCRATCH_PATHS", "").split(os.pathsep) if x]:
        if _p:
            sys.path.insert(0, _p)
    from load_day4e_32k import load_day4e_32k
    from peft import PeftModel

    if not (torch.cuda.device_count() == 1):
        raise ValueError(f'expected exactly 1 visible GPU, got {torch.cuda.device_count()}')
    rows = [json.loads(line) for line in open(args.pairs, encoding="utf-8")]
    if not (len(rows) == 288):
        raise ValueError(f'expected 288 pairs, got {len(rows)}')
    from precompute_stage4_logprobs import pairs_sha256
    ref = torch.load(args.ref, weights_only=True)
    g1 = torch.load(args.g1, weights_only=True)
    sha = pairs_sha256(rows)
    if not (ref['meta']['pairs_sha256'] == sha and g1['meta']['pairs_sha256'] == sha):
        raise ValueError('log-prob files are stale')

    base, tok = load_day4e_32k(weight=1.0, device="cuda:0")
    data = prepare_data(rows, tok, ref, g1, w_clean=args.clean_weight, w_clean_repair=args.clean_weight_repair, w_clean_spark=args.clean_weight_spark)
    model = PeftModel.from_pretrained(base, args.init_ckpt, is_trainable=True)
    n_train = assert_ple_frozen(model)
    print(f"PLE_FREEZE_OK: trainable_tensors={n_train}", flush=True)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    # LoRA dropout would make pass 1 and pass 2 differ; force it off so the two-pass gradient is exact.
    for m in model.modules():
        if isinstance(m, torch.nn.modules.dropout._DropoutNd):
            m.p = 0.0
    if hasattr(model.config, "attention_dropout"):
        model.config.attention_dropout = 0.0

    by = {}
    for r in rows:
        by.setdefault(r["stratum"], []).append(r["id"])
    batches = stratified_batches(by, steps=args.steps, seed=args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=WEIGHT_DECAY)

    def save(step):
        path = os.path.join(args.out_dir, f"step_{step}")
        model.save_pretrained(path)
        print(f"saved {path}", flush=True)

    hist = train_loop(model, "cuda:0", batches, data, opt, args.steps, save_fn=save)
    with open(os.path.join(args.out_dir, "train_history.json"), "w", encoding="utf-8") as f:
        json.dump(hist, f, indent=2)
    print("TRAIN_SPAN_LNDPO_V4_DONE", flush=True)


if __name__ == "__main__":
    main()
