"""LoRA SFT of Gemma-4-E2B on the teacher's realtime-agent conversations (distill/build_agent_sft.py).

One row is one conversation segment -- system, journal, then (window, actions) turns -- and the
loss falls on every kept teacher turn in it at once, so a 14k-token segment trains ~4 turns for
the price of one forward pass. Everything else (system prompt, journal, transcript windows,
rejected turns) is context only.

The base is the QAT checkpoint, which the deployed Q4_0 GGUF is made from: the adapter is merged
into those weights and requantized (distill/merge_agent_lora.py).

Known Gemma-4 traps (see distill/sft_gemma.py): the 262k-entry LM head is computed only at loss
positions (logits_to_keep), and LoRA is scoped to the language model so the vision and audio
towers are left alone.
"""
import argparse
import json
import math
import os
import random
import re

import torch
import torch.utils.checkpoint
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

BASE = "google/gemma-4-E2B-it-qat-q4_0-unquantized"
TARGETS = r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"


def encode(tok, row):
    """input_ids and labels (-100 outside the loss turns) for one conversation segment."""
    msgs = row["messages"]
    kw = {"tokenize": True, "return_dict": False, "enable_thinking": False}
    ids = tok.apply_chat_template(msgs, **kw)
    labels = [-100] * len(ids)
    for i in row["loss_turns"]:
        start = len(tok.apply_chat_template(msgs[:i], add_generation_prompt=True, **kw))
        end = len(tok.apply_chat_template(msgs[:i + 1], **kw))
        assert ids[:end] == tok.apply_chat_template(msgs[:i + 1], **kw), "template is not prefix-stable"
        labels[start:end] = ids[start:end]
    return torch.tensor(ids), torch.tensor(labels)


# Templates that open every generation with an empty think block but strip think blocks from the
# history (MiniCPM5, Qwen3, Qwen3.5: ChatML; Hunyuan). Train on what the phone driver sends instead:
# every assistant turn keeps its empty think block, so the conversation is append-only and each loss
# turn is trained after exactly the prompt it is generated from. Loss on the reply and its end token.
NOTHINK = {
    "chatml-nothink": {"bos": None, "system": "<|im_start|>system\n{}<|im_end|>\n",
                       "user": "<|im_start|>user\n{}<|im_end|>\n",
                       "open": "<|im_start|>assistant\n<think>\n\n</think>\n\n", "close": "<|im_end|>", "after": "\n"},
    # LFM2.5: its generation prompt opens "<think>", which the plain history never contains, so "auto"
    # masked the reply's first token(s); train the reply right after "assistant\n" (serve nothink.jinja).
    "lfm-nothink": {"bos": "<|startoftext|>", "system": "<|im_start|>system\n{}<|im_end|>\n",
                    "user": "<|im_start|>user\n{}<|im_end|>\n",
                    "open": "<|im_start|>assistant\n", "close": "<|im_end|>", "after": "\n"},
    # K2-Horizon (Llama form, runs/base/k2-llama): its generation prompt opens "<ifm|think>"; train the
    # reply right after "assistant\n" (serve templates/k2_nothink.jinja). No BOS, no newline after im_end.
    "k2-nothink": {"bos": "", "system": "<|ifm|im_start|>system\n{}<|ifm|im_end|>",
                   "user": "<|ifm|im_start|>user\n{}<|ifm|im_end|>",
                   "open": "<|ifm|im_start|>assistant\n", "close": "<|ifm|im_end|>", "after": ""},
    "hunyuan-nothink": {"bos": "<｜hy_begin▁of▁sentence｜>", "system": "{}<｜hy_place▁holder▁no▁3｜>",
                        "user": "<｜hy_User｜>{}", "open": "<｜hy_Assistant｜><think>\n\n</think>\n",
                        "close": "<｜hy_place▁holder▁no▁2｜>", "after": ""},
}


def encode_nothink(tok, row, fmt):
    f = NOTHINK[fmt]
    pieces = [(f["bos"] if f["bos"] is not None else (tok.bos_token or ""), False)]
    for i, m in enumerate(row["messages"]):
        if m["role"] == "assistant":
            pieces.append((f["open"], False))
            pieces.append((m["content"] + f["close"], i in row["loss_turns"]))
            pieces.append((f["after"], False))
        else:
            pieces.append((f[m["role"]].format(m["content"]), False))
    ids, labels = [], []
    for text, loss in pieces:
        t = tok.encode(text, add_special_tokens=False) if text else []
        ids += t
        labels += t if loss else [-100] * len(t)
    return torch.tensor(ids), torch.tensor(labels)


def line_spans(text):
    """(stripped line, start, end) for every non-blank line of text."""
    out, pos = [], 0
    for line in text.split("\n"):
        if line.strip():
            out.append((line.rstrip(), pos, pos + len(line)))
        pos += len(line) + 1
    return out


def diff_keep(tok, content, close, other, force=False):
    """Per-token loss flags for content + close against the other side of a preference pair (Mask-DPO):
    lines both sides share, aligned by SequenceMatcher on stripped non-blank lines, leave the loss; diff
    lines, the NEXT line and the close token stay, each with the newline before it (the token that
    decides between another NOTE and NEXT). None when no line differs, unless force (then NEXT + close only)."""
    import difflib
    mine, theirs = line_spans(content), [l for l, _, _ in line_spans(other)]
    diff = [False] * len(mine)
    for op, i1, i2, _, _ in difflib.SequenceMatcher(None, [l for l, _, _ in mine], theirs, autojunk=False).get_opcodes():
        if op != "equal":
            diff[i1:i2] = [True] * (i2 - i1)
    if not force and not any(d for d, (l, _, _) in zip(diff, mine) if l != "NEXT"):
        return None
    char = [False] * len(content) + [True] * len(close)
    for d, (l, s, e) in zip(diff, mine):
        if d or l == "NEXT":
            char[max(0, s - 1):e] = [True] * (e - max(0, s - 1))
    enc = tok(content + close, add_special_tokens=False, return_offsets_mapping=True)
    return enc["input_ids"], [any(char[s:max(e, s + 1)]) for s, e in enc["offset_mapping"]]


def first_addition(chosen, rejected):
    """chosen with only its first line absent from rejected kept (recall pairs: one added NOTE)."""
    import difflib
    c, r = chosen.split("\n"), rejected.split("\n")
    keep, seen = [], False
    for op, i1, i2, _, _ in difflib.SequenceMatcher(None, [l.rstrip() for l in c], [l.rstrip() for l in r],
                                                    autojunk=False).get_opcodes():
        for l in c[i1:i2]:
            if op == "equal" or l.strip() == "NEXT" or not l.strip():
                keep.append(l)
            elif not seen:
                keep.append(l)
                seen = True
    return "\n".join(keep)


def loss_of(model, ids, labels):
    ids, labels = ids.unsqueeze(0).cuda(), labels.cuda()
    positions = (labels[1:] != -100).nonzero().squeeze(-1)   # logit at t predicts token t+1
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(input_ids=ids, logits_to_keep=positions, use_cache=False)
    logits = out.logits[0].float()
    return torch.nn.functional.cross_entropy(logits, labels[positions + 1], reduction="sum"), positions.numel()


def kd_loss_of(model, ids, labels, item, w):
    """(1 - w) * CE on the gold tokens + w * CE on the teacher's renormalized top-k distribution, from a
    distill/kd_teacher_logits.py file. The teacher may use another chat template (Gemma 4 for a Gemma 3
    student): the loss targets are the same tokens in the same order, so positions pair up by rank."""
    ids, labels = ids.unsqueeze(0).cuda(), labels.cuda()
    pos = (labels[1:] != -100).nonzero().squeeze(-1)
    assert pos.numel() == item["pos"].numel(), "KD positions do not match the rows"
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(input_ids=ids, logits_to_keep=pos, use_cache=False)
    lq = torch.log_softmax(out.logits[0].float(), -1)
    ce = torch.nn.functional.nll_loss(lq, labels[pos + 1], reduction="sum")
    tp = torch.softmax(item["lp"].float().cuda(), -1)
    soft = -(tp * lq.gather(1, item["ids"].long().cuda().clamp(max=lq.shape[1] - 1))).sum()
    return (1 - w) * ce + w * soft, pos.numel()


def self_kd_loss_of(model, teacher, ids, labels, w, all_pos=False):
    """QAT by self-distillation: (1 - w) * CE on the gold tokens + w * cross-entropy to the full-vocabulary
    distribution of the frozen float copy of the same model (recovers the quantization gap without
    fitting the labels harder). all_pos: the KD term covers every position (prompt included), CE the labels only."""
    ids, labels = ids.unsqueeze(0).cuda(), labels.cuda()
    pos = (labels[1:] != -100).nonzero().squeeze(-1)
    kpos = torch.arange(ids.shape[1] - 1, device=ids.device) if all_pos else pos
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(input_ids=ids, logits_to_keep=kpos, use_cache=False)
        with torch.no_grad():
            tl = teacher(input_ids=ids, logits_to_keep=kpos, use_cache=False).logits[0]
    sel = (labels[kpos + 1] != -100).nonzero().squeeze(-1)

    def part(lg, t):        # float softmax per chunk under checkpoint: the [T, vocab] fp32 tensors never coexist
        return -(torch.softmax(t.float(), -1) * torch.log_softmax(lg.float(), -1)).sum()
    kd = sum(torch.utils.checkpoint.checkpoint(part, out.logits[0, i:i + 1024], tl[i:i + 1024], use_reentrant=False)
             for i in range(0, kpos.numel(), 1024))
    if all_pos:             # per-label scale, so --kd-all keeps arm A's loss magnitude (and effective lr)
        kd = kd * pos.numel() / max(kpos.numel(), 1)
    ce = (torch.nn.functional.nll_loss(torch.log_softmax(out.logits[0, sel].float(), -1), labels[kpos[sel] + 1],
                                       reduction="sum") if w < 1 else kd.new_zeros(()))
    return (1 - w) * ce + w * kd, pos.numel()


def fq4(w):
    """LiteRT's dynamic int4 block-32 weights (ai_edge_quantizer min-max, symmetric): per block of 32 input
    columns, scale = max|w| / 7 rounded through bf16 then fp16, q = round(w / scale) in [-8, 7]. Straight-through."""
    W = w.reshape(w.shape[0], -1, 32)
    s = (W.detach().abs().amax(-1, keepdim=True).clamp(min=1e-9) / 7).to(torch.bfloat16).to(torch.float16).to(torch.float32)
    q = (W / s).round().clamp(-8, 7) * s
    return w + (q.reshape(w.shape) - w).detach()


def fq8(w):
    """LiteRT's dynamic int8 weights: per output channel (row), symmetric, scale = max|w| / 127."""
    s = w.detach().abs().amax(-1, keepdim=True).clamp(min=1e-9) / 127
    return w + ((w / s).round().clamp(-127, 127) * s - w).detach()


def fa8(x):
    """XNNPACK dynamic-range FC: activations quantized per row (token), asymmetric int8, on the fly."""
    x = x.float()        # under autocast x may be bf16: 8-bit mantissa cannot hold the int8 codes
    lo = x.detach().amin(-1, keepdim=True).clamp(max=0)
    hi = x.detach().amax(-1, keepdim=True).clamp(min=0)
    s = ((hi - lo) / 255).clamp(min=1e-9)
    z = (-128 - lo / s).round()
    q = ((x / s + z).round().clamp(-128, 127) - z) * s
    return (x + (q - x).detach())


def add_qat(model, bits, embed8=False, act8=False, int8_re=None):
    """Fake-quantize every linear of the decoder layers and the (tied) embedding / output head to the grid
    LiteRT's int4 block-32 / int8 channelwise export will use, so the exported model sees the weights it
    was trained with (int8 also fake-quantizes the linears' inputs like the dynamic-range kernels)."""
    F = torch.nn.functional
    fw = fq4 if bits == 4 else fq8
    fx = fa8 if (bits == 8 or act8) else (lambda x: x)   # act8: int4 weights x dynamic int8 inputs (LiteRT)
    n = 0
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and ".layers." in name:
            w = fq8 if int8_re and re.search(int8_re, name) else fw   # int8_re: these linears stay int8 at export
            mod.forward = (lambda m, w: lambda x: F.linear(fx(x), w(m.weight), m.bias))(mod, w)
            n += 1
    fe = fq8 if embed8 else fw          # embed8: embedding / head on the int8 per-row grid (kept 8-bit at export)
    emb = model.get_input_embeddings()
    emb.forward = lambda ids: F.embedding(ids, fe(emb.weight), emb.padding_idx) * (emb.embed_scale.to(emb.weight.dtype) if hasattr(emb, "embed_scale") else 1)
    head = model.get_output_embeddings()
    head.forward = lambda x: F.linear(fx(x), fe(head.weight), head.bias)
    print(f"qat{bits}: {n} linears + embedding/head fake-quantized{' (int8)' if embed8 else ''}{' act8' if act8 else ''}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="data/train/agent_sft_rows.jsonl")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--out", default="runs/sft/agent/lora")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--val-sessions", type=int, default=8)
    ap.add_argument("--targets", default=TARGETS, help="LoRA target regex (Gemma-4 default)")
    ap.add_argument("--template", choices=["auto", *NOTHINK], default="auto")
    ap.add_argument("--full", action="store_true", help="full fine-tune instead of LoRA (tiny models)")
    ap.add_argument("--kd", help="teacher top-k file from distill/kd_teacher_logits.py (same rows)")
    ap.add_argument("--kd-weight", type=float, default=0.7)
    ap.add_argument("--self-kd", action="store_true", help="with --qat4/--qat8: distill from the float copy of --base")
    ap.add_argument("--self-kd-notes-only", action="store_true", help="with --self-kd: no KD on rows that carry a \"kind\"")
    ap.add_argument("--qat4", action="store_true", help="int4 block-32 fake quantization (LiteRT export grid)")
    ap.add_argument("--qat-int8", help="with --qat4: regex of decoder linears kept on the int8 grid (e.g. 'q_proj|k_proj|v_proj')")
    ap.add_argument("--qat-act8", action="store_true", help="with --qat4: fake-quantize the linears' inputs to int8 too")
    ap.add_argument("--qat-embed8", action="store_true", help="with --qat4: embedding and head on the int8 per-row grid")
    ap.add_argument("--kd-all", action="store_true", help="with --self-kd: KD on every position, prompt included")
    ap.add_argument("--qat8", action="store_true", help="int8 channelwise weights + dynamic int8 activations (LiteRT q8)")
    ap.add_argument("--max-steps", type=int, default=-1, help="smoke test")
    ap.add_argument("--dpo", action="store_true", help="--rows are preference pairs from distill/build_dpo_pairs.py; "
                    "the reference is --base itself (log-probs computed once before training)")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--nll", type=float, default=0.2, help="weight of the chosen reply's per-token NLL (RPO)")
    ap.add_argument("--mask", action="store_true", help="with --dpo: loss only on the lines that differ between "
                    "chosen and rejected, plus NEXT and the end token (rows with a \"window\"); recall pairs keep one added NOTE")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ls", type=float, default=0.0, help="with --dpo: label smoothing eps (cDPO): a pair is flipped with prob eps")
    ap.add_argument("--dpop", type=float, default=0.0, help="with --dpo: weight of relu(ref - policy) per-token chosen log-prob (DPOP)")
    ap.add_argument("--val-rows", help="draw the val sessions from this rows file instead of --rows (keeps the split fixed when rows are added)")
    a = ap.parse_args()
    import torch.distributed as dist
    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    if world > 1:                       # data-parallel under torch.distributed.run: each rank takes
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))   # its share of every batch
    random.seed(a.seed)
    torch.manual_seed(a.seed)

    rows = [json.loads(l) for l in open(a.rows, encoding="utf-8")]
    sessions = sorted({r["session"] for r in rows} if not a.val_rows else
                      {json.loads(l)["session"] for l in open(a.val_rows, encoding="utf-8")})
    val_s = set(random.Random(0).sample(sessions, a.val_sessions))
    tok = AutoTokenizer.from_pretrained(a.base, trust_remote_code=True)
    enc = (lambda t, r: encode_nothink(t, r, a.template)) if a.template in NOTHINK else encode
    kd = torch.load(a.kd)["items"] if a.kd else [None] * len(rows)
    if a.self_kd and a.self_kd_notes_only:   # rows with a "kind" (title, prose) learn the gold alone
        kd = ["ce" if "kind" in r else None for r in rows]
    if a.dpo:                           # item = (chosen ids, labels, rejected ids, labels, weight, row index)
        masking = a.mask and a.template in NOTHINK
        if a.mask and not masking:
            raise SystemExit("--mask needs a no-think template (offsets of the content + close piece)")
        if masking and not tok.is_fast:
            raise SystemExit("--mask needs a fast tokenizer (offset mapping)")
        close = NOTHINK[a.template]["close"] if masking else ""
        no_diff = []

        after = NOTHINK[a.template]["after"] if masking else ""
        n_after = len(tok.encode(after, add_special_tokens=False)) if after else 0

        def masked(ids, labels, content, other, force=False):
            keep = diff_keep(tok, content, close, other, force)
            if keep is None:
                return None
            t_ids, flags = keep
            start = len(ids) - n_after - len(t_ids)
            assert ids[start:start + len(t_ids)].tolist() == t_ids, "content + close tokens not where expected"
            labels = labels.clone()
            for k, f in enumerate(flags):
                if not f:
                    labels[start + k] = -100
            return labels

        close_s = NOTHINK[a.template]["close"] if a.template in NOTHINK else ""
        after_s = NOTHINK[a.template]["after"] if a.template in NOTHINK else ""
        n_after_s = len(tok.encode(after_s, add_special_tokens=False)) if after_s else 0

        def span_masked(ids, labels, content, spans, close=True):
            """Mask-DPO (2503.02846): loss only on the char spans kept (+ close if close). Rows carry keep_chosen /
            keep_rejected: chosen keeps its supported sentences, rejected its unsupported ones."""
            if not (close_s and tok.is_fast):
                raise SystemExit("span masks need a no-think template and a fast tokenizer")
            char = [False] * len(content) + [close] * len(close_s)
            for s, e in spans:
                char[s:e] = [True] * (e - s)
            t = tok(content + close_s, add_special_tokens=False, return_offsets_mapping=True)
            start = len(ids) - n_after_s - len(t["input_ids"])
            assert ids[start:start + len(t["input_ids"])].tolist() == t["input_ids"], "content + close tokens not where expected"
            labels = labels.clone()
            for k, (s, e) in enumerate(t["offset_mapping"]):
                if not any(char[s:max(e, s + 1)]):
                    labels[start + k] = -100
            return labels

        def pair(r, n):
            chosen, rejected = r["chosen"], r["rejected"]
            if masking and r.get("kind") == "recall":
                chosen = first_addition(chosen, rejected)
            c = enc(tok, {"messages": r["prompt"] + [{"role": "assistant", "content": chosen}], "loss_turns": [len(r["prompt"])]})
            j = enc(tok, {"messages": r["prompt"] + [{"role": "assistant", "content": rejected}], "loss_turns": [len(r["prompt"])]})
            if masking and "window" in r:   # prose/title rows (no window) keep whole-sequence DPO
                lc, lj = masked(*c, chosen, rejected), masked(*j, rejected, chosen)
                if lc is None:
                    no_diff.append(n)
                    return None
                if lj is None:          # rejected has no line of its own (recall: base reply ⊂ chosen) -> NEXT + close
                    lj = masked(*j, rejected, chosen, force=True)
                c, j = (c[0], lc), (j[0], lj)
            if "keep_chosen" in r:
                c = (c[0], span_masked(*c, chosen, r["keep_chosen"]))
                j = (j[0], span_masked(*j, rejected, r["keep_rejected"], r.get("close_rejected", True)))
            return (*c, *j, r.get("weight", 1.0), n)
        data = [(r["session"], None, None, x) for n, r in enumerate(rows) if (x := pair(r, n)) is not None]
        train = [(None, None, x) for s, _, _, x in data if s not in val_s]
        val = [x for s, _, _, x in data if s in val_s]
        if masking:
            k = [((x[1] != -100).sum().item(), (x[3] != -100).sum().item()) for _, _, _, x in data]
            print(f"mask: dropped {len(no_diff)} pairs with no differing line; loss tokens chosen "
                  f"{sum(c for c, _ in k) / len(k):.1f}, rejected {sum(j for _, j in k) / len(k):.1f} per pair", flush=True)
        print(f"pairs train {len(train)}, val {len(val)} ({len(val_s)} sessions), longest {max(len(x[0]) for _, _, x in train)}", flush=True)
    else:
        data = [(r["session"], *enc(tok, r), kd[n]) for n, r in enumerate(rows)]
        train = [(i, l, k) for s, i, l, k in data if s not in val_s]
        val = [(i, l) for s, i, l, k in data if s in val_s]
        n_tok = sum((l != -100).sum().item() for _, l, _ in train)
        print(f"train segments {len(train)}, val {len(val)} ({len(val_s)} sessions), "
              f"loss tokens {n_tok}, longest {max(len(i) for i, _, _ in train)}", flush=True)

    # full fine-tune: fp32 master weights under bf16 autocast (pure-bf16 AdamW loses small updates)
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32 if a.full else torch.bfloat16, attn_implementation="sdpa",
                                                 trust_remote_code=True).cuda()
    teacher = None
    if a.self_kd:
        teacher = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                       trust_remote_code=True).cuda().eval().requires_grad_(False)
    if a.qat4 or a.qat8:
        add_qat(model, 4 if a.qat4 else 8, a.qat_embed8, a.qat_act8, a.qat_int8)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if not a.full:
        model.enable_input_require_grads()
    model = model if a.full else get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                                             target_modules=a.targets, task_type="CAUSAL_LM"))
    if world > 1:
        dist.init_process_group("nccl")   # after PEFT: an initialised group sends PEFT down a TP path
    if rank == 0 and not a.full:
        model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps = math.ceil(len(train) / a.accum) * a.epochs if a.max_steps < 0 else a.max_steps
    sched = get_cosine_schedule_with_warmup(opt, min(20, steps // 10), steps)

    ref = {}
    if a.dpo:                           # reference log-probs of the starting weights, computed once
        model.eval()
        with torch.no_grad():
            for _, _, _, x in data[rank::world]:
                lc, kc = loss_of(model, x[0], x[1])
                lr_, kr = loss_of(model, x[2], x[3])
                ref[x[5]] = (-lc.item(), -lr_.item(), max(1, kc), max(1, kr))
        if world > 1:
            allref = [None] * world
            dist.all_gather_object(allref, ref)
            ref = {k: v for d in allref for k, v in d.items()}
        model.train()

    drift = []                          # per-token (chosen, rejected) logp minus reference, for the logs

    def dpo_terms(x):
        rc, rr, kc, kr = ref[x[5]]
        lc, _ = loss_of(model, x[0], x[1])
        lr_, _ = loss_of(model, x[2], x[3])
        margin = (-lc - rc) - (-lr_ - rr)          # summed log-probs over the loss tokens, as in DPO
        pref = -(1 - a.ls) * torch.nn.functional.logsigmoid(a.beta * margin) \
            - a.ls * torch.nn.functional.logsigmoid(-a.beta * margin)       # cDPO label smoothing (a.ls = 0: plain DPO)
        loss = (pref + a.nll * lc / kc) * x[4]   # weight scales the NLL too
        if a.dpop:                      # DPOP: the chosen per-token log-prob may not fall below the reference
            loss = loss + a.dpop * torch.relu(rc / kc + lc / kc)
        drift.append(((-lc.item() - rc) / kc, (-lr_.item() - rr) / kr))
        return loss, margin

    def evaluate():
        if a.dpo:                       # val "loss" = minus the mean implicit-reward margin on held-out pairs
            model.eval()
            with torch.no_grad():
                ms = [(dpo_terms(x)[1].item(), x[5]) for x in val[rank::world]]
            groups = sorted({g for r in rows for g in [r.get("neg", "base")]})
            t = torch.tensor([[sum(m for m, n in ms if rows[n].get("neg", "base") == g), sum(m > 0 for m, n in ms if rows[n].get("neg", "base") == g),
                               sum(rows[n].get("neg", "base") == g for _, n in ms)] for g in groups], device="cuda", dtype=torch.float64)
            if world > 1:
                dist.all_reduce(t)
            model.train()
            if rank == 0:
                for g, (s, c, k) in zip(groups, t.tolist()):   # per negative type: swap rows saturating shows here
                    print(f"  dpo val [{g}] margin {s / max(1, k):.3f} acc {c / max(1, k):.3f} n {int(k)}", flush=True)
            t = t.sum(0)
            if rank == 0:
                print(f"  dpo val margin {t[0].item() / max(1, t[2].item()):.3f} acc {t[1].item() / max(1, t[2].item()):.3f}", flush=True)
            return -t[0].item() / max(1, t[2].item())
        model.eval()
        tot = n = 0
        with torch.no_grad():
            for ids, labels in val[rank::world]:
                l, k = loss_of(model, ids, labels)
                tot, n = tot + l.item(), n + k
        if world > 1:
            t = torch.tensor([tot, n], device="cuda", dtype=torch.float64)
            dist.all_reduce(t)
            tot, n = t[0].item(), t[1].item()
        model.train()
        return tot / max(1, n)

    v0 = evaluate()
    if rank == 0:
        print(f"step 0 val loss {v0:.4f}", flush=True)
    if a.epochs == 0:
        return
    step = 0
    tm = {}
    model.train()
    for ep in range(a.epochs):
        order = list(range(len(train)))
        random.shuffle(order)
        for b in range(0, len(order), a.accum):
            batch = [train[j] for j in order[b:b + a.accum]]
            denom = len(batch) if a.dpo else sum((l != -100).sum().item() - (1 if l[0] != -100 else 0) for _, l, _ in batch)
            run = 0.0
            for ids, labels, item in batch[rank::world]:
                l, mg = (dpo_terms(item) if a.dpo
                         else loss_of(model, ids, labels) if isinstance(item, str)
                         else kd_loss_of(model, ids, labels, item, a.kd_weight) if item is not None
                         else self_kd_loss_of(model, teacher, ids, labels, a.kd_weight, a.kd_all) if teacher is not None
                         else loss_of(model, ids, labels))
                if a.dpo and rank == 0:          # train margin per negative type: early swap saturation shows here
                    tm.setdefault(rows[item[5]].get("neg", "base"), []).append(mg.item())
                (l / denom).backward()
                run += l.item()
            if world > 1:
                for p in model.parameters():
                    if p.requires_grad and p.grad is None:   # a rank with no item in a short last batch still joins
                        p.grad = torch.zeros_like(p)
                    if p.grad is not None:
                        dist.all_reduce(p.grad)
                t = torch.tensor([run], device="cuda", dtype=torch.float64)
                dist.all_reduce(t)
                run = t.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if rank == 0 and step % 5 == 0:
                extra = ""
                if a.dpo and drift:
                    extra = (f" drift/tok chosen {sum(d[0] for d in drift) / len(drift):+.4f}"
                             f" rejected {sum(d[1] for d in drift) / len(drift):+.4f}")
                    drift.clear()
                if tm:
                    extra += " margin " + " ".join(f"{g} {sum(v) / len(v):.2f}" for g, v in sorted(tm.items()))
                    tm.clear()
                print(f"ep {ep} step {step}/{steps} loss {run / denom:.4f} lr {sched.get_last_lr()[0]:.2e}{extra}", flush=True)
            if 0 < a.max_steps <= step:
                break
        v = evaluate()
        if rank == 0:
            print(f"epoch {ep} val loss {v:.4f}", flush=True)
            model.save_pretrained(os.path.join(a.out, f"epoch{ep}"))
            if a.full:
                tok.save_pretrained(os.path.join(a.out, f"epoch{ep}"))
        if 0 < a.max_steps <= step:
            break
    if rank == 0:
        tok.save_pretrained(a.out)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
