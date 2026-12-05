#!/usr/bin/env python3
"""Phase 2: Rotated QAT-KD (<= 2.50 bpw, H25-RCO / QC2W+DHR) on GPU 0.

Distills from RAG-compliant Goal 1 finalist teacher (D2_S12_g1f1sp_ragrl_ws.wover.safetensors)
into rotated-basis student initialized from D2_sub25_ragrl_gptq.wover.safetensors.
Mix: ~70% Meeting Summary + ~15% Multi-Window Title + ~15% Prime Minutes AskEngine RAG.
Loss: Skew-KL(alpha=0.25) + 0.02 * NLL, followed by E2E-QP scale polish.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import bitsandbytes as bnb
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.integrations import gemma_quant as gq


def make_hadamard(size: int, device="cuda") -> torch.Tensor:
    h2 = torch.tensor([[1.0, 1.0], [1.0, -1.0]], device=device, dtype=torch.float32)
    h = h2
    while h.shape[0] < size:
        h = torch.kron(h, h2)
    return (h / (size ** 0.5)).contiguous()


class CpuEmb(torch.nn.Module):
    def __init__(self, e: torch.nn.Module, dev: torch.device):
        super().__init__()
        object.__setattr__(self, "_e", e.to("cpu"))
        self.dev = dev

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return object.__getattribute__(self, "_e")(ids.cpu()).to(self.dev)

    def __getattr__(self, k: str):
        try:
            return super().__getattr__(k)
        except AttributeError:
            return getattr(object.__getattribute__(self, "_e"), k)


class RotatedQATLinear(torch.nn.Module):
    """STE + LSQ QAT in frozen Hadamard-64 rotated basis."""

    def __init__(
        self,
        q_init: torch.Tensor,
        s_init: torch.Tensor,
        bits: int,
        hr_size: int,
        H64: torch.Tensor,
        bias: torch.Tensor | None,
        w_dtype: torch.dtype = torch.float32,
        use_log_scale: bool = False,
    ):
        super().__init__()
        assert bits in (2, 4, 8)
        assert hr_size in (0, 64)
        self.bits = bits
        self.hr_size = hr_size
        self.qmin = -(1 << (bits - 1))
        self.qmax = (1 << (bits - 1)) - 1
        self.H64 = H64
        self.use_log_scale = use_log_scale
        self.register_buffer("H64_bf16", H64.to(torch.bfloat16), persistent=False)
        w_init = (q_init.float() * s_init.float()).to(w_dtype)
        self.w_rot = torch.nn.Parameter(w_init)
        if use_log_scale:
            self.log_scale = torch.nn.Parameter(s_init.float().abs().clamp(min=1e-8).log().clone())
        else:
            self.s = torch.nn.Parameter(s_init.float().clone())
        self.bias = bias
        self.qp_mode = False
        self.register_buffer("q_frozen", None)

    def get_scale(self) -> torch.Tensor:
        if self.use_log_scale:
            return self.log_scale.exp().clamp(min=1e-5)
        return self.s.abs().clamp(min=1e-5)

    def freeze_q_for_qp(self, master_cpu: torch.Tensor | None = None) -> None:
        with torch.no_grad():
            sc = self.get_scale()
            if master_cpu is not None:
                sc_cpu = sc.detach().cpu().float()
                q = torch.clamp(torch.round(master_cpu / sc_cpu), self.qmin, self.qmax).to(torch.int8).to(sc.device)
            else:
                q = torch.clamp(torch.round(self.w_rot.float() / sc), self.qmin, self.qmax).to(torch.int8)
            self.q_frozen = q
            self.w_rot.requires_grad_(False)
            self.w_rot.data = torch.empty(0, device=self.w_rot.device, dtype=self.w_rot.dtype)
            self.qp_mode = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sc = self.get_scale()
        if self.qp_mode and self.q_frozen is not None:
            q = self.q_frozen.float()
        else:
            ws = self.w_rot.float() / sc
            q = torch.clamp(ws + (torch.round(ws) - ws).detach(), self.qmin, self.qmax)
        w_q = (q * sc).to(x.dtype)
        if self.hr_size == 64:
            c = x.shape[-1]
            x_in = (x.reshape(-1, c // 64, 64) @ self.H64_bf16).reshape_as(x)
        else:
            x_in = x
        return F.linear(x_in, w_q, self.bias)

    @torch.no_grad()
    def export_qs(self, master_cpu: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        sc_cpu = self.get_scale().detach().cpu().float()
        if self.qp_mode and self.q_frozen is not None:
            q = self.q_frozen.cpu()
        elif master_cpu is not None:
            q = torch.clamp(torch.round(master_cpu / sc_cpu), self.qmin, self.qmax).to(torch.int8)
        else:
            sc = self.get_scale()
            q = torch.clamp(torch.round(self.w_rot.float() / sc), self.qmin, self.qmax).to(torch.int8).cpu()
        return q, sc_cpu


def build_chat_ids(tok, system: str, user: str, completion: str) -> tuple[list[int], list[int]]:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})
    p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    p_ids = tok(p_txt, add_special_tokens=False)["input_ids"]
    c_ids = tok(completion + "<turn|>", add_special_tokens=False)["input_ids"]
    return p_ids, c_ids


def apply_untied_lm_head(model, w_bf16: torch.Tensor, dev: torch.device) -> None:
    """Replace model.lm_head with a fresh untied Linear so embed_tokens is never overwritten."""
    out_f, in_f = w_bf16.shape
    new_head = torch.nn.Linear(in_f, out_f, bias=False, device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        new_head.weight.copy_(w_bf16.to(dev, dtype=torch.bfloat16))
    new_head.weight.requires_grad_(False)
    model.lm_head = new_head
    model.config.tie_word_embeddings = False
    tc = getattr(model.config, "text_config", None)
    if tc is not None and hasattr(tc, "tie_word_embeddings"):
        tc.tie_word_embeddings = False
    assert (
        model.lm_head.weight.data_ptr()
        != model.model.language_model.embed_tokens.weight.data_ptr()
    ), "lm_head is still tied to embed_tokens!"


def load_teacher_model(ref_hf: str, quant_hf: str, wover_path: str, dev: torch.device):
    t0 = time.time()
    m_q = AutoModelForCausalLM.from_pretrained(quant_hf, dtype=torch.float32, device_map={"": "cpu"}).eval()
    WO = load_file(wover_path)
    for n, mod in m_q.named_modules():
        if isinstance(mod, gq.QuantizedLinear) and n + ".q" in WO:
            mod._woq = WO.pop(n + ".q")
            mod._wos = WO.pop(n + ".s").float()
    deq = {}
    for n, mod in m_q.named_modules():
        if isinstance(mod, gq.QuantizedLinear):
            if getattr(mod, "_woq", None) is not None:
                r, c = mod._woq.shape
                w = (mod._woq.float().view(r, mod._wos.shape[1], -1) * mod._wos[:, :, None]).view(r, c)
            else:
                w = gq.QuantizedLinear._dequantize_weights(mod, torch.float32)
            deq[n + ".weight"] = w.to(torch.bfloat16)
        elif isinstance(mod, gq.QuantizedEmbedding):
            deq[n + ".weight"] = mod.weight.detach().to(torch.bfloat16)
    del m_q, WO

    m = AutoModelForCausalLM.from_pretrained(ref_hf, dtype=torch.bfloat16, device_map={"": dev}, attn_implementation="sdpa").eval()
    lm_w = deq.pop("lm_head.weight", None)
    sd = m.state_dict()
    for k, v in deq.items():
        if k in sd:
            sd[k].copy_(v.to(dev))
    if lm_w is not None:
        apply_untied_lm_head(m, lm_w, dev)
    del deq
    m.model.language_model.embed_tokens_per_layer = CpuEmb(m.model.language_model.embed_tokens_per_layer, dev)
    print(f"Loaded teacher onto {dev} in {time.time() - t0:.1f}s", flush=True)
    return m


def truncate_prompt(p_ids: list[int], c_len: int, max_len: int) -> list[int]:
    max_p = max(256, max_len - c_len)
    if len(p_ids) <= max_p:
        return p_ids
    head = min(1024, max_p // 4)
    tail = max_p - head
    return p_ids[:head] + p_ids[-tail:]


def get_logits(model, hidden: torch.Tensor, softcap) -> torch.Tensor:
    lgt = model.lm_head(hidden).float()
    if softcap:
        lgt = torch.tanh(lgt / softcap) * softcap
    return lgt


def build_dataset(
    tok,
    sum_path: str,
    title_path: str,
    ws_path: str,
    rl_path: str,
    seed: int,
    nll_wt: float = 0.03,
    opd_path: str = "",
    opd_nll_wt: float = 0.0,
    rag_abstain_upweight: int = 1,
):
    rng = random.Random(seed)
    sum_rows = []
    for sp in [s.strip() for s in sum_path.split(",") if s.strip()]:
        for l in open(sp, encoding="utf-8"):
            r = json.loads(l)
            p, c = build_chat_ids(tok, "", r["prompt"], r["completion"])
            sum_rows.append({"kind": "sum", "id": r["id"], "p": p, "c": c, "nll_wt": nll_wt})

    opd_rows = []
    if opd_path:
        for op_p in [s.strip() for s in opd_path.split(",") if s.strip()]:
            for l in open(op_p, encoding="utf-8"):
                r = json.loads(l)
                p, c = build_chat_ids(tok, "", r["prompt"], r["completion"])
                opd_rows.append({"kind": "opd", "id": r["id"], "p": p, "c": c, "nll_wt": opd_nll_wt})

    title_rows = []
    for l in open(title_path, encoding="utf-8"):
        r = json.loads(l)
        p, c = build_chat_ids(tok, "", r["prompt"], r["completion"])
        title_rows.append({"kind": "title", "id": r["id"], "p": p, "c": c, "nll_wt": nll_wt})

    rag_rows = []
    for path in (ws_path, rl_path):
        for l in open(path, encoding="utf-8"):
            r = json.loads(l)
            ans = r.get("demo_answer", "")
            if not ans:
                continue
            p, c = build_chat_ids(tok, r["system"], r["user"], ans)
            row = {"kind": "rag", "id": r["id"], "p": p, "c": c, "nll_wt": nll_wt}
            reps = rag_abstain_upweight if "abstention" in str(r.get("type", "")) else 1
            for _ in range(reps):
                rag_rows.append(row)

    rng.shuffle(sum_rows)
    rng.shuffle(opd_rows)
    rng.shuffle(title_rows)
    rng.shuffle(rag_rows)
    print(f"Loaded datasets: sum={len(sum_rows)} opd={len(opd_rows)} title={len(title_rows)} rag={len(rag_rows)}", flush=True)
    return sum_rows, opd_rows, title_rows, rag_rows


def precompute_teacher_topk(
    teacher,
    rows: list[dict],
    max_len_fn,
    softcap,
    dev: torch.device,
    topk: int = 64,
    lm_chunk: int = 512,
):
    t0 = time.time()
    cached = []
    with torch.no_grad():
        for idx, r in enumerate(rows):
            ml = max_len_fn(idx)
            p = truncate_prompt(r["p"], len(r["c"]), ml)
            c = r["c"]
            ids = torch.tensor([p + c], device=dev, dtype=torch.long)
            # Logits predicting c[0..T-1] are at positions len(p)-1 .. len(p)+len(c)-2
            keep = len(c) + 1
            hs = teacher.model(input_ids=ids, use_cache=False).last_hidden_state[:, -keep:-1, :]
            T = hs.shape[1]
            tids, tlps, ptails = [], [], []
            for k in range(0, T, lm_chunk):
                k2 = min(T, k + lm_chunk)
                lg = get_logits(teacher, hs[:, k:k2, :], softcap)[0]
                lp = F.log_softmax(lg, dim=-1)
                tlp, tid = lp.topk(topk, dim=-1)
                ptail = (1.0 - tlp.exp().sum(-1).clamp(max=1.0 - 1e-7)).clamp(1e-7, 1.0)
                tids.append(tid.to(torch.int32).cpu())
                tlps.append(tlp.to(torch.float16).cpu())
                ptails.append(ptail.to(torch.float32).cpu())
            cached.append({
                "kind": r["kind"],
                "nll_wt": float(r.get("nll_wt", 0.02)),
                "p": p,
                "c": c,
                "tid": torch.cat(tids, dim=0),
                "tlp": torch.cat(tlps, dim=0),
                "ptail": torch.cat(ptails, dim=0),
            })
            if (idx + 1) % 50 == 0 or idx == len(rows) - 1:
                print(f"  Teacher cache [{idx+1}/{len(rows)}] ({time.time()-t0:.1f}s)", flush=True)
    return cached


def skew_kl_nll_step(
    model,
    item: dict,
    dev: torch.device,
    alpha: float = 0.25,
    nll_wt: float = 0.02,
    loss_scale: float = 1.0,
    ans_chunk: int = 64,
):
    p, c = item["p"], item["c"]
    ids = torch.tensor([p + c], device=dev, dtype=torch.long)
    keep = len(c) + 1
    out = model.model.language_model(input_ids=ids, use_cache=False)
    hs_all = out.last_hidden_state[:, -keep:-1, :]  # [1, T, D]
    T = len(c)
    y_all = torch.tensor(c, device=dev, dtype=torch.long)
    tid_all = item["tid"].to(dev, dtype=torch.long)
    tlp_all = item["tlp"].to(dev, dtype=torch.float32)
    pt_all = item["ptail"].to(dev, dtype=torch.float32)
    softcap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)

    def chunk_loss(hh, yy, ti, tl, pt):
        lgs = get_logits(model, hh, softcap)[0]
        lps = F.log_softmax(lgs, dim=-1)
        s_top = lps.gather(-1, ti).exp()
        t_top = tl.exp()
        m_top = ((1.0 - alpha) * s_top + alpha * t_top).clamp(min=1e-9)
        kl_top = (t_top * (tl - m_top.log())).sum(-1)
        s_tail = (1.0 - s_top.sum(-1)).clamp(1e-7, 1.0)
        m_tail = ((1.0 - alpha) * s_tail + alpha * pt).clamp(min=1e-9)
        kl_tail = pt * (pt.log() - m_tail.log())
        kl_v = (kl_top + kl_tail).clamp_min(0.0)
        nll_v = F.nll_loss(lps, yy, reduction="none")
        return kl_v.sum(), nll_v.sum()

    tot_loss = torch.zeros((), device=dev, dtype=torch.float32)
    kl_sum = 0.0
    nll_sum = 0.0
    for k in range(0, T, ans_chunk):
        k2 = min(T, k + ans_chunk)
        kl_c, nll_c = checkpoint(
            chunk_loss,
            hs_all[:, k:k2, :],
            y_all[k:k2],
            tid_all[k:k2],
            tlp_all[k:k2],
            pt_all[k:k2],
            use_reentrant=False,
        )
        tot_loss = tot_loss + loss_scale * (kl_c + nll_wt * nll_c) / max(1, T)
        kl_sum += float(kl_c.detach())
        nll_sum += float(nll_c.detach())

    tot_loss.backward()
    return kl_sum / max(1, T), nll_sum / max(1, T)


def save_student_wover(qat_mods: dict, base_wover: str, out_path: str, cpu_masters: dict | None = None):
    base = load_file(base_wover)
    out = {}
    for k, v in base.items():
        out[k] = v
    for n, mod in qat_mods.items():
        mc = cpu_masters[n] if cpu_masters is not None else None
        q, s = mod.export_qs(master_cpu=mc)
        out[n + ".q"] = q
        out[n + ".s"] = s
    for k, v in out.items():
        if not torch.isfinite(v.float()).all():
            raise ValueError(f"Refusing to save non-finite tensor {k} to {out_path}")
    bak = out_path + ".bak"
    if os.path.exists(out_path):
        os.replace(out_path, bak)
    tmp = out_path + ".part"
    save_file(out, tmp)
    os.replace(tmp, out_path)
    if os.path.exists(bak):
        os.remove(bak)
    print(f"Saved {out_path} (verified 0 non-finite tensors)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-hf", default=os.path.expanduser("~/models/v5g0m/hf"))
    ap.add_argument("--quant-hf", default="/dev/shm/g0m_rcoe4")
    ap.add_argument("--teacher-wover", default="/media/big-disk-2/bolt/tmp/s12_rag_rl/D2_S12_g1f1sp_ragrl_ws.wover.safetensors")
    ap.add_argument("--student-init-wover", default="/media/big-disk-2/bolt/tmp/v6_goal2_sub25/D2_sub25_ragrl_gptq.wover.safetensors")
    ap.add_argument("--spec", default="/media/big-disk-2/bolt/tmp/v6_goal2_sub25/rco_spec.json")
    ap.add_argument("--sum-data", default="/media/big-disk-2/bolt/tmp/s12_rag_rl/data/summary_kl_anchor.jsonl")
    ap.add_argument("--title-data", default="/media/big-disk-2/bolt/tmp/v8_day2/title_rows.jsonl")
    ap.add_argument("--ws-data", default="/media/big-disk-2/bolt/tmp/s12_rag_rl/data/warmstart_sft.jsonl")
    ap.add_argument("--rl-data", default="/media/big-disk-2/bolt/tmp/s12_rag_rl/data/rl_train.jsonl")
    ap.add_argument("--out-dir", default="/media/big-disk-2/bolt/tmp/v6_goal2_sub25")
    ap.add_argument("--out-wover", default="/media/big-disk-2/bolt/tmp/v6_goal2_sub25/D2_sub25_qat.wover.safetensors")
    ap.add_argument("--total-rows", type=int, default=320)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--qp-rows", type=int, default=40)
    ap.add_argument("--w-lr", type=float, default=2e-5)
    ap.add_argument("--s-lr", type=float, default=1e-4)
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--nll-wt", type=float, default=0.02)
    ap.add_argument("--w-dtype", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--cpu-fp32-master", action="store_true")
    ap.add_argument("--max-seq-len", type=int, default=16384)
    ap.add_argument("--warmup-steps", type=int, default=15)
    ap.add_argument("--sum-frac", type=float, default=0.70)
    ap.add_argument("--opd-data", default="")
    ap.add_argument("--opd-frac", type=float, default=0.0)
    ap.add_argument("--opd-nll-wt", type=float, default=0.0)
    ap.add_argument("--title-frac", type=float, default=0.15)
    ap.add_argument("--rag-abstain-upweight", type=int, default=1)
    ap.add_argument("--curric-low", type=int, default=4096)
    ap.add_argument("--curric-mid", type=int, default=8192)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--ckpt-name", default="D2_sub25_p3_qat_latest.wover.safetensors")
    ap.add_argument("--test-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--vram-check-only", action="store_true")
    args = ap.parse_args()

    assert torch.cuda.device_count() == 1, f"Expected 1 GPU, got {torch.cuda.device_count()}"
    if args.cpu_fp32_master:
        args.w_dtype = "bf16"
        torch.set_num_threads(12)

    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(args.ref_hf)
    sum_rows, opd_rows, title_rows, rag_rows = build_dataset(
        tok,
        args.sum_data,
        args.title_data,
        args.ws_data,
        args.rl_data,
        args.seed,
        nll_wt=args.nll_wt,
        opd_path=args.opd_data,
        opd_nll_wt=args.opd_nll_wt,
        rag_abstain_upweight=args.rag_abstain_upweight,
    )

    def sample_epoch_rows(rows: list[dict], n_target: int, rng_seed: int) -> list[dict]:
        if n_target <= 0:
            return []
        erng = random.Random(rng_seed)
        out = []
        while len(out) < n_target:
            ep = list(rows)
            erng.shuffle(ep)
            out.extend(ep)
        return out[:n_target]

    # Mix: opd_frac / sum_frac / title_frac / remainder rag
    n_opd = int(round(args.total_rows * args.opd_frac)) if opd_rows else 0
    n_sum = int(round(args.total_rows * args.sum_frac))
    n_title = int(round(args.total_rows * args.title_frac))
    n_rag = args.total_rows - n_opd - n_sum - n_title
    pool = (
        sample_epoch_rows(opd_rows, n_opd, args.seed + 5)
        + sample_epoch_rows(sum_rows, n_sum, args.seed + 10)
        + sample_epoch_rows(title_rows, n_title, args.seed + 20)
        + sample_epoch_rows(rag_rows, n_rag, args.seed + 30)
    )
    random.Random(args.seed + 1).shuffle(pool)

    def max_len_fn(idx: int) -> int:
        frac = idx / max(1, len(pool))
        if frac < 0.35:
            return args.curric_low
        elif frac < 0.70:
            return args.curric_mid
        else:
            return args.max_seq_len

    if args.vram_check_only:
        pool = [max(sum_rows, key=lambda r: len(r["p"]) + len(r["c"]))] * 2
        max_len_fn = lambda idx: args.max_seq_len
    elif args.test_steps > 0:
        n_test_rows = args.test_steps * args.grad_accum
        # Include longest rows to stress-test peak VRAM at max_seq_len
        sorted_sum = sorted(sum_rows, key=lambda r: len(r["p"]) + len(r["c"]), reverse=True)
        pool = sorted_sum[:n_test_rows]
        max_len_fn = lambda idx: args.max_seq_len

    # Stage 1: Load teacher, precompute top-64 logprobs, then free teacher VRAM
    teacher = load_teacher_model(args.ref_hf, args.quant_hf, args.teacher_wover, dev)
    softcap = getattr(teacher.config.get_text_config(), "final_logit_softcapping", None)
    print(f"Precomputing teacher top-64 logprobs for {len(pool)} rows...", flush=True)
    cached_data = precompute_teacher_topk(teacher, pool, max_len_fn, softcap, dev, topk=64)
    del teacher
    torch.cuda.empty_cache()

    # Stage 2: Load student base model & replace rotated QAT layers
    t0 = time.time()
    H64 = make_hadamard(64, dev)
    spec = json.load(open(args.spec))
    WO_init = load_file(args.student_init_wover)
    model = AutoModelForCausalLM.from_pretrained(
        args.ref_hf, dtype=torch.bfloat16, device_map={"": dev}, attn_implementation="sdpa"
    )
    for p in model.parameters():
        p.requires_grad_(False)
    model.model.language_model.embed_tokens = CpuEmb(
        model.model.language_model.embed_tokens, dev
    )
    model.model.language_model.embed_tokens_per_layer = CpuEmb(
        model.model.language_model.embed_tokens_per_layer, dev
    )
    model.gradient_checkpointing_enable()
    model.train()

    # Load lm_head + non-QAT weights from student_init_wover
    if "lm_head.q" in WO_init:
        q, sc = WO_init["lm_head.q"], WO_init["lm_head.s"].float()
        r, c = q.shape
        w = (q.float().view(r, sc.shape[1], -1) * sc[:, :, None]).view(r, c).to(torch.bfloat16)
        apply_untied_lm_head(model, w, dev)

    qat_mods = {}
    cpu_masters = {} if args.cpu_fp32_master else None
    cpu_init = {} if args.cpu_fp32_master else None
    cpu_prev10 = {} if args.cpu_fp32_master else None
    cpu_m = {} if args.cpu_fp32_master else None
    cpu_v = {} if args.cpu_fp32_master else None
    cpu_g = {} if args.cpu_fp32_master else None

    for name, mod in list(model.named_modules()):
        if not isinstance(mod, torch.nn.Linear) or name == "lm_head" or name not in spec:
            continue
        if name + ".q" not in WO_init:
            continue
        cfg = spec[name]
        q = WO_init[name + ".q"]
        sc = WO_init[name + ".s"]
        if cfg["hr_size"] == 0:
            # Keep 8-bit PLE modules quantized & frozen (near-lossless)
            w = (q.float() * sc.float()).to(torch.bfloat16)
            mod.weight.data.copy_(w.to(dev))
            continue
        par, attr = model.get_submodule(name.rsplit(".", 1)[0]), name.rsplit(".", 1)[1]
        bias = None if mod.bias is None else mod.bias.detach().to(dev)
        w_dt = torch.float32 if args.w_dtype == "fp32" else torch.bfloat16
        qm = RotatedQATLinear(
            q.to(dev),
            sc.to(dev),
            cfg["bits"],
            cfg["hr_size"],
            H64,
            bias,
            w_dtype=w_dt,
            use_log_scale=args.cpu_fp32_master,
        ).to(dev)
        setattr(par, attr, qm)
        qat_mods[name] = qm
        if args.cpu_fp32_master:
            mc = (q.float() * sc.float()).cpu().contiguous()
            cpu_masters[name] = mc
            cpu_init[name] = mc.clone()
            cpu_prev10[name] = mc.clone()
            cpu_m[name] = torch.zeros_like(mc)
            cpu_v[name] = torch.zeros_like(mc)
            cpu_g[name] = torch.zeros_like(mc)
    del WO_init
    torch.cuda.empty_cache()

    w_params = [m.w_rot for m in qat_mods.values()]
    s_params = [m.log_scale if args.cpu_fp32_master else m.s for m in qat_mods.values()]
    print(
        f"Student QAT ready: {len(qat_mods)} rotated modules, "
        f"cpu_fp32_master={args.cpu_fp32_master}, "
        f"VRAM_alloc={torch.cuda.memory_allocated(0)/2**30:.2f}GiB ({time.time()-t0:.1f}s)",
        flush=True,
    )

    if args.cpu_fp32_master:
        opt = torch.optim.AdamW(s_params, lr=args.s_lr, weight_decay=0.0, foreach=False)
    else:
        opt = bnb.optim.PagedAdamW8bit(
            [
                {"params": w_params, "lr": args.w_lr, "weight_decay": 0.0},
                {"params": s_params, "lr": args.s_lr, "weight_decay": 0.0},
            ]
        )

    if args.vram_check_only:
        torch.cuda.reset_peak_memory_stats(0)
        for st_chk in range(2):
            opt.zero_grad(set_to_none=True)
            kl, nll = skew_kl_nll_step(model, cached_data[st_chk], dev, args.alpha, args.nll_wt, 1.0)
            opt.step()
        peak = torch.cuda.max_memory_allocated(0) / 2**30
        print(f"[VRAM CHECK 2-step] seq_len={len(cached_data[0]['p'])+len(cached_data[0]['c'])} kl={kl:.4f} nll={nll:.4f} peak_VRAM={peak:.2f}GiB", flush=True)
        return

    # Stage 3: QAT-KD Training
    total_steps = math.ceil(len(cached_data) / args.grad_accum)
    t_train = time.time()
    kl_hist, nll_hist = [], []
    non_finite_streak = 0
    cpu_step_t = 0
    for st in range(total_steps):
        batch = cached_data[st * args.grad_accum : (st + 1) * args.grad_accum]
        if args.warmup_steps > 0 and st < args.warmup_steps:
            lr_mult = (st + 1) / args.warmup_steps
        else:
            denom = max(1, total_steps - 1 - args.warmup_steps)
            frac = (st - args.warmup_steps) / denom
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac))
        w_lr_curr = args.w_lr * lr_mult
        s_lr_curr = args.s_lr * lr_mult
        if args.cpu_fp32_master:
            opt.param_groups[0]["lr"] = s_lr_curr
        else:
            opt.param_groups[0]["lr"] = w_lr_curr
            opt.param_groups[1]["lr"] = s_lr_curr

        opt.zero_grad(set_to_none=True)
        for wp in w_params:
            wp.grad = None
        if args.cpu_fp32_master:
            for g_c in cpu_g.values():
                g_c.zero_()
        b_kl = b_nll = 0.0
        for item in batch:
            if len(item["p"]) + len(item["c"]) > 10000:
                torch.cuda.empty_cache()
            kl, nll = skew_kl_nll_step(
                model, item, dev, args.alpha, item.get("nll_wt", args.nll_wt), 1.0 / len(batch)
            )
            if args.cpu_fp32_master:
                for name, qm in qat_mods.items():
                    if qm.w_rot.grad is not None:
                        cpu_g[name].add_(qm.w_rot.grad.detach().cpu().float())
                        qm.w_rot.grad = None
            b_kl += kl / len(batch)
            b_nll += nll / len(batch)
        if args.cpu_fp32_master:
            sq_norm = sum(g_c.pow(2).sum().item() for g_c in cpu_g.values())
            for sp in s_params:
                if sp.grad is not None:
                    sq_norm += sp.grad.detach().float().pow(2).sum().item()
            gn = math.sqrt(sq_norm)
            if math.isfinite(gn) and gn > 1.0:
                clip_coef = 1.0 / (gn + 1e-6)
                for g_c in cpu_g.values():
                    g_c.mul_(clip_coef)
                for sp in s_params:
                    if sp.grad is not None:
                        sp.grad.mul_(clip_coef)
        else:
            gn = torch.nn.utils.clip_grad_norm_(w_params + s_params, 1.0).item()
        if not (math.isfinite(b_kl) and math.isfinite(b_nll) and math.isfinite(gn)):
            non_finite_streak += 1
            bad_p = [
                n for n, m in qat_mods.items()
                if (m.w_rot.grad is not None and not torch.isfinite(m.w_rot.grad).all())
                or (
                    (m.log_scale.grad if args.cpu_fp32_master else m.s.grad) is not None
                    and not torch.isfinite(m.log_scale.grad if args.cpu_fp32_master else m.s.grad).all()
                )
            ][:5]
            print(
                f"[WARN step {st+1}] non-finite kl={b_kl} nll={b_nll} gnorm={gn} "
                f"streak={non_finite_streak} bad_grads={bad_p}; skipping opt.step()",
                flush=True,
            )
            opt.zero_grad(set_to_none=True)
            for wp in w_params:
                wp.grad = None
            if non_finite_streak >= 3:
                raise RuntimeError("Aborting: 3 consecutive non-finite QAT steps")
            continue
        non_finite_streak = 0
        opt.step()

        cpu_step_sec = 0.0
        if args.cpu_fp32_master:
            t_cpu = time.time()
            cpu_step_t += 1
            b1, b2, eps = 0.9, 0.999, 1e-8
            bc1 = 1.0 - (b1 ** cpu_step_t)
            bc2 = 1.0 - (b2 ** cpu_step_t)
            step_size = w_lr_curr / bc1
            denom_bias = math.sqrt(bc2)
            for name, qm in qat_mods.items():
                p_gpu = qm.w_rot
                g_cpu = cpu_g[name]
                mc = cpu_masters[name]
                m_c = cpu_m[name]
                v_c = cpu_v[name]
                m_c.mul_(b1).add_(g_cpu, alpha=1.0 - b1)
                v_c.mul_(b2).addcmul_(g_cpu, g_cpu, value=1.0 - b2)
                denom = v_c.sqrt().div_(denom_bias).add_(eps)
                mc.addcdiv_(m_c, denom, value=-step_size)
                p_gpu.data.copy_(mc.to(dtype=torch.bfloat16))
            cpu_step_sec = time.time() - t_cpu

        kl_hist.append(b_kl)
        nll_hist.append(b_nll)

        if (st + 1) % 10 == 0 or st == 0 or st == total_steps - 1:
            avg_kl = sum(kl_hist[-10:]) / len(kl_hist[-10:])
            avg_nll = sum(nll_hist[-10:]) / len(nll_hist[-10:])
            peak = torch.cuda.max_memory_allocated(0) / 2**30
            delta_str = ""
            if args.cpu_fp32_master:
                tot_sq = 0.0
                p10_sq = 0.0
                for name in qat_mods:
                    mc = cpu_masters[name]
                    tot_sq += (mc - cpu_init[name]).pow(2).sum().item()
                    p10_sq += (mc - cpu_prev10[name]).pow(2).sum().item()
                    cpu_prev10[name].copy_(mc)
                delta_str = f" w_delta_l2={math.sqrt(tot_sq):.4f} step10_l2={math.sqrt(p10_sq):.4f} cpu_s={cpu_step_sec:.2f}s"
            print(
                f"[QAT step {st+1:3d}/{total_steps}] kl={b_kl:.4f} (avg10={avg_kl:.4f}) "
                f"nll={b_nll:.4f} (avg10={avg_nll:.4f}) gnorm={gn:.2f} "
                f"lr_w={w_lr_curr:.2e} peak={peak:.2f}GiB{delta_str} ({time.time()-t_train:.0f}s)",
                flush=True,
            )

        if args.test_steps == 0 and (st + 1) % args.save_every == 0 and st < total_steps - 1:
            ckpt_dir = os.path.expanduser("~/.cache/v6_goal2_sub25_ckpt")
            os.makedirs(ckpt_dir, exist_ok=True)
            ckpt = os.path.join(ckpt_dir, args.ckpt_name)
            save_student_wover(qat_mods, args.student_init_wover, ckpt, cpu_masters=cpu_masters)

    if args.test_steps > 0:
        print(f"[TEST-STEPS {args.test_steps}] complete! peak_VRAM={torch.cuda.max_memory_allocated(0)/2**30:.2f}GiB", flush=True)
        return

    # Stage 4: Short E2E-QP scale polish (W_q frozen, polish s only)
    if args.qp_rows > 0:
        print(f"Starting E2E-QP scale polish ({args.qp_rows} rows, W_q frozen)...", flush=True)
        for name, m in qat_mods.items():
            mc = cpu_masters[name] if cpu_masters is not None else None
            m.freeze_q_for_qp(master_cpu=mc)
        if args.cpu_fp32_master:
            cpu_masters.clear()
            cpu_init.clear()
            cpu_prev10.clear()
            cpu_m.clear()
            cpu_v.clear()
            cpu_g.clear()
        del opt
        torch.cuda.empty_cache()
        opt_qp = torch.optim.AdamW(s_params, lr=args.s_lr * 0.5, weight_decay=0.0, foreach=False)
        qp_pool = cached_data[-args.qp_rows:]
        qp_steps = math.ceil(len(qp_pool) / args.grad_accum)
        for st in range(qp_steps):
            batch = qp_pool[st * args.grad_accum : (st + 1) * args.grad_accum]
            opt_qp.zero_grad(set_to_none=True)
            b_kl = 0.0
            for item in batch:
                if len(item["p"]) + len(item["c"]) > 10000:
                    torch.cuda.empty_cache()
                kl, _ = skew_kl_nll_step(
                    model, item, dev, args.alpha, item.get("nll_wt", args.nll_wt), 1.0 / len(batch)
                )
                b_kl += kl / len(batch)
            opt_qp.step()
            if (st + 1) % 5 == 0 or st == qp_steps - 1:
                print(f"[E2E-QP {st+1:2d}/{qp_steps}] kl={b_kl:.4f} ({time.time()-t_train:.0f}s)", flush=True)

    save_student_wover(qat_mods, args.student_init_wover, args.out_wover, cpu_masters=cpu_masters if args.qp_rows == 0 else None)
    print(f"Phase 2 QAT-KD complete in {time.time()-t_train:.1f}s", flush=True)


if __name__ == "__main__":
    main()
