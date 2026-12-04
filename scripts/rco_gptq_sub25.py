#!/usr/bin/env python3
"""Phase 1: RCO KL sensitivity sweep (ΔKL / Δbits) + Hadamard-basis GPTQ (<= 2.50 bpw, <= 1.241 GB).

Exclusively single-GPU (CUDA_VISIBLE_DEVICES=1).
"""
import argparse
import json
import os
import random
import re
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.integrations import gemma_quant as gq

def encode(tok, row):
    """input_ids and labels (-100 outside the loss turns) for one conversation segment."""
    msgs = row["messages"]
    kw = {"tokenize": True, "return_dict": False, "enable_thinking": False}
    ids = tok.apply_chat_template(msgs, **kw)
    labels = [-100] * len(ids)
    for i in row["loss_turns"]:
        start = len(tok.apply_chat_template(msgs[:i], add_generation_prompt=True, **kw))
        end = len(tok.apply_chat_template(msgs[:i + 1], **kw))
        labels[start:end] = ids[start:end]
    return torch.tensor(ids), torch.tensor(labels)


def make_hadamard(size: int, device="cuda") -> torch.Tensor:
    h2 = torch.tensor([[1.0, 1.0], [1.0, -1.0]], device=device)
    h = h2
    while h.shape[0] < size:
        h = torch.kron(h, h2)
    return (h / (size ** 0.5)).contiguous()


def octav_scale(x: torch.Tensor, bits: int, max_iter: int = 15) -> torch.Tensor:
    """Per-row OCTAV optimal clipping scale for symmetric signed `bits`-bit quantization."""
    c = (4.0 ** (-bits)) / 3.0 * x.shape[1]
    ax = x.abs()
    s = ax.amax(dim=1, keepdim=True) * 0.5
    for _ in range(max_iter):
        m = ax >= s
        s_new = (ax * m).sum(dim=1, keepdim=True) / (c + m.sum(dim=1, keepdim=True).float())
        if torch.allclose(s_new, s, rtol=1e-5, atol=1e-8):
            s = s_new
            break
        s = s_new
    denom = 1.5 if bits == 2 else float((1 << (bits - 1)) - 0.5)
    return (s / denom).clamp(min=1e-8)


def quant_hr(w: torch.Tensor, bits: int, H64: torch.Tensor):
    """Rotate W by H64, compute OCTAV scale, quantize to symmetric `bits`-bit, return (q_int8, scale_f32, w_deq_orig_basis)."""
    r, c = w.shape
    wf = w.float()
    w_rot = (wf.view(r, c // 64, 64) @ H64).view(r, c)
    sc = octav_scale(w_rot, bits)
    qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    q = torch.clamp(torch.round(w_rot / sc), qmin, qmax)
    w_rot_q = q * sc
    # Inverse Hadamard (H64^T = H64)
    w_deq = (w_rot_q.view(r, c // 64, 64) @ H64).view(r, c).to(w.dtype)
    return q.to(torch.int8), sc, w_deq


def gptq_quant(W_unit: torch.Tensor, H: torch.Tensor, qmin: int, qmax: int, block: int = 128, damp: float = 0.01) -> torch.Tensor:
    """GPTQ on unit-scale target W_unit [rows, cols] with Hessian H [cols, cols]. Returns int8 tensor."""
    W = W_unit.clone().float()
    H = H.clone().float()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    perm = torch.argsort(torch.diag(H), descending=True)
    invperm = torch.argsort(perm)
    W = W[:, perm]
    H = H[perm][:, perm]

    eye = torch.eye(H.shape[0], device=H.device, dtype=H.dtype)
    hmean = torch.mean(torch.diag(H)).clamp(min=1e-8)
    Hinv = None
    for d in (damp, damp * 10, damp * 100, 1.0):
        try:
            Hd = H + d * hmean * eye
            L = torch.linalg.cholesky(Hd)
            Hinv = torch.cholesky_inverse(L)
            Hinv = torch.linalg.cholesky(Hinv, upper=True)
            break
        except RuntimeError:
            continue
    if Hinv is None:
        return torch.clamp(torch.round(W_unit), qmin, qmax).to(torch.int8)

    Q = torch.zeros_like(W)
    ncols = W.shape[1]
    for i1 in range(0, ncols, block):
        i2 = min(i1 + block, ncols)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(count):
            w = W1[:, i]
            d = Hinv1[i, i]
            q = torch.clamp(torch.round(w), qmin, qmax)
            Q1[:, i] = q
            err = (w - q) / d
            W1[:, i:] -= err.unsqueeze(1) * Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err
        Q[:, i1:i2] = Q1
        if i2 < ncols:
            W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q[:, invperm].to(torch.int8)


def apply_untied_lm_head(model, w_bf16: torch.Tensor, dev: str | torch.device) -> None:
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


def load_base_model(ref_hf: str, quant_hf: str, wover_path: str, dev: str = "cuda"):
    """Load plain HF model on `dev` with D2_S12_g1f1sp dequantized weights (zero temp disk)."""
    t0 = time.time()
    m_q = AutoModelForCausalLM.from_pretrained(quant_hf, dtype=torch.float32, device_map={"": "cpu"}).eval()
    WO = load_file(wover_path)
    nwo = 0
    for n, mod in m_q.named_modules():
        if isinstance(mod, gq.QuantizedLinear) and n + ".q" in WO:
            mod._woq = WO.pop(n + ".q")
            mod._wos = WO.pop(n + ".s").float()
            nwo += 1
    print(f"Applied {nwo} wover modules (unused: {sorted({k.rsplit('.', 1)[0] for k in WO})})", flush=True)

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

    m = AutoModelForCausalLM.from_pretrained(ref_hf, dtype=torch.bfloat16, device_map={"": dev}).eval()
    lm_w = deq.pop("lm_head.weight", None)
    sd = m.state_dict()
    for k, v in deq.items():
        if k in sd:
            sd[k].copy_(v.to(dev))
    if lm_w is not None:
        apply_untied_lm_head(m, lm_w, dev)
    del deq
    print(f"Loaded base model onto {dev} in {time.time() - t0:.1f}s", flush=True)
    return m


def prepare_calib(tok, rows_path: str, n_rows: int, max_len: int, pos_n: int, seed: int, dev: str):
    rows = [json.loads(l) for l in open(rows_path, encoding="utf-8")]
    for r in rows:
        r.setdefault("loss_turns", [len(r["messages"]) - 1])
    data = []
    for r in random.Random(seed).sample(rows, n_rows):
        ids, lab = encode(tok, r)
        if len(ids) > max_len:
            head = min(1024, max_len // 4)
            ids = torch.cat([ids[:head], ids[head - max_len:]])
            lab = torch.cat([lab[:head], lab[head - max_len:]])
        tpos = (lab != -100).nonzero().flatten()[-pos_n:]
        keep = len(ids) - int(tpos[0]) + 1
        data.append((ids.unsqueeze(0).to(dev), (tpos - 1 - (len(ids) - keep)).to(dev), keep))
    print(f"Prepared {len(data)} calib rows, lens={[d[0].shape[1] for d in data]}, pos={[len(d[1]) for d in data]}", flush=True)
    return data


def mod_bytes(r: int, c: int, bits: int, gran: str = "channel") -> int:
    w = (r * c * bits) // 8
    sc = r * 4 if gran == "channel" else r * (c // 32) * 2
    return w + sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sweep", "gptq", "both"], default="both")
    ap.add_argument("--ref-hf", default=os.path.expanduser("~/models/v5g0m/hf"))
    ap.add_argument("--quant-hf", default="/dev/shm/g0m_rcoe4")
    ap.add_argument("--wover", default="/media/big-disk-2/bolt/tmp/s12_qdef_eval/D2_S12_g1f1sp.wover.safetensors")
    ap.add_argument("--rows", default="/home/luigi/.claude/jobs/c489e4e2/tmp/d4cC1/calib_C1.jsonl")
    ap.add_argument("--out-dir", default="/media/big-disk-2/bolt/tmp/v6_goal2_sub25")
    ap.add_argument("--spec", default="")
    ap.add_argument("--out-wover", default="")
    ap.add_argument("--budget-bytes", type=int, default=1240500000)
    ap.add_argument("--sweep-rows", type=int, default=4)
    ap.add_argument("--sweep-len", type=int, default=4096)
    ap.add_argument("--gptq-rows", type=int, default=16)
    ap.add_argument("--gptq-len", type=int, default=8192)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    dev = "cuda"
    H64 = make_hadamard(64, dev)
    tok = AutoTokenizer.from_pretrained(args.ref_hf)
    m = load_base_model(args.ref_hf, args.quant_hf, args.wover, dev)

    wov_f = safe_open(args.wover, "np")
    all_wov_names = sorted({k[:-2] for k in wov_f.keys() if k.endswith(".q")})
    non_embed_names = [n for n in all_wov_names if n != "lm_head"]
    assert len(non_embed_names) == 343, len(non_embed_names)

    lin_mods = {n: mod for n, mod in m.named_modules() if isinstance(mod, torch.nn.Linear) and n in set(all_wov_names)}

    if args.mode in ("sweep", "both"):
        t0 = time.time()
        data = prepare_calib(tok, args.rows, args.sweep_rows, args.sweep_len, 512, 11, dev)

        with torch.no_grad():
            ref_lp = []
            for ids, p, keep in data:
                lg = m(input_ids=ids, use_cache=False, logits_to_keep=keep).logits[0, p].float()
                ref_lp.append(torch.log_softmax(lg, -1).to(torch.bfloat16))

            def eval_kl():
                tot, n = 0.0, 0
                for (ids, p, keep), lr in zip(data, ref_lp):
                    lg = m(input_ids=ids, use_cache=False, logits_to_keep=keep).logits[0, p].float()
                    ln = torch.log_softmax(lg, -1)
                    lrf = lr.float()
                    tot += float((lrf.exp() * (lrf - ln)).sum())
                    n += len(p)
                return tot / n

            # Sweep all 258 non-PLE, non-embed modules (42*q,o,gate,up,down + 24*k,v)
            sweep_names = [n for n in non_embed_names if "per_layer" not in n]
            sens = {}
            for idx, n in enumerate(sweep_names):
                mod = lin_mods[n]
                w_orig = mod.weight.data.clone()
                _, _, w2 = quant_hr(w_orig, 2, H64)
                mod.weight.data.copy_(w2)
                kl2 = eval_kl()
                _, _, w4 = quant_hr(w_orig, 4, H64)
                mod.weight.data.copy_(w4)
                kl4 = eval_kl()
                mod.weight.data.copy_(w_orig)

                r, c = w_orig.shape
                dbits = r * c * 2
                dbytes = mod_bytes(r, c, 4) - mod_bytes(r, c, 2)
                dkl = max(0.0, kl2 - kl4)
                sens[n] = {
                    "kl2": kl2,
                    "kl4": kl4,
                    "dkl": dkl,
                    "dkl_per_mbit": dkl / (dbits / 1e6),
                    "dbytes": dbytes,
                    "shape": [int(r), int(c)],
                }
                if (idx + 1) % 20 == 0 or idx == len(sweep_names) - 1:
                    print(f"[{idx+1:3d}/{len(sweep_names)}] {n}: kl2={kl2:.5f} kl4={kl4:.5f} dkl/Mbit={sens[n]['dkl_per_mbit']:.6f} ({time.time()-t0:.0f}s)", flush=True)

        json.dump(sens, open(os.path.join(args.out_dir, "rco_sensitivity.json"), "w"), indent=2)

        # Build greedy <= 2.50 bpw & <= 1.241 GB spec:
        # Fixed: PLE -> QC8W, k/v -> QC4W+HR, lm_head -> INT4 block32
        spec = {}
        tot_bytes = 0
        tot_params = 0
        for n in all_wov_names:
            r, c = wov_f.get_tensor(n + ".q").shape
            if n == "lm_head":
                spec[n] = {"bits": 4, "granularity": "block32", "hr_size": 0}
                continue
            tot_params += r * c
            if "per_layer" in n:
                spec[n] = {"bits": 8, "granularity": "channel", "hr_size": 0}
                tot_bytes += mod_bytes(r, c, 8, "channel")
            elif n.endswith(".k_proj") or n.endswith(".v_proj"):
                spec[n] = {"bits": 4, "granularity": "channel", "hr_size": 64}
                tot_bytes += mod_bytes(r, c, 4, "channel")
            else:
                spec[n] = {"bits": 2, "granularity": "channel", "hr_size": 64}
                tot_bytes += mod_bytes(r, c, 2, "channel")

        # Upgrade remaining modules (q, o, gate, up, down) from QC2W+HR to QC4W+HR by dkl / dbytes
        candidates = [n for n in non_embed_names if spec[n]["bits"] == 2]
        candidates.sort(key=lambda n: -sens[n]["dkl"] / sens[n]["dbytes"])
        upgraded = []
        for n in candidates:
            db = sens[n]["dbytes"]
            if tot_bytes + db <= args.budget_bytes:
                spec[n]["bits"] = 4
                tot_bytes += db
                upgraded.append(n)

        bpw = (tot_bytes * 8) / tot_params
        print(f"RCO Allocation: {len(upgraded)} modules upgraded to QC4W+HR; total_non_embed_bytes={tot_bytes:,} ({tot_bytes/1e9:.4f} GB), bpw={bpw:.4f}", flush=True)
        json.dump(spec, open(os.path.join(args.out_dir, "rco_spec.json"), "w"), indent=2)

    if args.mode in ("gptq", "both"):
        t0 = time.time()
        spec_path = args.spec or os.path.join(args.out_dir, "rco_spec.json")
        spec = json.load(open(spec_path))
        gptq_data = prepare_calib(tok, args.rows, args.gptq_rows, args.gptq_len, 512, 17, dev)

        out_wov = {}
        # Keep lm_head and per_layer_model_projection (unused in LM graph) from base wover / QC8W
        for n in all_wov_names:
            if n == "lm_head":
                out_wov[n + ".q"] = torch.from_numpy(wov_f.get_tensor(n + ".q"))
                out_wov[n + ".s"] = torch.from_numpy(wov_f.get_tensor(n + ".s"))
            elif n not in lin_mods:
                # e.g. per_layer_model_projection
                q = torch.from_numpy(wov_f.get_tensor(n + ".q"))
                s = torch.from_numpy(wov_f.get_tensor(n + ".s")).float()
                r, c = q.shape
                if s.shape[1] == 1:
                    out_wov[n + ".q"] = q
                    out_wov[n + ".s"] = s
                else:
                    w = (q.float().view(r, s.shape[1], -1) * s[:, :, None]).view(r, c)
                    sc = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
                    out_wov[n + ".q"] = torch.clamp(torch.round(w / sc), -127, 127).to(torch.int8)
                    out_wov[n + ".s"] = sc

        # Sequential layer-by-layer Hessian collection & rotated-basis GPTQ
        layers = m.model.language_model.layers
        # Pre-allocate layer-0 inputs? Even simpler: hook layers 0..41 sequentially or run full forward per layer-group
        # Running 16 forward passes per 6 layers (7 groups) takes ~7 * 16 * 0.5s = ~56s!
        layer_groups = [list(range(i, min(i + 6, len(layers)))) for i in range(0, len(layers), 6)]
        for g_idx, g_layers in enumerate(layer_groups):
            hessians = {}
            hooks = []
            group_names = []
            for L in g_layers:
                prefix = f"model.language_model.layers.{L}."
                for n in non_embed_names:
                    if n.startswith(prefix) and n in lin_mods:
                        group_names.append(n)

            # Deduplicate Hessian collection by module input (or per module)
            for n in group_names:
                mod = lin_mods[n]
                in_dim = mod.in_features
                hessians[n] = torch.zeros(in_dim, in_dim, device=dev, dtype=torch.float32)

                def make_hook(name):
                    def hk(module, inp, out):
                        x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                        hessians[name].addmm_(x.T, x)
                    return hk

                hooks.append(mod.register_forward_hook(make_hook(n)))

            with torch.no_grad():
                for ids, _, _ in gptq_data:
                    m(input_ids=ids, use_cache=False, logits_to_keep=1)
            for hk in hooks:
                hk.remove()

            # Quantize each module in this group in its target basis
            for n in group_names:
                mod = lin_mods[n]
                cfg = spec[n]
                bits = cfg["bits"]
                hr = cfg["hr_size"]
                wf = mod.weight.data.float()
                r, c = wf.shape
                H = hessians.pop(n)

                if bits == 8 and hr == 0:
                    sc = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
                    qn = torch.clamp(torch.round(wf / sc), -127, 127).to(torch.int8)
                    mod.weight.data.copy_((qn.float() * sc).to(mod.weight.dtype))
                    out_wov[n + ".q"] = qn.cpu()
                    out_wov[n + ".s"] = sc.cpu()
                else:
                    assert hr == 64, (n, hr)
                    w_rot = (wf.view(r, c // 64, 64) @ H64).view(r, c)
                    # Rotate Hessian blockwise: H_rot = (I x H64)^T H (I x H64)
                    nb = c // 64
                    H_rot = torch.einsum("iajb,ac,bd->icjd", H.view(nb, 64, nb, 64), H64, H64).reshape(c, c)
                    sc = octav_scale(w_rot, bits)
                    qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
                    qn = gptq_quant(w_rot / sc, H_rot, qmin, qmax)
                    w_rot_q = qn.float() * sc
                    w_deq = (w_rot_q.view(r, nb, 64) @ H64).view(r, c).to(mod.weight.dtype)
                    mod.weight.data.copy_(w_deq)
                    out_wov[n + ".q"] = qn.cpu()
                    out_wov[n + ".s"] = sc.cpu()

            print(f"GPTQ group {g_idx+1}/{len(layer_groups)} (layers {g_layers[0]}..{g_layers[-1]}) done ({time.time()-t0:.0f}s)", flush=True)

        out_path = args.out_wover or os.path.join(args.out_dir, "D2_sub25_gptq.wover.safetensors")
        save_file(out_wov, out_path)
        print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
