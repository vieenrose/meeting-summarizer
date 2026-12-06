"""gptq_block.py — GPTQ onto a BLOCK-wise symmetric integer grid (one scale per `--group` input columns per row).

Question it answers: how much of the LiteRT-grid loss comes from per-ROW weight scales (Google's mobile grid) versus the
per-block scales llama.cpp uses (Q4_K: blocks of 32). Bit widths come from an RCO assignment (4 or 8 per linear), so the
only change versus the RCO grid is the scale granularity (+ GPTQ everywhere, from the float model).

Hessians are collected on the float model (non-sequential GPTQ), layer chunks at a time to bound GPU memory.
Output: a safetensors with, per linear, `<name>.q` (int8 integers) and `<name>.s` (float32 scales [rows, cols/group]),
read by eval/sim_int8_server.py --wover.

usage: gptq_block.py --float ~/models/v5g0m/hf --assignment assignment.json --rows data/gptq_calib_bolt.jsonl --out FILE
                     [--group 32] [--calib 32] [--max-len 2048] [--chunk 14]
"""
import argparse, json, os, random, re, sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from distill.gptq_mobile import encode  # noqa: E402


def best_scale(W, qmax, alphas=torch.linspace(0.5, 1.0, 11)):
    """W [r, g] -> per-row scale [r] minimizing the rounding MSE (symmetric grid)."""
    amax = W.abs().amax(1).clamp_min(1e-12)
    best_s, best_e = None, None
    for a in alphas:
        s = a * amax / qmax
        e = ((torch.clamp(torch.round(W / s[:, None]), -qmax - 1, qmax) * s[:, None] - W) ** 2).sum(1)
        if best_e is None: best_s, best_e = s, e
        else:
            m = e < best_e; best_s = torch.where(m, s, best_s); best_e = torch.where(m, e, best_e)
    return best_s


def gptq_group(W, H, bits, g=32, blk=128, damp=0.01):
    W = W.clone().float(); H = H.clone()
    r, c = W.shape; qmax = 2 ** (bits - 1) - 1
    dead = torch.diag(H) == 0
    H[dead, dead] = 1; W[:, dead] = 0
    eye = torch.eye(c, device=H.device)
    for d in (damp, damp * 10, damp * 100, 1.0):
        try:
            Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H + d * torch.mean(torch.diag(H)) * eye)), upper=True)
            break
        except Exception:
            continue
    Q = torch.zeros(r, c, dtype=torch.int8, device=W.device); S = torch.zeros(r, c // g, device=W.device)
    blk = max(g, blk // g * g)
    for i1 in range(0, c, blk):
        i2 = min(i1 + blk, c); W1 = W[:, i1:i2].clone(); E = torch.zeros_like(W1); H1 = Hinv[i1:i2, i1:i2]
        s = None
        for i in range(i2 - i1):
            col = i1 + i
            if col % g == 0:
                s = best_scale(W1[:, i:i + g], qmax); S[:, col // g] = s
            w = W1[:, i]; q = torch.clamp(torch.round(w / s), -qmax - 1, qmax)
            Q[:, col] = q.to(torch.int8)
            err = (w - q * s) / H1[i, i]
            W1[:, i:] -= err[:, None] * H1[i, i:][None, :]
            E[:, i] = err
        W[:, i2:] -= E @ Hinv[i1:i2, i2:]
    return Q, S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--float", required=True); ap.add_argument("--assignment", required=True)
    ap.add_argument("--rows", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--group", type=int, default=32); ap.add_argument("--calib", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=2048); ap.add_argument("--chunk", type=int, default=14)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    asg = json.load(open(a.assignment)); asg = asg.get("assignment", asg)
    tok = AutoTokenizer.from_pretrained(a.float)
    m = AutoModelForCausalLM.from_pretrained(a.float, dtype=torch.bfloat16, device_map={"": "cuda"}).eval()
    rows = [json.loads(l) for l in open(a.rows, encoding="utf-8")]
    calib = [encode(tok, r)[0][: a.max_len] for r in random.Random(1).sample(rows, min(a.calib, len(rows)))]
    mods = {n: mod for n, mod in m.named_modules() if isinstance(mod, torch.nn.Linear) and n in asg}
    missing = [k for k in asg if k not in mods]
    print(f"{len(mods)} linears to quantize; not found: {missing[:5]} ({len(missing)})", flush=True)
    lay = lambda n: int(re.search(r"layers\.(\d+)\.", n).group(1)) if "layers." in n else 10 ** 6
    order = sorted(mods, key=lay); out = {}
    chunks = sorted({lay(n) // a.chunk for n in order})
    for ch in chunks:
        names = [n for n in order if lay(n) // a.chunk == ch]
        Hs, N, hooks = {}, {}, []
        for n in names:
            def hook(mod, inp, n=n):
                x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                if n not in Hs: Hs[n] = torch.zeros(x.shape[1], x.shape[1], device=x.device); N[n] = 0
                Hs[n].addmm_(x.T, x); N[n] += x.shape[0]
            hooks.append(mods[n].register_forward_pre_hook(hook))
        with torch.no_grad():
            for ids in calib:
                m(input_ids=ids.unsqueeze(0).cuda(), use_cache=False)
        for h in hooks: h.remove()
        for n in names:
            W = mods[n].weight.detach().float()
            Q, S = gptq_group(W, Hs.pop(n) / max(1, N[n]), asg[n], g=a.group)
            rel = ((Q.float().view(W.shape[0], -1, a.group) * S[:, :, None]).view_as(W) - W).norm() / W.norm()
            out[n + ".q"], out[n + ".s"] = Q.cpu(), S.cpu()
            print(f"{n}: {asg[n]} bits, rel. weight error {rel:.4f}", flush=True)
        torch.cuda.empty_cache()
    save_file(out, a.out)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
