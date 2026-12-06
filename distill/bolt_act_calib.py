"""Recalibrate the static int8 activation scales of a Bolt->mobile checkpoint (2026-10-30). Google's scales come from
Google's QAT and clip Bolt's activations (val loss 11.3 vs 1.27 without activation quant). With activation quant off and
Bolt's float linears in place, record each QuantizedLinear's input/output values on training rows and pick per tensor
the clip (fraction of absmax) that minimizes int8 quant MSE on a sample. Rewrites <pre>/model.safetensors in place."""
import argparse, glob, json, os, random, sys
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.integrations import gemma_quant as gq

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import distill.sft_mobile_qat as smq  # noqa: E402
import distill.gptq_mobile as gm  # noqa: E402
from distill.sft_agent import encode  # noqa: E402

ALPHAS = torch.tensor([1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1])


def best_scale(mx, sample):
    best = None
    for a in ALPHAS.tolist():
        s = a * mx / 127
        e = ((torch.clamp(torch.round(sample / s), -128, 127) * s - sample) ** 2).mean().item()
        if best is None or e < best[0]:
            best = (e, s)
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre", required=True); ap.add_argument("--bolt", required=True)
    ap.add_argument("--rows", default="data/train/agent_sft_rows_v6.jsonl"); ap.add_argument("--n", type=int, default=24)
    a = ap.parse_args()
    ident = lambda x, s, bits=8: x
    gq.apply_srq = ident; smq.srq_ste = ident; gm.srq_ste = ident
    tok = AutoTokenizer.from_pretrained(a.pre)
    m = AutoModelForCausalLM.from_pretrained(a.pre, dtype=torch.bfloat16).cuda().eval()
    dense = {}
    for fn in glob.glob(os.path.join(a.bolt, "model-0*.safetensors")):
        h = safe_open(fn, "pt"); dense.update({k: h.get_tensor(k) for k in h.keys() if "layers." in k})
    for n, q in smq.wrap(m, 1, 1).items():
        q.__class__ = gm.GPTQLinear; q.setup(); q.lora_B.data.zero_(); q.wd = dense[n + ".weight"].to(torch.bfloat16).cuda()
    del dense
    stats = {}

    def hook(name):
        def f(mod, inp, out):
            for side, t in (("input", inp[0]), ("output", out)):
                t = t.detach().float().flatten()
                st = stats.setdefault(f"{name}.{side}_activation_scale", [0.0, []])
                st[0] = max(st[0], t.abs().max().item())
                st[1].append(t[torch.randint(0, t.numel(), (8192,), device=t.device)].cpu())
        return f
    names = {}
    for name, mod in m.named_modules():
        if isinstance(mod, (gm.GPTQLinear, gq.QuantizedLinear)) or hasattr(mod, "input_activation_scale"):
            if any(name.startswith(p + ".") for p in names):
                continue
            names[name] = mod; mod.register_forward_hook(hook(name))
    rows = [json.loads(l) for l in open(a.rows)]
    random.Random(1).shuffle(rows)   # seed 1: disjoint from the seed-0 diag rows
    with torch.no_grad():
        for r in rows[:a.n]:
            i, _ = encode(tok, r)
            m(i[:4096][None].cuda())
    sd = safe_open(os.path.join(a.pre, "model.safetensors"), "pt")
    T = {k: sd.get_tensor(k) for k in sd.keys()}
    hit = 0
    for k, (mx, smp) in stats.items():
        key = k if k in T else None
        if key is None:
            alt = [t for t in T if t.endswith(k.split("model.", 1)[-1])]
            key = alt[0] if len(alt) == 1 else None
        if key is None:
            print("no key", k); continue
        old = float(T[key])
        if old == 0.0:
            continue   # Google leaves this activation unquantized (e.g. lm_head logits): keep it so
        T[key] = torch.tensor(best_scale(mx, torch.cat(smp)), dtype=T[key].dtype).reshape(T[key].shape); hit += 1
        if hit <= 6 or hit % 100 == 0:
            print(f"{key}: {old:.4g} -> {float(T[key]):.4g} (absmax {mx:.4g})")
    save_file(T, os.path.join(a.pre, "model.safetensors"), metadata={"format": "pt"})
    print(f"rescaled {hit} of {len(stats)}")


if __name__ == "__main__":
    main()
