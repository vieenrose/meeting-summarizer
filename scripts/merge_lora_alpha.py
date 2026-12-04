#!/usr/bin/env python3
"""Linear LoRA adapter merge: alpha * adapter_a + (1 - alpha) * adapter_b."""
from __future__ import annotations

import argparse
import pathlib
import shutil

import torch
from safetensors.torch import load_file, save_file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-a", required=True, help="Newer Day 4b adapter (weight alpha)")
    ap.add_argument("--adapter-b", required=True, help="Baseline Day 4 adapter (weight 1 - alpha)")
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pa = pathlib.Path(args.adapter_a)
    pb = pathlib.Path(args.adapter_b)
    pout = pathlib.Path(args.out)
    pout.mkdir(parents=True, exist_ok=True)

    for fname in ("README.md", "adapter_config.json", "chat_template.jinja", "tokenizer.json", "tokenizer_config.json"):
        src = pa / fname
        if src.exists():
            shutil.copy2(src, pout / fname)

    sa = load_file(str(pa / "adapter_model.safetensors"))
    sb = load_file(str(pb / "adapter_model.safetensors"))
    assert set(sa.keys()) == set(sb.keys()), "Adapter key mismatch"

    merged = {}
    al = args.alpha
    for k in sa:
        merged[k] = (al * sa[k].float() + (1.0 - al) * sb[k].float()).to(sa[k].dtype)

    save_file(merged, str(pout / "adapter_model.safetensors"))
    print(f"Merged alpha={al:.2f}: {len(merged)} tensors -> {pout}")


if __name__ == "__main__":
    main()
