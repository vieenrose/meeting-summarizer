"""Write the int4 codes and fp16 scales of a Q4_0 GGUF (e.g. imatrix-quantized) into a K2 LiteRT .tflite exported
with int4 block-32 weights (distill/export_k2_litert.py, recipe dynamic_int4_block32_qkv8), in place, at equal size.

Q4_0 and LiteRT's blockwise int4 are the same layout: per block of 32 inputs, one fp16 scale, codes in [-8, 7],
value = scale * code (Q4_0 stores code + 8). Only the byte order differs (Q4_0: element j in the low nibble and j + 16
in the high nibble of byte j; LiteRT: consecutive pairs). Tflite tensor names don't name the layer, so each int4
tensor is matched to the GGUF tensor of the same shape whose dequantized values are closest.

XNNPACK computes with bf16 scales, so --bf16-scales rounds each scale to bf16 first (pass the same flag to
--gguf-out to get a GGUF with exactly the weights LiteRT will use, for llama.cpp evaluation).

  --negate-test: instead of injecting, negate every code and scale of the tflite (checks negative scales work:
  the output must be unchanged; Q4_0 has negative scales whenever a block's largest-magnitude value is positive).
"""
import argparse
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from distill.tflite_ints import TFL, TT, fb, pack, unpack  # noqa: E402

sys.path.insert(0, os.path.expanduser("~/llama.cpp/gguf-py"))
from gguf import GGMLQuantizationType, GGUFReader  # noqa: E402

ROLES = ("attn_output", "ffn_gate", "ffn_up", "ffn_down")


def bf16_round(x):
    b = x.astype(np.float32).view(np.uint32)
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return b.view(np.float32)


def int4_tensors(m):
    """[(weight tensor, scale tensor)] over all subgraphs, one entry per weight buffer."""
    seen, out = set(), []
    for si in range(m.m.SubgraphsLength()):
        sg = m.m.Subgraphs(si)
        for i in range(sg.TensorsLength()):
            t = sg.Tensors(i)
            q = t.Quantization()
            if TT.get(t.Type()) == "INT4" and q and q.DetailsType() == 2 and t.Buffer() not in seen:
                bq = fb.BlockwiseQuantization()
                bq.Init(q.Details().Bytes, q.Details().Pos)
                assert bq.BlockSize() == 32, bq.BlockSize()
                s = sg.Tensors(bq.Scales())
                assert TT[s.Type()] == "FLOAT16", TT[s.Type()]
                seen.add(t.Buffer())
                out.append((t, s))
    return out


def q4_0_codes(t):
    """GGUF Q4_0 tensor -> (codes int8 [rows, cols], scales fp16 [rows, cols / 32])."""
    raw = np.asarray(t.data).reshape(-1, 18)
    d = raw[:, :2].copy().view(np.float16).reshape(-1)
    qs = raw[:, 2:]
    q = np.concatenate([qs & 0xF, qs >> 4], -1).astype(np.int8) - 8   # [blocks, 32] in element order
    rows = int(t.shape[1]) if len(t.shape) > 1 else 1
    return q.reshape(rows, -1), d.reshape(rows, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tflite", required=True)
    ap.add_argument("--gguf", help="Q4_0 GGUF whose attn_output / ffn_* tensors are Q4_0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bf16-scales", action="store_true")
    ap.add_argument("--negate-test", action="store_true")
    a = ap.parse_args()
    m = TFL(a.tflite)
    pairs = int4_tensors(m)
    buf = bytearray(m.buf)

    def put(t, arr):
        o, n = m.span(t)
        b = arr.tobytes()
        assert len(b) == n, (len(b), n)
        buf[o:o + n] = b

    if a.negate_test:
        for t, s in pairs:
            put(t, pack(-unpack(m.raw(t), "INT4"), "INT4"))
            put(s, -m.raw(s).view(np.float16))
    else:
        src = {}
        for t in GGUFReader(a.gguf).tensors:
            if t.name.split(".")[-2] in ROLES:   # a role kept Q8_0 here must be int8 in the tflite too (count check below)
                assert t.tensor_type in (GGMLQuantizationType.Q4_0, GGMLQuantizationType.Q8_0), (t.name, t.tensor_type.name)
                if t.tensor_type == GGMLQuantizationType.Q4_0:
                    src[t.name] = q4_0_codes(t)
        used, worst = set(), 0.0
        for t, s in pairs:
            shape = tuple(int(x) for x in t.ShapeAsNumpy())
            mine = (unpack(m.raw(t), "INT4").reshape(shape[0], -1, 32)
                    * m.raw(s).view(np.float16).astype(np.float32).reshape(shape[0], -1, 1)).reshape(shape)
            best = None
            for name, (q, d) in src.items():
                if name in used or q.shape != shape:
                    continue
                w = (q.reshape(shape[0], -1, 32) * d.astype(np.float32)[..., None]).reshape(shape)
                err = float(np.linalg.norm(mine[:256] - w[:256]) / np.linalg.norm(w[:256]))
                if best is None or err < best[0]:
                    best = (err, name)
            err, name = best
            assert err < 0.3, (name, err)          # a wrong match is ~1.4 (unrelated matrices)
            worst = max(worst, err)
            used.add(name)
            q, d = src[name]
            if a.bf16_scales:
                d = bf16_round(d.astype(np.float32)).astype(np.float16)
            put(t, pack(q.reshape(-1), "INT4"))
            put(s, np.ascontiguousarray(d))
        assert len(used) == len(src) == len(pairs), (len(used), len(src), len(pairs))
        print(f"injected {len(used)} int4 tensors, worst match error {worst:.3f}", flush=True)
    tmp = a.out + ".tmp"
    open(tmp, "wb").write(bytes(buf))
    os.replace(tmp, a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
