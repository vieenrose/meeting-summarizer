#!/usr/bin/env python3
"""Raise the magic cache length of a Gemma mobile .tflite (default 32003 -> 65537).

The LiteRT runtime replaces the magic number by the requested context when it loads the model,
but only downwards: constants that carry a context-sized dimension (the two INT32 (1,1,M)
position ranges of the sliding-window mask) cannot grow
(magic_number_utils.cc ResizeConstantBufferToTensorShape: "Magic-number constant buffer is
smaller than updated tensor shape"), so the stock graph cannot be loaded above ctx 32003.

This tool rewrites every occurrence of the magic number M to a larger prime M2:
  - tensor shapes and shape signatures (any dim that is a multiple of M),
  - INT32/INT64 parameter constants holding a multiple of M (RESHAPE/FILL shapes ...),
  - the context-sized position-range constants (regenerated: start + arange(M2)),
  - odml.cache_update composite attributes (flexbuffer, re-encoded: 65537 needs 32 bits).
Weights are carried over verbatim (extended flatbuffer format, offsets fixed up as in
rewrite_mobile_attention.py). Works on the fused or the unfused graph.

Usage: set_magic_ctx.py in.tflite out.tflite [new_magic=65537] [old_magic=32003]
"""
import sys

import flatbuffers
import flatbuffers.flexbuffers as fx
import numpy as np
from ai_edge_litert import schema_py_generated as s


def main(inp, outp, new=65537, old=32003):
    new, old = int(new), int(old)
    raw = open(inp, "rb").read()
    model = s.ModelT.InitFromObj(s.Model.GetRootAsModel(bytearray(raw), 0))
    offs = [(b.offset, b.size) for b in model.buffers if b.offset and b.offset > 1]
    assert offs, "expected the extended format (weights after the flatbuffer)"
    data_start = min(o for o, _ in offs)
    data = raw[data_start:]
    ext = []                                   # (BufferT, bytes) appended after the data section
    n_shape = n_param = n_range = n_attr = 0
    done = {}                                  # buffer index -> already rewritten

    def bytes_of(b):
        if b.data is not None and len(b.data):
            return bytes(b.data), True
        if b.offset and b.offset > 1:
            return raw[b.offset:b.offset + b.size], False
        return None, False

    def scale(v):
        return v // old * new if v and v % old == 0 else v

    for g in model.subgraphs:
        for T in g.tensors:
            big = False
            for attr in ("shape", "shapeSignature"):
                sh = getattr(T, attr)
                if sh is None or not len(sh):
                    continue
                sh2 = [scale(int(v)) for v in sh]
                if sh2 != [int(v) for v in sh]:
                    setattr(T, attr, sh2)
                    n_shape += 1
                    big = attr == "shape" or big
            if T.type not in (s.TensorType.INT32, s.TensorType.INT64) or T.buffer in done:
                assert not (big and T.buffer and bytes_of(model.buffers[T.buffer])[0] is not None
                            and T.buffer not in done), "context-sized constant of unexpected type"
                continue
            b = model.buffers[T.buffer]
            d, inline = bytes_of(b)
            if d is None:
                continue
            dt = np.int32 if T.type == s.TensorType.INT32 else np.int64
            a = np.frombuffer(d, dt)
            if big:                             # context-sized constant: must be start + arange
                assert a.size % old == 0 and a.size // old == 1 and np.all(np.diff(a) == 1), \
                    "context-sized constant is not a position range"
                a2 = (int(a[0]) + np.arange(new)).astype(dt)
                n_range += 1
            else:
                hit = (a != 0) & (a % old == 0)
                if not hit.any():
                    continue
                a2 = np.where(hit, a // old * new, a).astype(dt)
                n_param += 1
            done[T.buffer] = True
            if inline and a2.nbytes == len(d):
                b.data = np.frombuffer(a2.tobytes(), np.uint8)
            else:                               # external (or resized): new aligned payload
                b.data = None
                b.offset, b.size = 2, a2.nbytes
                ext.append((b, a2.tobytes()))
        for op in g.operators:
            if op.builtinOptions2Type != s.BuiltinOptions2.StableHLOCompositeOptions:
                continue
            o = op.builtinOptions2
            ca = bytes(o.compositeAttributes) if o.compositeAttributes is not None else b""
            if not ca:
                continue
            attrs = fx.Loads(ca)
            if not isinstance(attrs, dict):
                continue
            ch = {k: scale(v) for k, v in attrs.items() if isinstance(v, int) and not isinstance(v, bool)
                  and scale(v) != v}
            if ch:
                attrs.update(ch)
                o.compositeAttributes = np.frombuffer(fx.Dumps(attrs), np.uint8)
                n_attr += 1

    def pack():
        b = flatbuffers.Builder(64 * 1024 * 1024)
        b.Finish(model.Pack(b), file_identifier=b"TFL3")
        return b.Output()

    fb1 = bytes(pack())
    align = 64
    new_start = (len(fb1) + align - 1) // align * align
    delta = new_start - data_start
    for buf in model.buffers:
        if buf.offset and buf.offset > 1 and all(buf is not b for b, _ in ext):
            buf.offset += delta
    tail = bytearray()
    base = new_start + len(data)
    for b, payload in ext:
        pad = (-(base + len(tail))) % align
        tail += b"\0" * pad
        b.offset = base + len(tail)
        tail += payload
    fb2 = bytes(pack())
    assert len(fb2) == len(fb1), (len(fb1), len(fb2))
    with open(outp, "wb") as fo:
        fo.write(fb2)
        fo.write(b"\0" * (new_start - len(fb2)))
        fo.write(data)
        fo.write(tail)
    print(f"magic {old} -> {new}: {n_shape} shapes, {n_param} parameter constants, {n_range} position "
          f"ranges, {n_attr} composite attributes; wrote {outp} (delta {delta:+d})")


if __name__ == "__main__":
    main(*sys.argv[1:])
