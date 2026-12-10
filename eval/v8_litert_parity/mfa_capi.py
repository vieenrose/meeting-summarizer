"""ctypes wrapper over libmfa_parity.so (mfa_capi_v3_shim.cc). No torch, no tokenizer."""
from __future__ import annotations

import ctypes as C
import os

ABI = "mfap-2"
MODE_BRIEF, MODE_TITLE, MODE_RAG = 0, 1, 2
MODE_NAMES = {MODE_BRIEF: "SUMMARY_BRIEF_500", MODE_TITLE: "TITLE", MODE_RAG: "RAG_QA"}
CFG_FIELDS = ["mode", "v3_enabled", "brief_v3_breakers", "period_ramp", "ts_fsm", "dry_mult_x1000", "dry_last_n",
              "max_h2", "ramp_start", "ramp_end", "hard_stop", "dup_ngram", "max_new", "top_k", "eos", "title_max_tokens"]
DEFAULT_LIB = "/media/big-disk-2/bolt/tmp/v8_litert_parity_build/libmfa_parity.so"


class Stats(C.Structure):
    _fields_ = [("prefilled", C.c_int), ("reused", C.c_int), ("generated", C.c_int), ("prefill_s", C.c_double),
                ("decode_s", C.c_double), ("reason", C.c_char * 16), ("mode", C.c_int), ("v3_enabled", C.c_int),
                ("softcap_applied", C.c_int)]


class ContractError(RuntimeError):
    """mfap_generate returned -2: BRIEF v3 / TITLE before set_vocab_text_pieces()."""


def _bytes_arrays(items):
    n = len(items)
    ptrs = (C.c_char_p * n)(*items)
    lens = (C.c_int * n)(*[len(x) for x in items])
    return ptrs, lens


class Lib:
    def __init__(self, path: str | None = None):
        path = path or os.environ.get("MFA_PARITY_LIB", DEFAULT_LIB)
        self.path = path
        L = self.L = C.CDLL(path)
        L.mfap_abi_version.restype = C.c_char_p
        L.mfap_last_error.restype = C.c_char_p
        if L.mfap_abi_version().decode() != ABI:
            raise RuntimeError(f"{path}: ABI {L.mfap_abi_version()!r} != {ABI!r}")
        P = C.c_void_p
        L.mfap_open.restype = P
        L.mfap_open.argtypes = [C.c_char_p, C.c_char_p, C.c_int, C.c_int, C.c_char_p]
        for f in ("mfap_close", "mfap_cancel", "mfap_vt_free", "mfap_guard_free"):
            getattr(L, f).argtypes = [P]
        for f in ("mfap_vocab", "mfap_context", "mfap_vocab_text_set"):
            getattr(L, f).argtypes = [P]
        L.mfap_set_vocab_text_pieces.argtypes = [P, C.c_int, C.POINTER(C.c_char_p), C.POINTER(C.c_int),
                                                 C.POINTER(C.c_char_p), C.POINTER(C.c_int), C.POINTER(C.c_ubyte)]
        L.mfap_describe_config.argtypes = [C.c_int, C.c_int, C.c_int, C.POINTER(C.c_int32)]
        L.mfap_generate.argtypes = [P, C.c_int, C.c_int, C.POINTER(C.c_int), C.c_int, C.c_int, C.c_float, C.c_int,
                                    C.c_float, C.c_uint, C.c_int, C.POINTER(C.c_int), C.c_int, C.c_float,
                                    C.POINTER(C.c_int), C.c_int, C.POINTER(Stats)]
        L.mfap_vt_new.restype = P
        L.mfap_vt_set.argtypes = [P, C.c_int, C.POINTER(C.c_char_p), C.POINTER(C.c_int), C.POINTER(C.c_char_p),
                                  C.POINTER(C.c_int), C.POINTER(C.c_ubyte)]
        L.mfap_vt_info.argtypes = [P, C.c_int, C.POINTER(C.c_int), C.c_char_p, C.c_int]
        L.mfap_guard_new.restype = P
        L.mfap_guard_new.argtypes = [P, C.c_int, C.c_int, C.c_int, C.c_int]
        L.mfap_guard_apply.argtypes = [P, C.POINTER(C.c_float), C.c_int]
        L.mfap_guard_on_token.argtypes = [P, C.c_int]
        L.mfap_guard_effective_max_new.argtypes = [P]
        L.mfap_guard_effective_max_new.restype = C.c_int
        L.mfap_describe_config.restype = C.c_int
        L.mfap_get_stops.argtypes = [P, C.POINTER(C.c_int), C.c_int]
        L.mfap_get_stops.restype = C.c_int
        L.mfap_set_stops.argtypes = [P, C.POINTER(C.c_int), C.c_int]
        L.mfap_set_stops.restype = C.c_int
        L.mfap_sample_draws.argtypes = [C.POINTER(C.c_float), C.c_int, C.c_float, C.c_int, C.c_float, C.c_uint, C.c_int, C.POINTER(C.c_int)]
        L.mfap_sample_draws.restype = C.c_int

    def err(self) -> str:
        return (self.L.mfap_last_error() or b"").decode("utf-8", "replace")

    def describe(self, mode: int, use_v3: bool = True, eos: int = 1) -> dict:
        out = (C.c_int32 * 16)()
        if self.L.mfap_describe_config(mode, int(use_v3), eos, out) < 0:
            raise RuntimeError("describe_config: " + self.err())
        return dict(zip(CFG_FIELDS, list(out)))

    def sample_draws(self, logits, temp=0.8, top_k=40, top_p=0.95, seed=0, n=16):
        import numpy as np
        lg = np.ascontiguousarray(logits, dtype=np.float32)
        out = (C.c_int * n)()
        r = self.L.mfap_sample_draws(lg.ctypes.data_as(C.POINTER(C.c_float)), lg.size, float(temp), int(top_k),
                                     float(top_p), int(seed) & 0xFFFFFFFF, n, out)
        if r < 0:
            raise RuntimeError("sample_draws: " + self.err())
        return list(out)


def _upload_args(pieces, texts, flags):
    if not (len(pieces) == len(texts) == len(flags)):
        raise ValueError(f"_upload_args: mismatched lengths pieces={len(pieces)} texts={len(texts)} flags={len(flags)}")
    pp, pl = _bytes_arrays(pieces)
    tp, tl = _bytes_arrays(texts)
    fl = (C.c_ubyte * len(flags))(*flags)
    return pp, pl, tp, tl, fl


class VocabOnly:
    """Model-free VocabTable (unit tests)."""

    def __init__(self, lib: Lib, pieces, texts=None, flags=None):
        self.lib, self.n = lib, len(pieces)
        self.h = lib.L.mfap_vt_new()
        texts = texts if texts is not None else pieces
        flags = flags if flags is not None else [0] * self.n
        a = _upload_args(pieces, texts, flags)
        if lib.L.mfap_vt_set(self.h, self.n, a[0], a[1], a[2], a[3], a[4]) != 0:
            raise RuntimeError(lib.err())

    def info(self, tid: int):
        if not self.h:
            raise RuntimeError("VocabOnly closed")
        fl, buf = C.c_int(), C.create_string_buffer(256)
        n = self.lib.L.mfap_vt_info(self.h, tid, C.byref(fl), buf, 256)
        if n < 0:
            raise RuntimeError("mfap_vt_info: " + self.lib.err())
        return {"special": bool(fl.value & 1), "byte": bool(fl.value & 2), "text": buf.raw[:n]}

    def close(self):
        if self.h:
            self.lib.L.mfap_vt_free(self.h)
            self.h = None

    def __enter__(self): return self
    def __exit__(self, *a): self.close()


class Guard:
    """Model-free mode-scoped OutputGuard over a VocabOnly."""

    def __init__(self, vt: VocabOnly, mode: int, use_v3: bool = True, eos: int = 1, max_new: int = 0):
        self.vt, self.lib = vt, vt.lib
        self.h = self.lib.L.mfap_guard_new(vt.h, mode, int(use_v3), eos, max_new)
        if not self.h:
            raise RuntimeError("guard_new: " + vt.lib.err())

    def apply(self, logits) -> int:
        """In place on a float32 numpy array; returns the number of logits modified."""
        import numpy as np
        assert logits.dtype == np.float32 and logits.flags["C_CONTIGUOUS"]
        if not self.h:
            raise RuntimeError("Guard closed")
        r = self.lib.L.mfap_guard_apply(self.h, logits.ctypes.data_as(C.POINTER(C.c_float)), logits.size)
        if r < 0:
            raise RuntimeError("mfap_guard_apply: " + self.lib.err())
        return r

    def on_token(self, tok: int) -> bool:
        if not self.h:
            raise RuntimeError("Guard closed")
        r = self.lib.L.mfap_guard_on_token(self.h, tok)
        if r < 0:
            raise RuntimeError("mfap_guard_on_token: " + self.lib.err())
        return bool(r)

    def effective_max_new(self) -> int:
        if not self.h:
            raise RuntimeError("Guard closed")
        r = self.lib.L.mfap_guard_effective_max_new(self.h)
        if r < 0:
            raise RuntimeError("mfap_guard_effective_max_new: " + self.lib.err())
        return r

    def close(self):
        if self.h:
            self.lib.L.mfap_guard_free(self.h)
            self.h = None

    def __enter__(self): return self
    def __exit__(self, *a): self.close()


class Engine:
    def __init__(self, lib: Lib, work: str, graph: str, threads: int = 2, cache: str = ""):
        self.lib = lib
        self.h = lib.L.mfap_open(work.encode(), graph.encode(), 0, threads, cache.encode())
        if not self.h:
            raise RuntimeError("mfap_open failed: " + lib.err())
        self.vocab = lib.L.mfap_vocab(self.h)
        self.context = lib.L.mfap_context(self.h)

    @property
    def text_set(self) -> bool:
        return bool(self.lib.L.mfap_vocab_text_set(self.h))

    def set_vocab_text_pieces(self, pieces, texts, flags):
        a = _upload_args(pieces, texts, flags)
        if self.lib.L.mfap_set_vocab_text_pieces(self.h, len(pieces), *a) != 0:
            raise RuntimeError("set_vocab_text_pieces: " + self.lib.err())

    def get_stops(self):
        if not self.h:
            raise RuntimeError("Engine closed")
        cap = 64
        while True:
            buf = (C.c_int * cap)()
            n = self.lib.L.mfap_get_stops(self.h, buf, cap)
            if n < 0:
                raise RuntimeError("get_stops: " + self.lib.err())
            if n <= cap:
                return list(buf[:n])
            cap = n  # reallocate when n > 64

    def set_stops(self, stops):
        """Empty/None restores the engine default stop set (never 'no stops'), mirroring Engine::generate."""
        arr = (C.c_int * len(stops))(*stops) if stops else (C.c_int * 1)()
        if self.lib.L.mfap_set_stops(self.h, arr, len(stops)) != 0:
            raise RuntimeError("set_stops: " + self.lib.err())

    def generate(self, mode: int, ids, *, use_v3=True, max_new=512, temp=0.0, top_k=1, top_p=1.0, seed=0, eos=1,
                 stops=None, softcap=30.0, out_cap=None):
        # stops=None/() -> nstops=0 -> shim defaults to the engine stop set (see mfap_get_stops).
        # Like Engine::generate, the terminating stop token IS included in the returned token list.
        if not self.h:
            raise RuntimeError("Engine closed")
        out_cap = max_new if out_cap is None else out_cap   # explicit out_cap=0 honored (R2-P2-2)
        stops = stops or ()
        arr = (C.c_int * len(ids))(*ids)
        st_arr = (C.c_int * max(1, len(stops)))(*stops)
        out = (C.c_int * out_cap)()
        st = Stats()
        n = self.lib.L.mfap_generate(self.h, mode, int(use_v3), arr, len(ids), max_new, temp, top_k, top_p, seed, eos,
                                     st_arr, len(stops), softcap, out, out_cap, C.byref(st))
        if n == -2:
            raise ContractError(self.lib.err())
        if n < 0:
            raise RuntimeError("mfap_generate: " + self.lib.err())
        return list(out[:n]), st

    def cancel(self): self.lib.L.mfap_cancel(self.h)

    def close(self):
        if self.h:
            self.lib.L.mfap_close(self.h)
            self.h = None

    def __enter__(self): return self
    def __exit__(self, *a): self.close()
