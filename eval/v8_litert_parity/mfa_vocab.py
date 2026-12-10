"""Deterministic SentencePiece vocab export for `Engine::set_vocab_pieces()` + `set_vocab_text_pieces()`.

Same derivation as `export_vocab()` in tools/litert_fused/mfa5_v8/parity/guard_v3_parity.py (PR #10, parity/README.md):

  piece   = tok.decode([id], skip_special_tokens=False)          -> OutputGuard / DRY text model (decoded piece)
  text    = convert_ids_to_tokens(id) with '▁' -> ' '             -> VocabTable::text_piece
  flags   bit0 = added token with special=True                     -> is_special_text
          bit1 = `<0xHH>` byte-fallback token that is not special -> is_byte_token, text = the raw byte

Pure functions over any object exposing `__len__`, `decode`, `convert_ids_to_tokens`, `added_tokens_decoder`
(a HF tokenizer, or a stub in unit tests). No torch / no model.
"""
from __future__ import annotations

import hashlib
import re

SPECIAL, BYTE_FALLBACK = 1, 2
_BYTE_RE = re.compile(r"<0x([0-9A-Fa-f]{2})>")


def export_vocab(tok, vocab_size: int | None = None):
    """-> (pieces: list[bytes], texts: list[bytes], flags: list[int]), length == len(tok) (or vocab_size, padded)."""
    n = len(tok)
    added = getattr(tok, "added_tokens_decoder", {}) or {}
    pieces, texts, flags = [], [], []
    for tid in range(n):
        piece = tok.decode([tid], skip_special_tokens=False)
        tstr = tok.convert_ids_to_tokens(tid)
        f = 0
        at = added.get(tid)
        if at is not None and getattr(at, "special", False):
            f |= SPECIAL
        m = _BYTE_RE.fullmatch(tstr)
        if m and not f:
            f |= BYTE_FALLBACK
            text_b = bytes([int(m.group(1), 16)])
        else:
            text_b = tstr.replace("▁", " ").encode("utf-8", "surrogatepass")
        pieces.append(piece.encode("utf-8", "surrogatepass"))
        texts.append(text_b)
        flags.append(f)
    if vocab_size is not None:
        if vocab_size < n:
            raise ValueError(f"engine vocab {vocab_size} < tokenizer vocab {n}")
        pad = vocab_size - n
        pieces += [b""] * pad
        texts += [b""] * pad
        flags += [0] * pad
    return pieces, texts, flags


def fingerprint(pieces, texts, flags) -> str:
    """sha256 over the exact upload (length-prefixed), to log which vocab a run used."""
    h = hashlib.sha256()
    for p, t, f in zip(pieces, texts, flags):
        h.update(len(p).to_bytes(4, "little") + p + len(t).to_bytes(4, "little") + t + bytes([f]))
    return h.hexdigest()
