"""Stock litert-torch export_hf (0.10.0) with int4 blockwise-32 block scales floored at 2^-14, as in litert-community's
Bolt-E4B int4 file (recipe distill/recipe_int4_b32_emb4cw.json). Tiny scales would otherwise underflow in fp16.
Usage: export_lt_int4.py <export_hf flags...>"""
import sys

from litert_torch.generative.export_hf import export_main  # keep the export's own import order
import numpy as np
from ai_edge_quantizer.algorithms.uniform_quantize import uniform_quantize_tensor as _u

FLOOR = np.float32(2.0 ** -14)
_orig = _u.tensor_zp_scale_from_min_max


def _floored(min_value, max_value, num_bits, symmetric, granularity, *args, **kwargs):
    zp, scale = _orig(min_value, max_value, num_bits, symmetric, granularity, *args, **kwargs)
    if _u.is_blockwise(granularity) and num_bits == 4:
        assert symmetric, "asymmetric blockwise int4 not covered"
        scale = np.maximum(scale, FLOOR).astype(scale.dtype)
    return zp, scale


_u.tensor_zp_scale_from_min_max = _floored
sys.argv = ["litert_torch.generative.export_hf"] + sys.argv[1:]
export_main.main(None)
