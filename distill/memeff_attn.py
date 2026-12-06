"""Linear-memory attention for LFM3 long-context SFT (2026-11-03). HF's sdpa path builds a dense L x L mask for the
sliding-window layers (OOM past ~70k tokens); here full layers use SDPA is_causal (no mask) and sliding layers use FlexAttention."""
import torch, torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention, create_block_mask
from transformers import AttentionInterface

import torch._dynamo
torch._dynamo.config.cache_size_limit = 128
torch._dynamo.config.accumulated_cache_size_limit = 512
_flex = torch.compile(flex_attention, dynamic=False)
BUCKET = 4096
_masks = {}


def _block_mask(L, w, dev):
    key = (L, w, str(dev))
    if key not in _masks:
        _masks.clear()
        _masks[key] = create_block_mask(lambda b, h, q, kv: (q >= kv) & (q - kv < w), None, None, L, L, device=dev, _compile=True)
    return _masks[key]


def memeff(module, q, k, v, attention_mask, dropout=0.0, scaling=None, sliding_window=None, **kw):
    L = q.shape[2]
    if sliding_window:
        Lp = -(-L // BUCKET) * BUCKET   # causal => zero-padded tail keys never reach real queries; few distinct shapes to compile
        pad = lambda t: F.pad(t, (0, 0, 0, Lp - L))
        o = _flex(pad(q), pad(k), pad(v), block_mask=_block_mask(Lp, sliding_window, q.device), scale=scaling, enable_gqa=True)[:, :, :L]
    else:
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scaling, enable_gqa=True)
    return o.transpose(1, 2).contiguous(), None


AttentionInterface.register("memeff", memeff)


def patch_mlp(model, chunk=16384):
    """Sequence-chunked, checkpointed SwiGLU MLP: only one chunk of the 8192-wide intermediates is alive at a time."""
    from torch.utils.checkpoint import checkpoint
    cls = next(type(m) for m in model.modules() if type(m).__name__ == "Lfm3MLP")

    def fwd(self, x):
        f = lambda t: self.w2(F.silu(self.w1(t)) * self.w3(t))
        if x.shape[1] <= chunk or not torch.is_grad_enabled():
            return f(x)
        return torch.cat([checkpoint(f, x[:, i:i + chunk], use_reentrant=False) for i in range(0, x.shape[1], chunk)], 1)
    cls.forward = fwd


WIN_BLOCK = 2048


def _window_block(q, k, v, i, w, scale):
    j = min(i + WIN_BLOCK, q.shape[2]); s = max(0, i - w + 1)
    qi = torch.arange(i, j, device=q.device)[:, None]; ki = torch.arange(s, j, device=q.device)[None]
    return F.scaled_dot_product_attention(q[:, :, i:j], k[:, :, s:j], v[:, :, s:j], attn_mask=(qi >= ki) & (qi - ki < w), scale=scale, enable_gqa=True)


def patch_spark(model, chunk=16384):
    """Spark-X2.6: same linear-memory path. Its modeling calls eager_attention_forward directly and always builds dense masks, so
    swap the helper for memeff (gate, rotary and out_proj stay in Spark2_5Attention.forward) and hand the model an empty mask dict."""
    import sys
    from torch.utils.checkpoint import checkpoint
    mod = sys.modules[next(type(m) for m in model.modules() if type(m).__name__ == "Spark2_5Attention").__module__]
    assert model.config.attention_dropout == 0

    def eager(module, query, key, value, attention_mask=None, scaling=None, dropout=0.0, **kw):
        assert attention_mask is None
        w = module.sliding_window
        if not w:
            o = F.scaled_dot_product_attention(query, key, value, is_causal=True, scale=scaling, enable_gqa=True)
        else:   # FlexAttention cannot compile for head_dim 256 (Triton out of resource): exact window with plain SDPA, one query block at a time
            o = torch.cat([checkpoint(_window_block, query, key, value, i, w, scaling, use_reentrant=False) for i in range(0, query.shape[2], WIN_BLOCK)], 2)
        return o, None   # [B, H, L, D]: Spark's forward applies the headwise gate before transposing
    mod.eager_attention_forward = eager

    def fwd(self, x):
        f = lambda t: self.down_proj(self.act_fn(self.gate_proj(t)) * self.up_proj(t))
        if x.shape[1] <= chunk or not torch.is_grad_enabled():
            return f(x)
        return torch.cat([checkpoint(f, x[:, i:i + chunk], use_reentrant=False) for i in range(0, x.shape[1], chunk)], 1)
    mod.Spark2_5MLP.forward = fwd
    inner = next(m for m in model.modules() if type(m).__name__ == "Spark2_5Model")
    inner.register_forward_pre_hook(lambda m, a, k: (a, {**k, "attention_mask": {}, "use_cache": False}), with_kwargs=True)
    # the model casts hidden states to float32 and keeps them so across layers: 28 checkpointed copies at 800 MB each for 98k tokens
    inner.layers[0].register_forward_pre_hook(lambda m, a: (a[0].to(torch.bfloat16),) + a[1:])


def fix_spark_class(base):
    """Spark's remote code declares _tied_weights_keys as a list; transformers 5 wants {target: source}. Load-time fix, weights untouched."""
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    cls = get_class_from_dynamic_module("modeling_spark.Spark2_5ForCausalLM", base)
    cls._tied_weights_keys = {"lm_head.weight": "model.embedding.weight"}
