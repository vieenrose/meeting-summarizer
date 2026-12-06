"""K2-Horizon (Llama, YaRN RoPE, untied lm_head) checkpoint -> LiteRT tflite (prefill/decode).

Same flags as litert_torch's converters. The rope cache reproduces transformers' YaRN: inv_freq from
`_compute_yarn_parameters`, cos/sin scaled by its attention factor. Needs the tflite schema shim on PYTHONPATH.
    python distill/export_k2_litert.py --checkpoint_path runs/sft/k2-dpo-big/lora/epoch0 --output_path runs/lt/k2 \
        --output_name_prefix k2 --quantize dynamic_int4_block32 --kv_cache_max_len 4096 --prefill_seq_lens 128
"""
import json, os
from absl import app, flags
import torch
import litert_torch.generative.layers.model_config as cfg
from litert_torch.generative.utilities import converter, model_builder
from transformers import PretrainedConfig
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

converter.define_conversion_flags('k2', default_mask_as_input=True, default_transpose_kv_cache=True)
FLAGS = flags.FLAGS
converter.create_quantize_suffix = lambda q: {'none': 'f32', 'dynamic_int8': 'q8', 'dynamic_int4_block32': 'q4b32'}.get(q, q)
_flag_recipe = converter.get_quant_recipe_from_flag


def _recipe(quantize, model_config):
    """'dynamic_int4_block32_e8': attention + feed-forward int4 block-32, embedding and lm_head (the default
    scope) int8 channelwise -- the grid of sft_agent.py --qat4 --qat-embed8. '..._qkv8': the fused q/k/v projection
    int8 too (only the attention output and the feed-forward int4) -- adds --qat-int8 'q_proj|k_proj|v_proj'.
    '..._qkv8d3': also the down projection of layers 0-2 int8 (the most sensitive; dev KL 0.088 -> 0.065, +12 MB)."""
    if quantize not in ('dynamic_int4_block32_e8', 'dynamic_int4_block32_qkv8', 'dynamic_int4_block32_qkv8d3'):
        return _flag_recipe(quantize, model_config)
    from litert_torch.generative.quantize import quant_attrs as qa, quant_recipe as qr, quant_recipe_utils as qu
    from litert_torch.quantize import quant_config as qc
    q4 = qu.create_layer_quant_dynamic(qa.Dtype.INT4, qa.Granularity.BLOCKWISE_32)
    q8 = qu.create_layer_quant_dynamic(qa.Dtype.INT8, qa.Granularity.CHANNELWISE)
    from litert_torch.quantize import translate_recipe as tr
    # the stock attention/feedforward regexes ('transformer_block/...') match no op here: ops are named
    # '...layers.attention.TransformerBlock_<i>/...'; embedding ('arith.constant*') and lm_head fall to the default
    def translate(recipe):
        rm = tr.quantizer.recipe_manager.RecipeManager()
        tr._set_quant_config(rm, q8, '.*')
        tr._set_quant_config(rm, q4, '.*TransformerBlock_.*' if quantize.endswith('_e8') else
                             '.*TransformerBlock_.*(GatedFeedForward|Linear_output).*')
        if quantize.endswith('_qkv8d3'):   # the last matching rule wins
            tr._set_quant_config(rm, q8, '.*TransformerBlock_[0-2]/.*GatedFeedForward_ff/.*Linear_w2.*')
        return rm.get_quantization_recipe()
    tr.translate_to_ai_edge_recipe = translate
    return qc.QuantConfig(generative_recipe=qr.GenerativeQuantRecipe(default=q8, _model_config=model_config))


converter.get_quant_recipe_from_flag = _recipe


def config_for(path):
    hf = json.load(open(os.path.join(path, 'config.json')))
    pc = PretrainedConfig.from_dict(hf)
    inv_freq, att = ROPE_INIT_FUNCTIONS['yarn'](pc, 'cpu')

    def rope(input_pos, n_elem, base, **_):
        t = torch.outer(input_pos.float(), inv_freq.float())
        return torch.cos(t) * att, torch.sin(t) * att

    norm = cfg.NormalizationConfig(type=cfg.NormalizationType.RMS_NORM, epsilon=hf['rms_norm_eps'])
    block = cfg.TransformerBlockConfig(
        attn_config=cfg.AttentionConfig(num_heads=hf['num_attention_heads'], head_dim=hf['head_dim'],
                                        num_query_groups=hf['num_key_value_heads'], rotary_base=10000, rotary_percentage=1.0),
        ff_config=cfg.FeedForwardConfig(type=cfg.FeedForwardType.GATED, activation=cfg.ActivationConfig(cfg.ActivationType.SILU),
                                        intermediate_size=hf['intermediate_size']),
        pre_attention_norm_config=norm, post_attention_norm_config=norm)
    return cfg.ModelConfig(vocab_size=hf['vocab_size'], num_layers=hf['num_hidden_layers'], max_seq_len=8192,
                           embedding_dim=hf['hidden_size'], block_configs=block, final_norm_config=norm,
                           lm_head_share_weight_with_embedding=False, build_rope=rope)


def build(checkpoint_path, custom_loader=None, mask_cache_size=0):
    return model_builder.build_decoder_only_model(
        checkpoint_path=checkpoint_path, config=config_for(checkpoint_path),
        tensor_names=model_builder.TENSOR_NAMES_WITH_SEPARATE_LM_HEAD, model_class=model_builder.DecoderOnlyModel,
        custom_loader=custom_loader, mask_cache_size=mask_cache_size)


def main(_):
    converter.build_and_convert_to_tflite_from_flags(build)


if __name__ == '__main__':
    app.run(main)
