"""Gemma-3-270M checkpoint -> LiteRT tflite (prefill/decode), with a mixed recipe.

The 270M model holds ~170M of its parameters in the embedding table (tied with the output head); int4 there
makes the model degenerate, so `--quantize mixed4` puts int4 block-32 on attention/feed-forward and int8
channel-wise on the embedding. Other values pass through to litert_torch's own recipes.
Needs a `tensorflow.lite.python.schema_py_generated` shim on PYTHONPATH (litert_torch's lora.py imports it).
"""
from absl import app
from litert_torch.generative.examples.gemma3 import gemma3
from litert_torch.generative.quantize import quant_attrs as qa, quant_recipe, quant_recipe_utils as qu
from litert_torch.generative.utilities import converter
from litert_torch.quantize import quant_config

flags = converter.define_conversion_flags('gemma3-270m', default_mask_as_input=True, default_transpose_kv_cache=True)
_orig = converter.get_quant_recipe_from_flag


def recipe(quantize, model_config):
  if quantize == 'mixed4':
    return quant_config.QuantConfig(generative_recipe=quant_recipe.GenerativeQuantRecipe(
        default=qu.create_layer_quant_dynamic(qa.Dtype.INT4, qa.Granularity.BLOCKWISE_32),
        embedding=qu.create_layer_quant_dynamic(qa.Dtype.INT8, qa.Granularity.CHANNELWISE),
        _model_config=model_config))
  return _orig(quantize, model_config)


converter.get_quant_recipe_from_flag = recipe
converter.create_quantize_suffix = lambda q: q if q == 'mixed4' else {'none': 'f32', 'dynamic_int8': 'q8'}.get(q, q)


def main(_):
  converter.build_and_convert_to_tflite_from_flags(gemma3.build_model_270m)


if __name__ == '__main__':
  app.run(main)
