"""Re-run only litert-torch export_hf's packaging step on a kept work dir (quantized .tflite + metadata .pb + tokenizer),
as core/litert_lm_builder.package_model does. Usage: pack_lt_export.py WORK_DIR OUT.litertlm"""
import os, sys

import litert_lm_builder as lb

w, out = sys.argv[1], sys.argv[2]
b = lb.LitertLmFileBuilder()
b.add_system_metadata(lb.Metadata(key="Authors", value="ODML", dtype=lb.DType.STRING))
b.add_llm_metadata(os.path.join(w, "llm_metadata.pb"))
b.add_executor_metadata(os.path.join(w, "executor_metadata.pb"))
b.add_hf_tokenizer(os.path.join(w, "tokenizer.json"))
T = lb.TfLiteModelType
for f, t in (("model_quantized.tflite", T.PREFILL_DECODE), ("embedder_quantized.tflite", T.EMBEDDER),
             ("per_layer_embedder_quantized.tflite", T.PER_LAYER_EMBEDDER)):
    b.add_tflite_model(os.path.join(w, f), t)
with open(out, "wb") as fo:
    b.build(fo)
print("wrote", out, os.path.getsize(out))
