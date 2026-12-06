#!/usr/bin/env bash
# bolt_lt_export.sh MODEL_DIR OUT.litertlm : Bolt/Gemma-4-E4B HF dir -> int4 block-32 .litertlm, 4k cache, CPU signatures
set -euo pipefail
B=/media/big-disk-2/bolt; R=$(cd "$(dirname "$0")/.." && pwd)
S=$B/tfstub/tensorflow/lite/python; mkdir -p $S     # litert-torch imports tensorflow's schema module; alias ai_edge_litert's
: > $B/tfstub/tensorflow/__init__.py; : > $B/tfstub/tensorflow/lite/__init__.py; : > $S/__init__.py
echo "from ai_edge_litert.schema_py_generated import *  # noqa" > $S/schema_py_generated.py
work=$B/tmp/ltwork_$(basename "${2%.litertlm}"); rm -rf "$work"; mkdir -p "$work"
export PYTHONHASHSEED=0 TMPDIR=$B/tmp RESOURCE_CONSTANT_NUMEL_THRESHOLD=30000000 PYTHONPATH=$B/tfstub CUDA_VISIBLE_DEVICES=""
$B/venv-lt/bin/python $R/distill/export_lt_int4.py --model="$1" --output_dir="$work" --task=text_generation \
  --prefill_lengths=128,512,1024 --cache_length=4096 --externalize_embedder=True \
  --export_vision_encoder=False --export_audio_encoder=False --bundle_litert_lm=True --use_rope_composite=True \
  --experimental_lightweight_conversion=True --quantization_recipe=$R/distill/recipe_int4_b32_emb4cw.json
mv "$work/model.litertlm" "$2"; rm -rf "$work"; ls -l "$2"
