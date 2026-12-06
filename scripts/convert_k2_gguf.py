"""convert_hf_to_gguf for K2-Horizon in Llama form (runs/base/k2-llama): its pre-tokenizer is Llama 3's
with \\p{M} and ZWJ/ZWNJ joined to letters, unknown to llama.cpp; map it to llama-bpe (identical on
zh/en text; tokenization is checked against HF in scripts/k2_tok_check.py)."""
import os, sys
sys.path.insert(0, os.path.expanduser("~/llama.cpp"))
sys.argv[0] = os.path.expanduser("~/llama.cpp/convert_hf_to_gguf.py")
import conversion.base as base
_orig = base.TextModel.get_vocab_base_pre
def pre(self, tokenizer):
    try:
        return _orig(self, tokenizer)
    except NotImplementedError:
        return "llama-bpe"
base.TextModel.get_vocab_base_pre = pre
import runpy
runpy.run_path(sys.argv[0], run_name="__main__")
