"""Merge an LFM3 peft LoRA into the bf16 base and save an HF dir (with the remote code + tokenizer) for convert_hf_to_gguf."""
import shutil, sys, glob, os, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base, lora, out = sys.argv[1:4]
if "spark" in base.lower():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    import distill.memeff_attn as ME
    ME.fix_spark_class(base)
m = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, trust_remote_code=True)
m = PeftModel.from_pretrained(m, lora).merge_and_unload()
m.save_pretrained(out, safe_serialization=True)
AutoTokenizer.from_pretrained(base, trust_remote_code=True).save_pretrained(out)
for f in glob.glob(f"{base}/*.py") + [f"{base}/chat_template.jinja", f"{base}/config.json", f"{base}/generation_config.json"]:
    shutil.copy(f, out)
print("merged", out)
