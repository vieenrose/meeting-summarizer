import shutil, time, pathlib, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
BASE = "/media/big-disk-2/bolt/bf16"            # read-only base
ADAPTER = "/home/luigi/.cache/v8_day4e/stage4e_ckpts/ckpt_end/policy"
OUT = pathlib.Path("/home/luigi/.cache/v8_exp1a/merged_bf16")
t0 = time.time()
free = shutil.disk_usage("/").free / 2**30
assert free >= 62, f"root guard: {free:.1f} GB"
tok = AutoTokenizer.from_pretrained(BASE)
base = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map="cpu")
m = PeftModel.from_pretrained(base, ADAPTER).merge_and_unload()
bad = [k for k, v in m.state_dict().items() if torch.is_floating_point(v) and not torch.isfinite(v).all()]
assert not bad, bad[:5]
OUT.mkdir(parents=True, exist_ok=True)
m.save_pretrained(str(OUT), safe_serialization=True); tok.save_pretrained(str(OUT))
print("merged OK in", round(time.time()-t0,1), "s; free / now", round(shutil.disk_usage("/").free/2**30,1), "GB", flush=True)
