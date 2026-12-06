import json, sys, time, urllib.request
sys.path.insert(0, "/home/luigi/.cache/v8_exp1a/harness")
from eval_askengine_tflite import eval_rag_suite
from build_askengine_rl_data import SYS_EN, SYS_ZH
URL = "http://127.0.0.1:8872"
for _ in range(120):
    try:
        urllib.request.urlopen(f"{URL}/v1/models", timeout=3).read(); break
    except Exception:
        time.sleep(5)
else:
    raise SystemExit("server not ready")
probe11 = json.load(open("/home/luigi/.cache/v8_exp1a/harness/g1f1sp_title_rag_check.json", encoding="utf-8"))["check_b"]
dev20 = json.load(open("/home/luigi/.cache/v8_exp1a/harness/dev_rag_20.json", encoding="utf-8"))
res_11 = eval_rag_suite(URL, probe11, SYS_ZH, SYS_EN, "BF16_B11")
res_20 = eval_rag_suite(URL, dev20, SYS_ZH, SYS_EN, "BF16_B20")
json.dump({"check_b_11": res_11, "check_b_20": res_20}, open("/home/luigi/.cache/v8_exp1a/bf16_day4e_check.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("DONE")
