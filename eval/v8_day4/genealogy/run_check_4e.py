#!/usr/bin/env python3
import json, sys
sys.path.insert(0, "/media/big-disk-2/bolt/tmp/s12_rag_rl")
from eval_askengine_tflite import eval_check_a, eval_rag_suite
from build_askengine_rl_data import SYS_EN, SYS_ZH
URL = "http://127.0.0.1:8872"
probe11 = json.load(open("/media/big-disk-2/bolt/tmp/s12_qdef_eval/g1f1sp_title_rag_check.json", encoding="utf-8"))["check_b"]
dev20 = json.load(open("/media/big-disk-2/bolt/tmp/s12_rag_rl/data/dev_rag_20.json", encoding="utf-8"))
res_11 = eval_rag_suite(URL, probe11, SYS_ZH, SYS_EN, "CheckB_11_4e")
res_20 = eval_rag_suite(URL, dev20, SYS_ZH, SYS_EN, "CheckB_20_4e")
res_a = eval_check_a(URL)
out = {"check_b_11": res_11, "check_b_20": res_20, "check_a": res_a}
with open("/home/luigi/.cache/v8_day4e/day4e_check_ab.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("Wrote day4e_check_ab.json")
print("B11 ans_exact:", res_11.get("ans_exact_cite_ok"), res_11.get("ans_total"), "abs_ok:", res_11.get("abs_ok"))
print("B20 ans_exact:", res_20.get("ans_exact_cite_ok"), res_20.get("ans_total"), "abs_ok:", res_20.get("abs_ok"))
print("A single_line:", res_a.get("single_line"), "/", res_a.get("total"))
