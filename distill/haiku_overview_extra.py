"""Add a longer overview target (deployed overview_prompt(sub, N), e.g. 1000) to haiku_list_targets.py outputs.
With --guide, the editor's key points are appended to Haiku's request (not stored); the rule stays: only what the
list says. Stored under "overview<N>": {"prompt", "target", "sub"}; build_dense_sft.py turns it into a row."""
import argparse
import glob
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from distill.haiku_list_targets import haiku  # noqa: E402
from eval.conversion_prompts import overview_prompt, trim_to_sentence  # noqa: E402

GUIDE = ("\n\n參考（只給你看）：一位編輯為整集節目寫的摘要重點如下，請模仿它的取材與輕重；但只能寫上面重點裡有的內容，"
         "重點裡沒有的（股票代號、人名、數字）一律不要寫。\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", required=True)
    ap.add_argument("--chars", type=int, default=1000)
    ap.add_argument("--guide", default="")
    ap.add_argument("--cwd", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    from distill.ms_gold import key_points
    files = [f for d in a.targets for f in sorted(glob.glob(f"{d}/*.json"))]
    key = f"overview{a.chars}"

    def one(f):
        r = json.load(open(f, encoding="utf-8"))
        if key in r:
            return 0
        sid = os.path.basename(f)[:-5]
        md = os.path.join(a.guide, sid + ".md") if a.guide else ""
        guide = GUIDE + "\n".join(key_points(open(md, encoding="utf-8").read())) if md and os.path.exists(md) else ""
        sub = r["overview"]["sub"]
        op = overview_prompt(sub, a.chars)
        ov, c = haiku(a.cwd, op + guide)
        ov = trim_to_sentence(re.sub(r"\s+", "", ov)[:int(a.chars * 1.2)])
        r[key] = {"prompt": op, "target": ov, "sub": sub}
        json.dump(r, open(f, "w", encoding="utf-8"), ensure_ascii=False)
        return c
    costs = list(ThreadPoolExecutor(a.workers).map(one, files))
    print(f"{len(files)} files, {sum(1 for c in costs if c)} new, haiku ${sum(costs):.2f}")


if __name__ == "__main__":
    main()
