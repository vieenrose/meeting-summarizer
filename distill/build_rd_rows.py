"""2026-11-10 issue #1: SFT rows for PROMPT_PROSE_RD from the filtered RD targets (runs/student/PREFIX-TAG-c2, built by
scripts/spark_rd_targets.sh / spark_ivod_quarters.sh). Prompt = PROMPT_PROSE_RD with rd_len of the full transcript, answer = target.
Held-out eval sessions are refused. Usage: build_rd_rows.py --prefix rdt2 --out data/spark_rd_rows.jsonl"""
import argparse, json, os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from distill.lfm3_sft import heldout_sessions  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--prefix", default="rdt2"); ap.add_argument("--suffix", default="-c2"); ap.add_argument("--out", required=True)
ap.add_argument("--specs", nargs="+", default=["moneyshow:data/moneyshow/transcripts", "ivod:data/v2/transcripts", "alimeeting:data/alimeeting/transcripts", "aishell4:data/aishell4/transcripts"])
a = ap.parse_args(); root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
src = open(f"{root}/eval/onepass_summary.py", encoding="utf-8").read()
P = re.search(r'PROMPT_PROSE_RD = """(.*?)"""', src, re.S).group(1)
ns = {"re": re}; exec(re.search(r"(def rd_len\(tx\):.*?\n    return [^\n]*\n)", src, re.S).group(1), ns); rd_len = ns["rd_len"]
held = heldout_sessions(root); n = {}; skip = 0
with open(a.out, "w", encoding="utf-8") as f:
    for spec in a.specs:
        tag, tr = spec.split(":"); d = f"runs/student/{a.prefix}-{tag}{a.suffix}"
        for fn in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            sid = fn[:-5]
            if sid in held:
                skip += 1; continue
            tx = open(f"{tr}/{sid}.txt", encoding="utf-8").read(); y = json.load(open(f"{d}/{fn}", encoding="utf-8"))["prose"].strip()
            f.write(json.dumps({"session": sid, "messages": [{"role": "user", "content": P.format(tx=tx, len=rd_len(tx))}, {"role": "assistant", "content": y}], "loss_turns": [1]}, ensure_ascii=False) + "\n")
            n[tag] = n.get(tag, 0) + 1
print(n, "held-out skipped", skip)
