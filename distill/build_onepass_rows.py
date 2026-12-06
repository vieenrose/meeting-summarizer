"""2026-11-02 LFM3 one-pass SFT rows: user = onepass_summary.py PROMPT_500 + transcript, assistant = Gemma-4-31B
~500-token list target (runs/teacher/g31-1p500-train-*). Output rows {"session","messages","loss_turns"} for lfm3_sft.py."""
import json, os, re, sys
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
src = open(os.path.join(root, "eval/onepass_summary.py"), encoding="utf-8").read()
PROMPT = re.search(r'PROMPT_500 = """(.*?)"""', src, re.S).group(1)
out = open(sys.argv[1], "w", encoding="utf-8"); n = skip = 0
for tag, tr in [("ms", "data/moneyshow/transcripts"), ("ali", "data/alimeeting/transcripts"), ("ivod", "data/v2/transcripts")]:
    d = os.path.join(root, f"runs/teacher/g31-1p500-train-{tag}")
    for f in sorted(os.listdir(d)):
        sid = f[:-5]; prose = json.load(open(os.path.join(d, f)))["prose"].strip()
        if not prose.startswith("重點清單") or len(re.findall(r"^\[\d+:\d\d", prose, re.M)) < 5:
            skip += 1; continue
        tx = open(os.path.join(root, tr, sid + ".txt"), encoding="utf-8").read()
        out.write(json.dumps({"session": sid, "messages": [{"role": "user", "content": PROMPT.format(tx=tx)},
                  {"role": "assistant", "content": prose}], "loss_turns": [1]}, ensure_ascii=False) + "\n"); n += 1
print("rows", n, "skipped (bad shape)", skip)
