"""Claude Haiku (low effort) as the reading agent, with the episode's human key points as a hidden guide.

Reproduces the deployed reading protocol exactly (eval/realtime_agent.py run_session, harness v5, 1500-token windows,
journal compacted to 1200 tokens at each restart, ctx 4096, no quote check), but every reading turn is answered by
Haiku through `claude -p`. The system prompt is SYSTEM_V5 plus, for moneyshow, the editor's key points of this very
episode with the rule: note first what the editor kept, never anything the excerpt does not say. The trace has the
same shape as a teacher run, so distill/build_agent_sft.py turns it into reading rows whose prompts hold no guide.

Held-out sessions are refused (distill/haiku_list_targets.heldout).
"""
import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import eval.realtime_agent as ra  # noqa: E402
from distill.haiku_list_targets import haiku, heldout  # noqa: E402
from distill.ms_gold import key_points  # noqa: E402
from eval.journal_agent import as_prose  # noqa: E402

GUIDE = ("\n\n參考（只給你看，不要抄進筆記）：一位編輯為整集節目寫的重點如下。逐字稿片段裡有明說、而且屬於這些重點的內容優先記；"
         "片段裡沒有明說的內容（包括這份參考裡的股票代號、人名、數字）一律不要寫。\n")


class HaikuSession(ra.Session):
    def __init__(self, count, cwd, system):
        super().__init__("http://none", "haiku", 0, count)
        self.cwd, self.system = cwd, system
        self.cost = 0.0

    def chat(self, content, max_tokens=ra.OUTPUT_TOKENS, keep=True, stop_next=False, temperature=None):
        msgs = self.msgs + [{"role": "user", "content": content}]
        body = "\n\n".join(("【助理】\n" if m["role"] == "assistant" else "【使用者】\n") + m["content"]
                           for m in msgs if m["role"] != "system")
        prompt = body + "\n\n【助理】\n"
        out, c = haiku(self.cwd, prompt, system=self.system)
        self.cost += c
        out = out.strip()
        if stop_next:
            m = re.search(r"(?m)^NEXT\s*$", out)
            out = (out[:m.start()].rstrip() + "\nNEXT").lstrip() if m else out + "\nNEXT"
        pp, tg = self.count(json.dumps(msgs, ensure_ascii=False)), self.count(out)
        self.calls += 1
        self.prefill += pp
        self.decode += tg
        self.ctx_used = pp + tg
        self.max_ctx = max(self.max_ctx, self.ctx_used)
        if keep:
            self.msgs = msgs + [{"role": "assistant", "content": out}]
        return out, pp, tg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="data/split_moneyshow.json")
    ap.add_argument("--split-key", default="train")
    ap.add_argument("--transcripts", default="data/moneyshow/transcripts")
    ap.add_argument("--guide", default="data/moneyshow/targets")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cwd", required=True)
    ap.add_argument("--window-tokens", type=int, default=1500)
    ap.add_argument("--restart-journal-tokens", type=int, default=1200)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--read-max-tokens", type=int, default=400)
    ap.add_argument("--notes-per-window", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--oracle", action="store_true", help="read held-out sessions (ceiling measurement only; --out must "
                    "contain 'oracle' and distill/build_agent_sft.py refuses these sessions anyway)")
    a = ap.parse_args()
    bad = heldout()
    if a.oracle:
        assert "oracle" in a.out, a.out
        sids = json.load(open(a.split))[a.split_key]
    else:
        sids = [s for s in json.load(open(a.split))[a.split_key] if s not in bad]
        assert not set(sids) & bad
    if a.limit:
        sids = sids[:a.limit]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.6-35B-A3B-FP8")
    count = lambda t: len(tok.encode(t, add_special_tokens=False))  # noqa: E731
    ra.WINDOW_TOKENS = a.window_tokens
    os.makedirs(a.out, exist_ok=True)

    def one(sid):
        p = os.path.join(a.out, sid + ".json")
        if os.path.exists(p):
            return f"skip {sid}"
        md = os.path.join(a.guide, sid + ".md")
        guide = GUIDE + "\n".join(key_points(open(md, encoding="utf-8").read())) if os.path.exists(md) else ""
        s = HaikuSession(count, a.cwd, ra.notes_cap(ra.SYSTEM_V5, a.notes_per_window) + guide)
        s.quote, s.max_actions = False, a.notes_per_window + 1
        s.restart_budget, s.read_max_tokens, s.ctx = a.restart_journal_tokens, a.read_max_tokens, a.ctx
        text = open(os.path.join(a.transcripts, sid + ".txt"), encoding="utf-8").read()
        journal, minutes, trace, timing = ra.run_session(s, text, check=False, overview_mode="none", number_section=True)
        notes = [{k: e[k] for k in ("id", "window", "ts", "text", "tag", "quote") if k in e} for e in journal if not e.get("dropped")]
        rec = {"notes": notes, "minutes": minutes, "prose": as_prose(minutes), "trace": trace, "timing": timing,
               "calls": s.calls, "restarts": s.restarts, "prefill_tokens": s.prefill, "decode_tokens": s.decode,
               "max_ctx": s.max_ctx, "dropped": sum(1 for e in journal if e.get("dropped")),
               "fixed": sum(1 for e in journal if e.get("fixed")), "revisions": sum(1 for e in journal if e.get("revised")),
               "teacher": "claude-haiku-low+guide", "notes_per_window": a.notes_per_window, "guided": bool(guide), "cost_usd": round(s.cost, 4)}
        json.dump(rec, open(p, "w", encoding="utf-8"), ensure_ascii=False)
        return (f"{sid}: {len(notes)} notes ({rec['dropped']} dropped), {s.calls} calls, {s.restarts} restarts, "
                f"{timing['protocol']}, ${s.cost:.3f}")

    with ThreadPoolExecutor(a.workers) as ex:
        for line in ex.map(one, sids):
            print(line, flush=True)


if __name__ == "__main__":
    main()
