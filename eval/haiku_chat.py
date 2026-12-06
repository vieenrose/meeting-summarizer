"""Haiku (low effort, claude CLI) as a drop-in for summarizer.pipeline.ChatClient (2026-10-27: OpenCode Go quota is low,
so the compression teacher and judges use Haiku). Pass --*-url haiku to any script that builds its client with client()."""
import json, subprocess, sys, os, time, fcntl

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from summarizer.pipeline import ChatClient  # noqa: E402

CWD = os.path.expanduser("~/.cache/ms-tools/haiku_cwd")
CMD = ["claude", "-p", "--model", "haiku", "--effort", "low", "--tools", "", "--mcp-config", "empty_mcp.json",
       "--strict-mcp-config", "--disable-slash-commands", "--setting-sources", "", "--no-session-persistence",
       "--system-prompt", "你是精確的繁體中文會議紀錄助理，嚴格依指示輸出。", "--output-format", "json"]


LIMITS = os.path.expanduser("~/.claude/.usage-guard-limits.json")
SPEND = os.path.expanduser("~/.cache/ms-tools/sonnet_spend.log")   # "<unix ts> <usd>" per Sonnet call, all processes
PTS_PER_USD = 3.5   # weekly-quota points per dollar, measured 2026-10-14 (memory haiku-cli-helper)


def sonnet_allowed():
    """User 2026-10-28: Sonnet low while weekly usage < 90 % before the 21:00 Taipei reset, < 50 % after it. The usage-guard
    file only refreshes while a session renders its status line, so add the Sonnet spend logged since its capture."""
    try:
        d = json.load(open(LIMITS)); cap, used, reset = d["capturedAt"], d["sevenDay"]["usedPct"], d["sevenDay"]["resetsAt"]
    except (OSError, ValueError, KeyError):
        return False
    now = time.time()
    spent = 0.0
    if os.path.exists(SPEND):
        for l in open(SPEND):
            t, c = l.split(); spent += float(c) if float(t) > max(cap, reset if now > reset else 0) else 0
    if now > reset:   # file captured before the reset: usage restarted from ~0
        used = 0 if cap < reset else used
        return used + spent * PTS_PER_USD < 50
    return used + spent * PTS_PER_USD < 90


class HaikuChat:
    cost = 0.0
    model = "haiku"

    def __call__(self, messages):
        prompt = "\n\n".join(m["content"] for m in messages)
        sonnet = self.model == "sonnet" and sonnet_allowed()
        cmd = [x if x != "haiku" else ("sonnet" if sonnet else "haiku") for x in CMD]
        for _ in range(3):
            try:
                r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=CWD, timeout=300)
                j = json.loads(r.stdout)
                if not j.get("is_error") and j.get("result"):
                    HaikuChat.cost += j.get("total_cost_usd", 0)
                    if sonnet:
                        with open(SPEND, "a") as f:
                            fcntl.flock(f, fcntl.LOCK_EX); f.write(f"{time.time():.0f} {j.get('total_cost_usd', 0):.5f}\n")
                    return j["result"].strip()
            except (subprocess.TimeoutExpired, json.JSONDecodeError):
                pass
        return ""


class SonnetChat(HaikuChat):   # falls back to Haiku once the quota rule above says stop
    model = "sonnet"


def client(url, model, max_tokens=800):
    return HaikuChat() if url == "haiku" else SonnetChat() if url == "sonnet" else ChatClient(url, model, max_tokens=max_tokens)
