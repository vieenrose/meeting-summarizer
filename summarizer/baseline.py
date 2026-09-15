"""Map-reduce baseline over the same windows the agent reads.

Each window is summarised in isolation (no running notes, no lookback, no corrections), then one
reduce call writes the final points. It uses the agent's note grammar and final-write step so the
only difference measured is the agent's carried context.
"""
from typing import Callable, Dict, List

from summarizer.agent import SYSTEM_PROMPT, AgentConfig, Note, ReadingAgent, make_windows, parse_turn
from summarizer.ingest import parse_line


class MapReduceBaseline(ReadingAgent):
    def __init__(self, chat: Callable[[List[Dict[str, str]]], str],
                 count_tokens: Callable[[str], int], config: AgentConfig = AgentConfig()):
        super().__init__(chat, count_tokens, config)

    def run(self, transcript: str) -> Dict:
        lines = [parse_line(l) for l in transcript.splitlines() if l.strip()]
        windows = make_windows(lines, self.cfg.window_tokens, self.count_tokens)
        notes: List[Note] = []
        log: List[Dict] = []
        for k, window in enumerate(windows, 1):
            block = "\n".join(l.render() for l in window)
            user = self._window_prompt(k, len(windows), [], block,
                                       allow_nothing_new=sum(len(l.text) for l in window)
                                       < self.cfg.nothing_new_min_chars, with_notes=False)
            messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
            reply = self.chat(messages)
            turn = parse_turn(reply)
            turn.lookback, turn.corrections = None, []
            self._accept(turn, k, list(window), notes, lines)
            log.append({"window": k, "messages": messages, "reply": reply, "rejected": turn.rejected})
        summary, summary_log = self._write(lines, notes, len(windows))
        log.extend(summary_log)
        return {
            "mode": "mapreduce",
            "windows": len(windows),
            "notes": [n.__dict__ for n in notes],
            "lookbacks": 0,
            "windows_without_notes": [k for k in range(1, len(windows) + 1)
                                      if not any(n.window == k for n in notes)],
            "summary": summary,
            "log": log,
        }
