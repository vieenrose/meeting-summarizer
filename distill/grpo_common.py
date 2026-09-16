"""Data and reward shared by the GRPO trainers.

Kept apart from the trainer scripts because each trainer patches TRL for its own environment on
import -- grpo_synth.py hides vLLM from TRL 0.24 -- and those patches must not leak into the other.
"""
import json
import os

from distill.rewards import score_summary
from summarizer.ingest import parse_line


def build(rows_path, split_path, gold_dir, transcripts):
    heldout = set(json.load(open(split_path))["heldout"])
    out = []
    for line in open(rows_path, encoding="utf-8"):
        r = json.loads(line)
        if r["kind"] != "synthesis" or r["session"] in heldout:
            continue
        out.append({"prompt": r["messages"][:-1], "session": r["session"]})
    return out


def make_reward(gold_dir, transcripts):
    cache = {}

    def load(sid):
        if sid not in cache:
            lines = [parse_line(l) for l in open(os.path.join(transcripts, sid + ".txt"),
                                                  encoding="utf-8").read().splitlines() if l.strip()]
            gold = json.load(open(os.path.join(gold_dir, sid + ".json"), encoding="utf-8"))["summary"]
            cache[sid] = (lines, gold)
        return cache[sid]

    def summary_reward(completions, session, **_):
        scores = []
        for comp, sid in zip(completions, session):
            text = comp[0]["content"] if isinstance(comp, list) else comp
            lines, gold = load(sid)
            value, detail = score_summary(text, lines, gold, detail=True)
            scores.append(float(value))
            if os.environ.get("REWARD_DEBUG"):
                print("REWARD_DEBUG", sid, round(value, 3), detail.get("reason"), repr(text[:160]), flush=True)
        return scores

    return summary_reward


def build_notes(rows_path, split_path):
    """One prompt per training-session window, with the teacher's notes for that window."""
    heldout = set(json.load(open(split_path))["heldout"])
    out = []
    for line in open(rows_path, encoding="utf-8"):
        r = json.loads(line)
        if r["kind"] != "notes" or r["session"] in heldout:
            continue
        out.append({"prompt": r["messages"][:-1], "gold_notes": r["messages"][-1]["content"],
                    "window_prompt": r["messages"][1]["content"]})
    return out


def make_notes_reward():
    from distill.rewards import score_notes

    def notes_reward(completions, gold_notes, window_prompt, **_):
        scores = []
        for comp, gold, prompt in zip(completions, gold_notes, window_prompt):
            text = comp[0]["content"] if isinstance(comp, list) else comp
            value, detail = score_notes(text, prompt, gold, detail=True)
            scores.append(float(value))
            if os.environ.get("REWARD_DEBUG"):
                print("REWARD_DEBUG notes", round(value, 3), detail.get("reason"), repr(text[:120]), flush=True)
        return scores

    return notes_reward
