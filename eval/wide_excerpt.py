"""2026-11-16 wide judge excerpt (round 5, docs/v5-round5-plan.md §1): the cited window of eval/judge_prose_tx.py plus the
transcript windows (+-30 s) retrieved for the sentence and for each of its clauses. The RD grammar allows ONE citation per
sentence, so a sentence merging two facts minutes apart is "unsupported" with the cited window alone although both facts are in
the transcript. span = (t0, t1): retrieval restricted to that time range (member meeting of a packed transcript)."""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judge_prose_tx as J  # noqa: E402


def cited_times(sentence, lines):
    out = []
    for group in J.CITE.findall(sentence):
        for ts in group.split(","):
            i = J.resolve_citation(ts.strip(), lines)
            if i is not None:
                out.append(lines[i].start_s)
    return out


def wide(sentence, lines, k=2, span=None, cap=12000):
    keep = set()
    for t in cited_times(sentence, lines):
        keep |= {j for j, l in enumerate(lines) if t - J.SPAN_BEFORE <= l.start_s <= t + J.SPAN_AFTER}
    body = re.sub(J.CITE, "", sentence)
    inside = (lambda l: span[0] - 5 <= l.start_s <= span[1] + 5) if span else (lambda l: True)
    big = [J.bigrams(l.render()) if inside(l) else set() for l in lines]
    for cl in [body] + [c for c in re.split(r"[，；、：]", body) if len(c.strip()) >= 4]:
        sb = J.bigrams(cl)
        if not sb:
            continue
        for sc, i in sorted(((len(sb & b) / (1 + len(b) ** 0.5), i) for i, b in enumerate(big)), reverse=True)[:k]:
            if sc > 0:
                t0, t1 = lines[i].start_s - J.SPAN_BEFORE, lines[i].start_s + J.SPAN_BEFORE
                keep |= {j for j, l in enumerate(lines) if t0 <= l.start_s <= t1}
    out, prev = [], None
    for j in sorted(keep):
        if prev is not None and j != prev + 1:
            out.append("……")
        out.append(lines[j].render()); prev = j
    return "\n".join(out)[:cap]
