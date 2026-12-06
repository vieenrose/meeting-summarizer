"""Clean the teacher top-k of distill/opd_teacher.py before KD: Gemma-4-31B opens every reply with an (empty)
thinking channel the student never uses, so special tokens other than <turn|> are removed from the teacher's top-k.
Where they held most of the mass (the first reply token), the target becomes the student's own token (neutral CE)
instead of a renormalized tail.
Writes <in>.clean.kd.pt (same rows file, same positions).
"""
import json
import os
import sys

import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from distill.sft_mobile_qat import encode  # noqa: E402


def main():
    tok = AutoTokenizer.from_pretrained("unsloth/gemma-4-E2B-it-qat-mobile")
    keep = tok.convert_tokens_to_ids("<turn|>")
    spec = {i for t, i in tok.get_vocab().items() if t.startswith("<") and t.endswith(">") and "|" in t} | set(tok.all_special_ids)
    spec.discard(keep)
    spec = torch.tensor(sorted(spec))
    for f in sys.argv[1:]:
        kd = torch.load(f)
        rows = [json.loads(l) for l in open(kd["rows"], encoding="utf-8")]
        assert len(rows) == len(kd["items"])
        n = onehot = masked = 0
        for r, it in zip(rows, kd["items"]):
            ids, labels = encode(tok, r)
            pos = (labels[1:] != -100).nonzero().squeeze(-1)
            assert torch.equal(pos, it["pos"].long())
            lp = it["lp"].float()
            bad = torch.isin(it["ids"].long(), spec)
            mass = (lp.exp() * bad).sum(-1)
            lp[bad] = -1e4
            masked += int(bad.any(-1).sum())
            for j in (mass > 0.5).nonzero().squeeze(-1).tolist():
                stu = int(ids[pos[j] + 1])
                it["ids"][j] = stu
                lp[j] = -1e4
                lp[j, 0] = 0.0
                onehot += 1
            it["lp"] = lp.to(torch.float16)
            n += len(pos)
        out = f.replace(".kd.pt", ".clean.kd.pt")
        torch.save(kd, out)
        print(f"{out}: {n} positions, {masked} with special ids masked, {onehot} -> student token")


if __name__ == "__main__":
    main()
