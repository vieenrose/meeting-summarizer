"""GRPO for the E4B mobile reading agent, rewarded by the evaluation's own judge.

The policy (Google's mobile E4B + a QAT LoRA) and the judge (Gemma-4-31B, vLLM TP2) do not fit on the
two GPUs together, so a round alternates them (scripts/grpo_e4b.sh):

    rollout   policy: G samples per window prompt          (2 GPUs, one shard each)
    score     judge : verdict of every note + coverage      (vLLM on :8700)
    train     policy: clipped policy gradient on the round  (2 GPUs, data parallel)

Reward of one reply to one transcript window (design: docs/grpo_reward.md):

    R = coverage                      share of the window's verified reference notes the reply states
      - 0.5 * contradicted notes      the eval judge's verdict, excerpt around the note's own citation
      - 0.2 * unsupported notes
      + 0.05 * supported notes        (distinct ones; keeps a window without reference from rewarding silence)
    R = -1 for a malformed reply (a line that is not NOTE/NEXT, more than 5 notes)

A note citing a time that is not a line of its window counts as contradicted. Advantages are
group-centred (R - mean of the 8 samples of the same prompt, no std division) so that the signal is
the difference between samples that saw the same window: the same coverage with one wrong binding
less is what gets pushed up.
"""
import argparse
import json
import math
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

NOTE_LINE = re.compile(r"^NOTE\s+\[(\d+:\d{2}(?::\d{2})?)\]\s*(?:\(([\w-]+)\)\s*)?(.+)$")

COVER = """你是會議紀錄評審。以下是同一段會議逐字稿的參考筆記（已查核為正確），以及一份待評筆記。

## 參考筆記
{gold}

## 待評筆記
{cand}

對每一則參考筆記，判斷待評筆記是否陳述了它的主要內容（可以分散在幾則筆記中，措辭可以不同），且關鍵事實（數字、對象、誰主張什麼、建議或決議、保留或通過）一致。只是提到同一主題但事實不同或含糊，不算。
只輸出 JSON：{{"covered": [被涵蓋的參考筆記編號]}}"""


def sentence_of(ts, text):
    return text.rstrip("。") + f" [{ts}]。"


def secs(ts):
    p = [int(x) for x in ts.split(":")]
    return p[0] * 3600 + p[1] * 60 + p[2] if len(p) == 3 else p[0] * 60 + p[1]


def parse_reply(text):
    """[(ts, tag, text)] and whether the reply follows the protocol."""
    notes, ok, seen_next = [], True, False
    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        if line == "NEXT":
            seen_next = True
            continue
        m = NOTE_LINE.match(line)
        if not m or seen_next:
            ok = False
            continue
        notes.append((m.group(1), m.group(2) or "-", m.group(3).strip()))
    return notes, ok and len(notes) <= 5           # the harness tolerates a missing NEXT


# ---------------------------------------------------------------- prompts

def cmd_prompts(a):
    import eval.realtime_agent as ra
    from summarizer.ingest import parse_line
    from transformers import AutoTokenizer
    ra.WINDOW_TOKENS = a.window_tokens
    wtok = AutoTokenizer.from_pretrained("Qwen/Qwen3.6-35B-A3B-FP8")
    wcount = lambda t: len(wtok.encode(t, add_special_tokens=False))  # noqa: E731
    excl = set()
    for f in a.exclude.split(","):
        for v in json.load(open(f)).values():
            if isinstance(v, list):
                excl.update(v)
    verdict = {(r["id"], r["sentence"]): r["verdict"] for r in json.load(open(a.judged, encoding="utf-8"))["rows"]}
    out, stats = [], {"sessions": 0, "windows": 0, "no_gold": 0}
    for f in sorted(os.listdir(a.teacher)):
        sid = f[:-5]
        if not f.endswith(".json") or not sid.startswith("ivod") or sid in excl:
            continue
        tp = os.path.join(a.transcripts, sid + ".txt")
        if not os.path.exists(tp):
            continue
        rec = json.load(open(os.path.join(a.teacher, f), encoding="utf-8"))
        lines = [parse_line(l) for l in open(tp, encoding="utf-8").read().splitlines() if l.strip()]
        wins = ra.windows_of(lines, wcount)
        notes = [n for n in rec["notes"] if not n.get("dropped")]
        for n in notes:
            n["v"] = verdict.get((sid, sentence_of(n["ts"], n["text"])), "?")
            n["s"] = secs(n["ts"])
        stats["sessions"] += 1
        s = ra.Session("http://unused", "x", 0, wcount)
        s.system, s.restart_budget = ra.SYSTEM_V5, a.journal_tokens
        for k, win in enumerate(wins, 1):
            t0, t1 = win[0].start_s, win[-1].start_s
            journal = [dict(n, tag=n["tag"] or "-") for n in notes if n["s"] < t0 and n["v"] == "supported"]
            gold = [n for n in notes if t0 <= n["s"] <= t1 and n["v"] == "supported"]
            s.restart(journal)
            block = "\n".join(l.render() for l in win)
            stats["windows"] += 1
            stats["no_gold"] += not gold
            out.append({"session": sid, "window": k, "t0": t0, "t1": t1,
                        "prompt": s.msgs + [{"role": "user", "content": f"## 逐字稿片段 {k}\n{block}"}],
                        "gold": [f"[{n['ts']}] {n['text']}" for n in gold],
                        "ts": sorted({l.start_s for l in win})})
    random.Random(0).shuffle(out)
    with open(a.out, "w", encoding="utf-8") as fo:
        for r in out:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(stats)


# ---------------------------------------------------------------- policy helpers

def load_policy(base, lora, dense=False):
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from distill.sft_mobile_qat import QATLoRA, wrap
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16).cuda()
    wrapped = wrap(model, 16, 32)
    QATLoRA.weight_fq = False                 # the LoRA stages before GPTQ are trained with float deltas
    if lora:
        set_lora(wrapped, load_file(lora))
    return tok, model, wrapped


def set_lora(wrapped, lo):
    import torch
    with torch.no_grad():
        for n, q in wrapped.items():
            a_, b_ = lo[n + ".lora_A"], lo[n + ".lora_B"]
            if a_.shape != q.lora_A.shape:     # a soup has a higher rank: rebuild the parameters
                q.lora_A = torch.nn.Parameter(a_.to(q.lora_A.device).clone())
                q.lora_B = torch.nn.Parameter(b_.to(q.lora_B.device).clone())
                q.scaling = float(lo.get("__scaling__", torch.tensor(q.scaling)))
            else:
                q.lora_A.copy_(a_)
                q.lora_B.copy_(b_)


class Dense:
    """Generation speed: the merged float weight of every wrapped layer, built once per rollout
    (the QAT forward unpacks the int2/int4 weights at every decoding step)."""

    def __init__(self, wrapped):
        import torch
        import torch.nn.functional as F
        from distill.sft_mobile_qat import srq_ste
        self.saved = {}
        for n, q in wrapped.items():
            with torch.no_grad():
                s = q.base.weight_scale.to(torch.bfloat16)
                w = (q.int_weights().to(torch.bfloat16) + (q.scaling * q.lora_B.to(torch.bfloat16) @ q.lora_A.to(torch.bfloat16)) / s) * s
            b = q.base

            def fwd(x, w=w, b=b):
                x = srq_ste(x, b.input_activation_scale)
                return srq_ste(F.linear(x, w.to(x.dtype), b.bias), b.output_activation_scale)
            self.saved[n] = q.forward
            q.forward = fwd
        self.wrapped = wrapped

    def close(self):
        for n, q in self.wrapped.items():
            q.forward = self.saved[n]
        import torch
        torch.cuda.empty_cache()


def cmd_rollout(a):
    import torch
    rows = [json.loads(l) for l in open(a.prompts, encoding="utf-8")]
    rows = rows[a.offset:a.offset + a.n][a.shard::a.shards]
    tok, model, wrapped = load_policy(a.base, a.lora)
    model.eval()
    d = Dense(wrapped)
    torch.manual_seed(a.seed + a.shard)
    out = open(a.out, "w", encoding="utf-8")
    for i, r in enumerate(rows):
        ids = tok.apply_chat_template(r["prompt"], add_generation_prompt=True, return_tensors="pt",
                                      return_dict=True)["input_ids"].cuda()
        with torch.no_grad():
            g = model.generate(ids.repeat(a.group, 1), max_new_tokens=a.max_new, do_sample=True,
                               temperature=a.temperature, top_p=1.0, top_k=0)
        texts = []
        for row in g[:, ids.shape[1]:].tolist():
            if 106 in row:
                row = row[:row.index(106)]
            texts.append(tok.decode(row, skip_special_tokens=True))
        out.write(json.dumps({**{k: r[k] for k in ("session", "window", "t0", "t1", "gold", "ts", "prompt")},
                              "samples": texts}, ensure_ascii=False) + "\n")
        out.flush()
        if i % 8 == 0:
            print(f"shard {a.shard} {i + 1}/{len(rows)}", flush=True)
    d.close()


# ---------------------------------------------------------------- score

def cmd_score(a):
    from eval.judge_prose_tx import PROMPT as JUDGE, excerpt
    from summarizer.ingest import parse_line
    from summarizer.pipeline import ChatClient
    chat = ChatClient(a.judge_url, "judge", max_tokens=400)
    rows = [json.loads(l) for f in a.rollouts.split(",") for l in open(f, encoding="utf-8")]
    lines_of = {}

    def lines(sid):
        if sid not in lines_of:
            lines_of[sid] = [parse_line(l) for l in open(os.path.join(a.transcripts, sid + ".txt"),
                                                          encoding="utf-8").read().splitlines() if l.strip()]
        return lines_of[sid]

    def ask(prompt, key):
        for _ in range(3):
            found = re.findall(r"\{[^{}]*\"" + key + r"\"[^{}]*\}", chat([{"role": "user", "content": prompt}]))
            try:
                return json.loads(found[-1])[key]
            except (IndexError, json.JSONDecodeError, KeyError):
                pass
        return None

    def verdict(sid, ts, text, wts):
        if secs(ts) not in wts:
            return "contradicted"              # cites a time that is not a line of its window
        sent = sentence_of(ts, text)
        ex = excerpt(sent, lines(sid))
        if ex is None:
            return "contradicted"
        return ask(JUDGE.format(excerpt=ex, sentence=sent), "verdict") or "unparsed"

    def one(job):
        r, k = job
        text = r["samples"][k]
        notes, ok = parse_reply(text)
        if not ok:
            return {"reward": -1.0, "format": False}
        wts = set(r["ts"])
        vs = [verdict(r["session"], ts, t, wts) for ts, _, t in notes]
        cov = None
        if r["gold"]:
            if notes:
                c = ask(COVER.format(gold="\n".join(f"{i + 1}. {g}" for i, g in enumerate(r["gold"])),
                                     cand="\n".join(f"[{ts}] {t}" for ts, _, t in notes)), "covered")
                c = {int(x) for x in (c or []) if str(x).isdigit() and 1 <= int(x) <= len(r["gold"])}
                cov = len(c) / len(r["gold"])
            else:
                cov = 0.0
        distinct = len({t for (ts, _, t), v in zip(notes, vs) if v == "supported"})
        rew = (cov or 0.0) - 0.5 * vs.count("contradicted") - 0.2 * vs.count("unsupported") + 0.05 * distinct
        return {"reward": rew, "format": True, "verdicts": vs, "coverage": cov, "n": len(notes),
                "tags": [g for _, g, _ in notes]}

    jobs = [(r, k) for r in rows for k in range(len(r["samples"]))]
    res = list(ThreadPoolExecutor(a.parallel).map(one, jobs))
    it = iter(res)
    with open(a.out, "w", encoding="utf-8") as fo:
        for r in rows:
            r["scores"] = [next(it) for _ in r["samples"]]
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    vs = [v for s in res for v in s.get("verdicts", [])]
    covs = [s["coverage"] for s in res if s.get("coverage") is not None]
    print(json.dumps({"samples": len(res), "reward": round(sum(s["reward"] for s in res) / len(res), 4),
                      "malformed": round(sum(not s["format"] for s in res) / len(res), 4),
                      "notes_per_reply": round(len(vs) / max(1, sum(s["format"] for s in res)), 3),
                      "contradicted": round(vs.count("contradicted") / max(1, len(vs)), 4),
                      "unsupported": round(vs.count("unsupported") / max(1, len(vs)), 4),
                      "coverage": round(sum(covs) / max(1, len(covs)), 4)}), flush=True)


# ---------------------------------------------------------------- train

def cmd_train(a):
    import torch
    import torch.distributed as dist
    from safetensors.torch import load_file
    from distill.sft_mobile_qat import save
    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    if world > 1:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
    random.seed(a.seed)
    tok, model, wrapped = load_policy(a.base, a.lora)
    ref = load_file(a.ref) if a.kl > 0 else None
    cur = {k: v.clone() for k, v in load_file(a.lora).items()}
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    items = []                                  # (prompt ids, completion ids, advantage)
    for l in open(a.scored, encoding="utf-8"):
        r = json.loads(l)
        rs = [s["reward"] for s in r["scores"]]
        m = sum(rs) / len(rs)
        if max(rs) - min(rs) < 1e-6:
            continue                            # no signal in this group
        p = tok.apply_chat_template(r["prompt"], add_generation_prompt=True, return_dict=True)["input_ids"]
        for text, rew in zip(r["samples"], rs):
            c = tok.encode(text, add_special_tokens=False) + [106]
            items.append((p, c, rew - m))
    random.Random(a.seed).shuffle(items)
    if rank == 0:
        print(f"train items {len(items)} (groups with signal), mean |adv| "
              f"{sum(abs(x[2]) for x in items) / max(1, len(items)):.3f}", flush=True)

    def logps(p, c, grad):
        ids = torch.tensor([p + c], device="cuda")
        pos = torch.arange(len(p) - 1, len(p) + len(c) - 1, device="cuda")
        with torch.set_grad_enabled(grad):
            lg = model(input_ids=ids, logits_to_keep=pos, use_cache=False).logits[0].float()
            return torch.log_softmax(lg, -1).gather(1, torch.tensor(c, device="cuda")[:, None])[:, 0]

    mine = items[rank::world]
    model.eval()                               # old (round-start) and reference log-probs, once
    old, refl = [], []
    with torch.no_grad():
        for p, c, _ in mine:
            old.append(logps(p, c, False).cpu())
        if ref is not None:
            set_lora(wrapped, ref)
            for p, c, _ in mine:
                refl.append(logps(p, c, False).cpu())
            set_lora(wrapped, cur)
    model.train()
    params = [p for q in wrapped.values() for p in (q.lora_A, q.lora_B)]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    n_local = len(mine)
    steps_per_epoch = math.ceil(len(items) / a.batch)
    step = 0
    for ep in range(a.epochs):
        order = list(range(n_local))
        random.Random(a.seed + ep).shuffle(order)
        per_rank = math.ceil(a.batch / world)
        for b in range(steps_per_epoch):
            idx = order[b * per_rank:(b + 1) * per_rank]
            ntok = sum(len(mine[j][1]) for j in idx)
            t = torch.tensor([ntok], device="cuda", dtype=torch.float64)
            if world > 1:
                dist.all_reduce(t)
            denom = max(1.0, t.item())
            stat = torch.zeros(4, device="cuda", dtype=torch.float64)   # loss, clipped, kl, tokens
            for j in idx:
                p, c, adv = mine[j]
                lp = logps(p, c, True)
                ratio = torch.exp(lp - old[j].cuda())
                pg = -torch.min(ratio * adv, torch.clamp(ratio, 1 - a.clip, 1 + a.clip) * adv)
                loss = pg.sum()
                if ref is not None:
                    d = refl[j].cuda() - lp
                    kl = torch.exp(d) - d - 1             # k3 estimator, >= 0
                    loss = loss + a.kl * kl.sum()
                    stat[2] += kl.sum().item()
                (loss / denom).backward()
                stat[0] += loss.item()
                stat[1] += ((ratio - 1).abs() > a.clip).sum().item()
                stat[3] += len(c)
            if world > 1:
                for q in params:
                    if q.grad is None:
                        q.grad = torch.zeros_like(q)
                    dist.all_reduce(q.grad)
                dist.all_reduce(stat)
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if rank == 0:
                tk = max(1.0, stat[3].item())
                print(f"ep {ep} step {step} loss {stat[0].item() / tk:.4f} clipfrac {stat[1].item() / tk:.3f} "
                      f"kl {stat[2].item() / tk:.4f} gnorm {gn.item():.3f}", flush=True)
    if rank == 0:
        save(wrapped, a.out, 16, 32)
    if world > 1:
        dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--teacher", default="runs/teacher/rt-q38-v5")
    p.add_argument("--judged", default="reports/judge_prose_tx_notes-rt-q38-v5-ivod.json")
    p.add_argument("--transcripts", default="data/v2/transcripts")
    p.add_argument("--exclude", default="data/split_rt_quick12.json,data/split_rt_heldout38.json,data/split_rt_dev.json")
    p.add_argument("--window-tokens", type=int, default=1500)
    p.add_argument("--journal-tokens", type=int, default=1200)
    p.add_argument("--out", default="data/train/grpo_e4b_prompts.jsonl")
    p = sub.add_parser("rollout")
    p.add_argument("--base", default="/dev/shm/mobile4-tf")
    p.add_argument("--lora", required=True)
    p.add_argument("--prompts", default="data/train/grpo_e4b_prompts.jsonl")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--max-new", type=int, default=400)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p = sub.add_parser("score")
    p.add_argument("--rollouts", required=True, help="comma-separated")
    p.add_argument("--transcripts", default="data/v2/transcripts")
    p.add_argument("--judge-url", default="http://127.0.0.1:8700/v1")
    p.add_argument("--parallel", type=int, default=32)
    p.add_argument("--out", required=True)
    p = sub.add_parser("train")
    p.add_argument("--base", default="/dev/shm/mobile4-tf")
    p.add_argument("--lora", required=True, help="the policy that produced the rollouts")
    p.add_argument("--ref", required=True, help="KL reference (E4B v1)")
    p.add_argument("--scored", required=True)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--batch", type=int, default=64, help="samples per optimizer step (all ranks)")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--kl", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"prompts": cmd_prompts, "rollout": cmd_rollout, "score": cmd_score, "train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    main()
