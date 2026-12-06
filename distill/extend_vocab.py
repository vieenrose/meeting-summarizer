"""Extend K2-Horizon's byte-level BPE with zh-TW merges, then grow the model's embeddings to match.

BPE continuation: tokenize a zh-TW sample with the current tokenizer (pre-tokens holding CJK only), then
repeatedly merge the most frequent adjacent pair, appending each merge after the existing ones. Old merges
all rank first and never involve a new token, so text keeps its old tokenization except where a new merge
applies; HF tokenizers, llama.cpp and LiteRT-LM all apply merges by rank, so they agree.

New rows: input embedding and lm_head row = mean of the rows of the old pieces; a first, embeddings-only
stage of continued pretraining then aligns them.
    python3 distill/extend_vocab.py --base runs/base/k2-llama --out runs/base/k2-zhtw-ext --merges 5000
"""
import argparse, collections, glob, heapq, json, os, random, re, shutil
import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--merges", type=int, default=5000)
ap.add_argument("--src", default=os.path.expanduser("~/data_cpt"))
ap.add_argument("--chars", type=float, default=60e6, help="sample size (ASR all, rest split wiki/c4)")
ap.add_argument("--min-count", type=int, default=200)
a = ap.parse_args()

from tokenizers import Tokenizer
CJK = re.compile(r"[一-鿿]")
tk = Tokenizer.from_file(f"{a.base}/tokenizer.json")
spec = json.load(open(f"{a.base}/tokenizer.json"))
vocab, merges = spec["model"]["vocab"], spec["model"]["merges"]


def sample():
    held = set()
    for s in ["data/split_rt_heldout38.json", "data/split_ali20.json", "data/split_rt_quick12.json"]:
        held |= set(json.load(open(s))["heldout"])
    for f in sorted(glob.glob("data/v2/transcripts/*.txt") + glob.glob("data/transcripts/*.txt")):
        if os.path.basename(f)[:-4] not in held:
            t = re.sub(r"^\[\d+:\d+(:\d+)?\] S\d+: ", "", open(f).read(), flags=re.M)
            yield t
            yield t                                              # the domain counts double
    import sys
    sys.argv = ["x", "--tok", a.base, "--out", "/dev/null"]
    src = open("distill/cpt_prep.py").read().split("def asr_texts")[0]   # reuse texts() and the C4 filter
    g = {"__name__": "prep"}
    exec(src, g)
    for kind in ("wiki", "c4"):
        n = 0
        for t in g["texts"](kind):
            yield t
            n += len(t)
            if n > a.chars / 2.5:
                break


words = collections.Counter()
pre = tk.pre_tokenizer
nchar = 0
for t in sample():
    nchar += len(t)
    for w, _ in pre.pre_tokenize_str(tk.normalizer.normalize_str(t)):
        words[w] += 1
print(f"sample {nchar / 1e6:.1f}M chars, {len(words)} distinct pre-tokens", flush=True)

# initial segmentation of every CJK-bearing pre-token with the current tokenizer
segs, freq = [], []
inv = {i: s for s, i in vocab.items()}
for w, c in words.items():
    if not CJK.search(tk.decoder.decode([w])):
        continue
    ids = tk.model.tokenize(w)
    segs.append([x.value for x in ids])
    freq.append(c)
print(f"{len(segs)} CJK pre-tokens", flush=True)

pairs = collections.Counter()
where = collections.defaultdict(set)
for k, s in enumerate(segs):
    for p in zip(s, s[1:]):
        pairs[p] += freq[k]
        where[p].add(k)

new = []
heap = [(-c, p) for p, c in pairs.items()]
heapq.heapify(heap)
while len(new) < a.merges and heap:
    c, p = heapq.heappop(heap)
    if -c != pairs.get(p, 0) or -c <= 0:
        if pairs.get(p, 0) > 0:
            heapq.heappush(heap, (-pairs[p], p))
        continue
    if -c < a.min_count:
        break
    m = p[0] + p[1]
    if m in vocab:                       # already a token (reachable by another path): skip, keep counts
        pairs[p] = 0
        continue
    new.append(p)
    vocab[m] = len(vocab) + 256           # placeholder, renumbered below
    touched = collections.Counter()
    for k in list(where[p]):
        s, f = segs[k], freq[k]
        for q in zip(s, s[1:]):
            pairs[q] -= f
        out, i = [], 0
        while i < len(s):
            if i + 1 < len(s) and (s[i], s[i + 1]) == p:
                out.append(m); i += 2
            else:
                out.append(s[i]); i += 1
        segs[k] = out
        for q in zip(out, out[1:]):
            pairs[q] += f
            where[q].add(k)
            touched[q] += 1
    pairs[p] = 0
    for q in touched:
        if pairs[q] > 0:
            heapq.heappush(heap, (-pairs[q], q))
print(f"learned {len(new)} merges; last count {-c}", flush=True)

# renumber: new ids after the special tokens, padded to a multiple of 64
first = max(t["id"] for t in spec["added_tokens"]) + 1
for s in [x[0] + x[1] for x in new]:
    del vocab[s]
for j, (l, r) in enumerate(new):
    vocab[l + r] = first + j
spec["model"]["merges"] = merges + [[l, r] for l, r in new]
for t in spec["added_tokens"]:      # else tokenizers re-ids the specials after the (now larger) model vocab
    vocab.setdefault(t["content"], t["id"])
os.makedirs(a.out, exist_ok=True)
json.dump(spec, open(f"{a.out}/tokenizer.json", "w"), ensure_ascii=False)
total = first + len(new)
padded = (total + 63) // 64 * 64
print("vocab", total, "padded", padded, "examples:",
      [tk.decoder.decode([l + r]) for l, r in new[:10]], [tk.decoder.decode([l + r]) for l, r in new[-10:]], flush=True)

# model: grow embeddings
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
for f in os.listdir(a.base):
    if f.endswith((".json", ".jinja", ".txt")) and f != "tokenizer.json":
        shutil.copy(f"{a.base}/{f}", a.out)
model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32)
old = Tokenizer.from_file(f"{a.base}/tokenizer.json")
E, H = model.get_input_embeddings().weight.data, model.get_output_embeddings().weight.data
n_old = E.shape[0]
model.resize_token_embeddings(padded, mean_resizing=False)
E2, H2 = model.get_input_embeddings().weight.data, model.get_output_embeddings().weight.data
E2[n_old:] = E[-1]                       # padding rows: copies of the never-predicted pad token
H2[n_old:] = H[-1]
for j, (l, r) in enumerate(new):
    piece_ids = [x.id for x in old.model.tokenize(l + r)]          # the old pieces of the new token
    E2[first + j] = E[piece_ids].mean(0)
    H2[first + j] = H[piece_ids].mean(0)
model.config.vocab_size = padded
model.save_pretrained(a.out)
t = AutoTokenizer.from_pretrained(a.out)
print("reload ok", len(t), flush=True)
