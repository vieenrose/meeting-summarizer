"""Continued-pretraining corpus for K2-Horizon zh-TW-ization: tokenize a mix into uint16 shards (uint32 when the vocab exceeds 65536; the extension of the name says which).

Mix (tokens): zh-TW Wikipedia, filtered zh-TW C4, our ASR transcripts minus every eval session (x2),
English fineweb-edu replay. Documents are joined with <|endoftext|>; the trainer packs fixed blocks.
    python3 distill/cpt_prep.py --tok runs/base/k2-llama --out ~/data_cpt/bin
"""
import argparse, glob, json, os, re, random
from multiprocessing import Pool
import numpy as np
import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("--tok", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--src", default=os.path.expanduser("~/data_cpt"))
ap.add_argument("--wiki", type=float, default=150e6)
ap.add_argument("--c4", type=float, default=180e6)
ap.add_argument("--en", type=float, default=60e6)
ap.add_argument("--asr-repeat", type=int, default=2)
a = ap.parse_args()
_nv = max(json.load(open(f"{a.tok}/config.json"))["vocab_size"], 0)
DT, EXT = (np.uint32, "u32") if _nv > 65536 else (np.uint16, "bin")

CJK = re.compile(r"[一-鿿]")
BAD = re.compile(r"av|AV|成人|色情|情色|做愛|作愛|性愛|裸|約炮|援交|賭|博彩|娛樂城|百家樂|借款|貸款|代辦|偷拍|激情|老虎機|彩票|六合彩|台灣妹|自拍|免費看|下載|威而鋼|壯陽")


SKIP_HOST = re.compile(r"\.(cn|hk|mo|xyz|io|top|cc)$|eastday|wenweipo|mingpao|stheadline|sina\.com$|163\.com|sohu|qq\.com|zkiz")


def c4_ok(t, url=""):
    host = re.sub(r"^https?://([^/:]+).*", r"\1", url or "")
    if len(t) < 300 or BAD.search(t) or SKIP_HOST.search(host):
        return False
    cjk = CJK.findall(t)
    if cjk and t.count("的") / len(cjk) < 0.012:       # word salad (SEO spam) lacks function words
        return False
    if len(t) < 300 or BAD.search(t):
        return False
    if len(CJK.findall(t)) / len(t) < 0.6:
        return False
    if t.count("，") + t.count("。") < len(t) / 80:      # running prose, not link lists
        return False
    lines = [l for l in t.split("\n") if l.strip()]
    return len(set(lines)) / len(lines) > 0.8


def texts(kind):
    if kind == "wiki":
        fs = sorted(glob.glob(f"{a.src}/wiki-zhtw/*.parquet"))
    elif kind == "c4":
        fs = sorted(glob.glob(f"{a.src}/c4-zhtw/data/*.parquet"))
    else:
        fs = sorted(glob.glob(f"{a.src}/fwedu/**/*.parquet", recursive=True))
    random.Random(0).shuffle(fs)
    for f in fs:
        p = pq.ParquetFile(f)
        for g in range(p.num_row_groups):
            cols = ["text", "url"] if kind == "c4" else ["text"]
            for r in p.read_row_group(g, columns=cols).to_pylist():
                t = r["text"]
                if not t:
                    continue
                if kind == "c4" and not c4_ok(t, r["url"]):
                    continue
                if kind == "wiki" and len(t) < 200:
                    continue
                yield t


def asr_texts():
    held = set()
    for s in ["data/split_rt_heldout38.json", "data/split_ali20.json", "data/split_rt_quick12.json"]:
        held |= set(json.load(open(s))["heldout"])
    n = 0
    for f in sorted(glob.glob("data/v2/transcripts/*.txt") + glob.glob("data/transcripts/*.txt")):
        sid = os.path.basename(f)[:-4]
        if sid in held:
            continue
        n += 1
        yield re.sub(r"^\[\d+:\d+(:\d+)?\] ", "", open(f).read(), flags=re.M)   # drop timestamps, keep speaker tags
    print("asr sessions", n, "held out", len(held))


def init():
    global tok
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok)


def enc(batch):
    return [np.array(ids + [1], dtype=DT) for ids in tok(batch, add_special_tokens=False)["input_ids"]]


def dump(name, it, budget, repeat=1):
    os.makedirs(a.out, exist_ok=True)
    out, n, docs = [], 0, 0

    def batches():
        b = []
        for t in it:
            b.append(t)
            if len(b) == 256:
                yield b; b = []
        if b:
            yield b
    with Pool(24, initializer=init) as pool:
        for arrs in pool.imap(enc, batches(), chunksize=1):
            out += arrs; n += sum(len(x) for x in arrs); docs += len(arrs)
            if budget and n >= budget:
                pool.terminate(); break
    arr = np.concatenate(out * repeat)
    arr.tofile(f"{a.out}/{name}.{EXT}")
    print(f"{name}: docs {docs} tokens {len(arr)/1e6:.1f}M (x{repeat})", flush=True)


dump("asr", asr_texts(), 0, a.asr_repeat)
dump("wiki", texts("wiki"), a.wiki)
dump("c4", texts("c4"), a.c4)
dump("en", texts("en"), a.en)
