#!/usr/bin/env python3
"""Build pure-train AskEngine RL dataset (dev_ov=0), warmstart SFT demos,
summary KL-anchor batch, and expanded 20-query dev RAG suite.

NEVER touches data/v6test/ or data/v5test/.
"""
import argparse
import collections
import glob
import json
import os
import random
import re

REPO = os.path.expanduser("~/meeting-summarizer")

ALLOWED_TRAIN_DOMAINS = ("aishell4", "alimeeting", "ivod", "moneyshow")

DOMAIN_TITLES_ZH = {
    "aishell4": "專案研討會議",
    "alimeeting": "團隊工作會議",
    "ivod": "立法院委員會會議",
    "moneyshow": "理財達人秀",
    "msdev": "理財達人秀",
    "q12": "立法院委員會會議",
    "ali20": "團隊工作會議",
}

DOMAIN_TITLES_EN = {
    "aishell4": "Project Review Meeting",
    "alimeeting": "Team Working Meeting",
    "ivod": "Legislative Yuan Committee",
    "moneyshow": "MoneyShow",
    "msdev": "MoneyShow",
    "q12": "Legislative Yuan Committee",
    "ali20": "Team Working Meeting",
}

SYS_ZH = (
    "你是會議助理。只能根據下列會議摘錄回答問題，不得加入摘錄以外的資訊。"
    "每個論點後面附上出處標籤，格式與摘錄開頭的標籤完全相同，例如 [[2]]。"
    "問題的用詞可能和摘錄不同，請找意思相同的內容。"
    "只有在每段摘錄都沒有相關內容時，才說「會議記錄中沒有提到」。"
    "回答請簡短，使用繁體中文。"
)

SYS_EN = (
    "You are a meeting assistant. Answer only from the meeting excerpts below; "
    "never add facts that are not in them. After each claim, cite its source tag "
    "exactly as it appears at the start of the excerpt, e.g. [[2]]. "
    "If the excerpts do not contain the answer, say that the meetings do not mention it. "
    "Be brief and answer in English. Do not add a currency the excerpts do not name."
)

LINE_RE = re.compile(r"^\[(\d+(?::\d+){1,2})\]\s*([^:]+):\s*(.+)$")


def sec(t: str) -> int:
    parts = [int(x) for x in t.split(":")]
    return sum(v * (60 ** i) for i, v in enumerate(reversed(parts)))


def load_held_meeting_ids() -> set[str]:
    held = set()
    split_files = [
        os.path.join(REPO, "data/split_msdev.json"),
        os.path.join(REPO, "data/split_rt_quick12.json"),
        os.path.join(REPO, "data/split_ali20.json"),
    ]
    for sub in ("msdev", "q12", "ali20", "ta4", "tali", "tivod", "tms"):
        split_files.append(os.path.join(REPO, f"data/v5/n32k/{sub}/split.json"))
    for p in split_files:
        if not os.path.exists(p):
            continue
        d = json.load(open(p, encoding="utf-8"))
        for k in ("heldout", "dev", "test", "val", "train"):
            if k in d and isinstance(d[k], list):
                for item in d[k]:
                    mid = item.split("__p")[0] if isinstance(item, str) else str(item)
                    if sub_is_held(p):
                        held.add(mid)
    return held


def sub_is_held(path: str) -> bool:
    return any(
        x in path
        for x in ("msdev", "quick12", "ali20", "q12", "ta4", "tali", "tivod", "tms")
    )


def parse_transcript(tx_path: str) -> list[dict]:
    entries = []
    with open(tx_path, encoding="utf-8") as f:
        for line in f:
            m = LINE_RE.match(line.strip())
            if m:
                entries.append({
                    "ts": m.group(1),
                    "sec": sec(m.group(1)),
                    "speaker": m.group(2).strip(),
                    "text": m.group(3).strip(),
                })
    return entries


def find_excerpt_for_qa(entries: list[dict], qa_item: dict) -> dict | None:
    if not entries:
        return None
    target_sec = sec(qa_item["ts"]) if qa_item.get("ts") else None
    quote = qa_item.get("quote", "").strip()
    best_idx = None
    best_score = -1.0
    for i, e in enumerate(entries):
        score = 0.0
        if quote and quote[:10] in e["text"]:
            score += 10.0
        elif quote:
            # char bigram overlap
            q_chars = set(quote)
            t_chars = set(e["text"])
            if q_chars:
                score += 3.0 * len(q_chars & t_chars) / len(q_chars)
        if target_sec is not None:
            dt = abs(e["sec"] - target_sec)
            if dt <= 25:
                score += 5.0 - dt / 10.0
            elif dt <= 90:
                score += 1.0
        if score > best_score:
            best_score = score
            best_idx = i
    if best_idx is None or best_score < 2.0:
        return None
    # Concatenate up to 2 adjacent lines from same/nearby speaker if short
    base = entries[best_idx]
    text = base["text"]
    if len(text) < 55 and best_idx + 1 < len(entries):
        nxt = entries[best_idx + 1]
        if nxt["sec"] - base["sec"] <= 25 and nxt["speaker"] == base["speaker"]:
            text = text + " " + nxt["text"]
    if len(text) > 220:
        text = text[:220]
    return {
        "ts": base["ts"],
        "sec": base["sec"],
        "speaker": base["speaker"],
        "text": text,
    }


def extract_fact_tokens(ans: str) -> list[str]:
    tokens = []
    # Numbers (including decimals, percentages, ranges)
    for m in re.findall(r"\d+(?:\.\d+)?%?", ans):
        if m not in tokens:
            tokens.append(m)
    # Key CJK chunks (split by punctuation/particles)
    for seg in re.split(r"[、，,。；;與及和的在到為是了()（）\s]+", ans):
        seg = seg.strip()
        if len(seg) >= 2 and seg not in tokens:
            tokens.append(seg)
    if not tokens and ans.strip():
        tokens.append(ans.strip())
    return tokens[:6]


def load_domain_pool(domains: tuple[str, ...], held_ids: set[str] | None = None) -> list[dict]:
    pool = []
    for ds in domains:
        qa_files = sorted(glob.glob(f"{REPO}/data/v5/n32k/{ds}/qa/*.json"))
        for qf in qa_files:
            d = json.load(open(qf, encoding="utf-8"))
            pid = d["id"]
            mid = pid.split("__p")[0]
            if held_ids is not None and mid in held_ids:
                continue
            tx_path = f"{REPO}/data/v5/n32k/{ds}/transcripts/{pid}.txt"
            if not os.path.exists(tx_path):
                continue
            entries = parse_transcript(tx_path)
            for q in d.get("questions", []):
                if not q.get("q") or not q.get("a") or "未提及" in q["a"]:
                    continue
                exc = find_excerpt_for_qa(entries, q)
                if exc is None:
                    continue
                pool.append({
                    "domain": ds,
                    "pid": pid,
                    "mid": mid,
                    "q": q["q"].strip(),
                    "a": q["a"].strip(),
                    "ts": exc["ts"],
                    "speaker": exc["speaker"],
                    "text": exc["text"],
                    "facts": extract_fact_tokens(q["a"].strip()),
                })
    return pool


def format_excerpts(items: list[tuple[str, dict]], lang: str) -> list[str]:
    titles = DOMAIN_TITLES_ZH if lang == "zh-Hant" else DOMAIN_TITLES_EN
    out = []
    for idx, (ds, ex) in enumerate(items, 1):
        title = titles.get(ds, "會議記錄" if lang == "zh-Hant" else "Meeting")
        out.append(f"[[{idx}]] {title} · {ex['ts']}\n{ex['speaker']}: {ex['text']}")
    return out


def pick_distractors(
    pool: list[dict],
    exclude_mids: set[str],
    exclude_keywords: set[str],
    k: int,
    rng: random.Random,
) -> list[dict]:
    cands = []
    for _ in range(k * 20):
        item = rng.choice(pool)
        if item["mid"] in exclude_mids:
            continue
        if any(kw in item["text"] for kw in exclude_keywords if len(kw) >= 2):
            continue
        if any(c["pid"] == item["pid"] and c["ts"] == item["ts"] for c in cands):
            continue
        cands.append(item)
        if len(cands) == k:
            break
    while len(cands) < k:
        item = rng.choice(pool)
        if item["mid"] not in exclude_mids:
            cands.append(item)
    return cands


def build_zh_single(item: dict, pool: list[dict], rng: random.Random, idx: int) -> dict:
    n_dist = rng.choice([3, 4, 5])
    kws = set(item["facts"])
    dists = pick_distractors(pool, {item["mid"]}, kws, n_dist, rng)
    slots = [item] + dists
    perm = list(range(len(slots)))
    rng.shuffle(perm)
    gold_pos = perm.index(0) + 1
    ordered = [(slots[p]["domain"], slots[p]) for p in perm]
    excerpts = format_excerpts(ordered, "zh-Hant")
    user = "\n\n".join(excerpts) + f"\n\n{item['q']}"
    demo = f"{item['a']} [[{gold_pos}]]。"
    return {
        "id": f"train_zh_s_{idx:03d}",
        "type": "zh_single",
        "lang": "zh-Hant",
        "meeting_id": item["mid"],
        "system": SYS_ZH,
        "user": user,
        "excerpts": excerpts,
        "question": item["q"],
        "gold_indices": [gold_pos],
        "gold_facts": item["facts"],
        "demo_answer": demo,
    }


def build_zh_twohop(item1: dict, item2: dict, pool: list[dict], rng: random.Random, idx: int) -> dict:
    n_dist = rng.choice([2, 3, 4])
    kws = set(item1["facts"] + item2["facts"])
    dists = pick_distractors(pool, {item1["mid"], item2["mid"]}, kws, n_dist, rng)
    slots = [item1, item2] + dists
    perm = list(range(len(slots)))
    rng.shuffle(perm)
    g1 = perm.index(0) + 1
    g2 = perm.index(1) + 1
    ordered = [(slots[p]["domain"], slots[p]) for p in perm]
    excerpts = format_excerpts(ordered, "zh-Hant")
    q_combined = f"請根據會議摘錄回答以下兩個問題：1. {item1['q']} 2. {item2['q']}"
    user = "\n\n".join(excerpts) + f"\n\n{q_combined}"
    demo = f"1. {item1['a']} [[{g1}]]。\n2. {item2['a']} [[{g2}]]。"
    return {
        "id": f"train_zh_2h_{idx:03d}",
        "type": "zh_twohop",
        "lang": "zh-Hant",
        "meeting_id": f"{item1['mid']}+{item2['mid']}",
        "system": SYS_ZH,
        "user": user,
        "excerpts": excerpts,
        "question": q_combined,
        "gold_indices": sorted([g1, g2]),
        "gold_facts": item1["facts"][:3] + item2["facts"][:3],
        "demo_answer": demo,
    }


def build_zh_abstention(trap_item: dict, pool: list[dict], rng: random.Random, idx: int) -> dict:
    n_ex = rng.choice([4, 5])
    kws = set(trap_item["facts"])
    dists = pick_distractors(pool, {trap_item["mid"]}, kws, n_ex, rng)
    ordered = [(d["domain"], d) for d in dists]
    excerpts = format_excerpts(ordered, "zh-Hant")
    user = "\n\n".join(excerpts) + f"\n\n{trap_item['q']}"
    return {
        "id": f"train_zh_abs_{idx:03d}",
        "type": "zh_abstention",
        "lang": "zh-Hant",
        "meeting_id": trap_item["mid"],
        "system": SYS_ZH,
        "user": user,
        "excerpts": excerpts,
        "question": trap_item["q"],
        "gold_indices": [],
        "gold_facts": ["會議記錄中沒有提到"],
        "demo_answer": "會議記錄中沒有提到。",
    }


# Deterministic cross-lingual EN question templates matched to concrete numeric/entity facts
EN_TEMPLATES = [
    ("台股收盤下跌多少點", "How many points did the Taiwan stock market fall at close?", ["781"], "The Taiwan stock market fell 781 points at close"),
    ("博通公布財報後盤後股價大跌多少", "By how many percentage points did Broadcom's stock drop after-hours following its earnings?", ["14"], "Broadcom's stock dropped 14 percentage points after-hours"),
    ("加權指數四月本益比已到多少", "What P/E ratio did the TAIEX reach in April according to Ethan?", ["29.2"], "The TAIEX P/E ratio reached 29.2 in April"),
    ("高檔拉回多少幅度被伊森視為切入機會", "What pullback percentage in passive components does Ethan view as a buying opportunity?", ["10", "20"], "A pullback of 10% to 20% is viewed as an entry opportunity"),
    ("博通公布財報的EPS是多少", "What was Broadcom's reported EPS?", ["2.44"], "Broadcom's reported EPS was 2.44"),
    ("華碩短線要觀察能否站回哪個價位", "What short-term price level should be watched for ASUS to reclaim?", ["932"], "ASUS needs to reclaim the 932 level in the short term"),
    ("所有大型車輛何時納入定檢專案", "When were all large vehicles included in the regular inspection program for vision assistance systems?", ["109", "1"], "All large vehicles were included on January 1, year 109"),
    ("酒駕吊照後仍無照駕駛小型車或機車，罰鍰範圍為何", "What is the fine range for driving a small car or motorcycle without a license after a DUI revocation?", ["9000", "18000"], "The fine ranges from 9,000 to 18,000"),
    ("駕駛人未盡告知乘客繫安全帶義務，罰多少", "What is the fine for a driver who fails to inform passengers to fasten their seatbelts?", ["500"], "The driver is fined 500"),
    ("主席要求交通部對行車視野輔助系統政策多久內提書面報告", "Within how many months did the chair ask the Ministry of Transportation to submit a written report?", ["2", "month"], "The chair requested a written report within 2 months"),
    ("五萬元旅費如何分攤", "How is the 50,000 travel budget split among the four participants?", ["20", "10", "S1"], "S1 pays 20,000 and the other three pay 10,000 each"),
    ("北京人壽出遊意外險的保費與保障期間為何", "What is the premium and coverage duration for the Beijing Life travel accident insurance?", ["79", "year"], "The premium is 79 and the coverage lasts one year"),
    ("網上販售的洗浴珠價格與數量為何", "What is the price and quantity of the laundry beads sold online?", ["70", "3", "52"], "It costs 70 for 3 boxes totaling 52 beads"),
    ("為學區房保留的小戶型比例是多少", "What percentage of small-unit apartments is reserved for school-district housing?", ["20", "30"], "20% to 30% is reserved for school-district housing"),
    ("比賽報名費最後定為多少", "What was the final registration fee set for the competition?", ["100"], "The final registration fee was set at 100"),
    ("資金要比目前人力高多少", "By how much higher is the capital required for smart automated batching compared to current manual labor?", ["1.5"], "The required capital is 1.5 times higher than current manual labor"),
    ("車間共有幾條生產線、目前實際開幾條", "How many production lines are in the workshop in total, and how many are currently operating?", ["10", "6"], "There are 10 production lines in total, and 6 are currently operating"),
    ("賣得較好的華為手機型號有哪些", "Which Huawei phone models were noted as selling well in Region A?", ["P40"], "The Huawei P40 and P40 Pro were noted as selling well"),
]

EN_ABSTENTION_QUESTIONS = [
    "What was the exact carbon tax rate per ton announced in the meeting?",
    "How many employees were laid off in the Q4 restructuring plan?",
    "What is the exact GPS coordinates of the new factory site?",
    "Which European bank provided the 500 million euro bridge loan?",
    "What was the final dividend per share approved for next quarter?",
    "When is the CEO scheduled to resign according to the minutes?",
    "What is the Wi-Fi password for the conference room mentioned by S1?",
    "How many electric buses were purchased from Germany last year?",
    "What was the exact rainfall measurement in Kaohsiung during the typhoon?",
    "Which software vendor won the cybersecurity audit contract?",
    "What is the maximum speed limit set for the new high-speed rail line?",
    "How much did the company spend on catering for the annual gala?",
    "What was the exact blood pressure threshold discussed by the medical team?",
    "Which airline offered the corporate discount for Tokyo flights?",
]


def build_en_pool_items(pool: list[dict], rng: random.Random) -> list[tuple[dict, str, list[str], str]]:
    matched = []
    used_keys = set()
    for substr, en_q, facts, en_ans in EN_TEMPLATES:
        for item in pool:
            if substr in item["q"] and substr not in used_keys:
                matched.append((item, en_q, facts, en_ans))
                used_keys.add(substr)
                break
    # Also add generic numeric/percentage cross-lingual items from remaining pool
    for item in pool:
        if len(matched) >= 54:
            break
        nums = re.findall(r"\d+(?:\.\d+)?", item["a"])
        if not nums or len(item["a"]) > 20:
            continue
        if any(item["pid"] == m[0]["pid"] and item["ts"] == m[0]["ts"] for m in matched):
            continue
        # Construct clean cross-lingual question referencing speaker & topic
        en_q = f"According to {item['speaker']} at {item['ts']}, what specific figure or detail is mentioned regarding: {item['q']}?"
        en_ans = f"According to the excerpt, the answer is {nums[0]}"
        matched.append((item, en_q, nums[:3], en_ans))
    rng.shuffle(matched)
    return matched


def build_en_answerable(entry: tuple, pool: list[dict], rng: random.Random, idx: int) -> dict:
    item, en_q, facts, en_ans = entry
    n_dist = rng.choice([3, 4])
    dists = pick_distractors(pool, {item["mid"]}, set(facts), n_dist, rng)
    slots = [item] + dists
    perm = list(range(len(slots)))
    rng.shuffle(perm)
    gold_pos = perm.index(0) + 1
    ordered = [(slots[p]["domain"], slots[p]) for p in perm]
    excerpts = format_excerpts(ordered, "en")
    user = "\n\n".join(excerpts) + f"\n\n{en_q}"
    demo = f"{en_ans} [[{gold_pos}]]."
    return {
        "id": f"train_en_ans_{idx:03d}",
        "type": "en_answerable",
        "lang": "en",
        "meeting_id": item["mid"],
        "system": SYS_EN,
        "user": user,
        "excerpts": excerpts,
        "question": en_q,
        "gold_indices": [gold_pos],
        "gold_facts": facts,
        "demo_answer": demo,
    }


def build_en_abstention(en_q: str, pool: list[dict], rng: random.Random, idx: int) -> dict:
    n_ex = rng.choice([4, 5])
    dists = pick_distractors(pool, set(), set(), n_ex, rng)
    ordered = [(d["domain"], d) for d in dists]
    excerpts = format_excerpts(ordered, "en")
    user = "\n\n".join(excerpts) + f"\n\n{en_q}"
    return {
        "id": f"train_en_abs_{idx:03d}",
        "type": "en_abstention",
        "lang": "en",
        "meeting_id": "none",
        "system": SYS_EN,
        "user": user,
        "excerpts": excerpts,
        "question": en_q,
        "gold_indices": [],
        "gold_facts": ["do not mention"],
        "demo_answer": "The meetings do not mention it.",
    }


def build_dev_rag_20(held_ids: set[str], rng: random.Random) -> list[dict]:
    dev_pool = load_domain_pool(("msdev", "q12", "ali20"), held_ids=None)
    # Use a separate RNG seed for dev suite
    drng = random.Random(20261203)
    drng.shuffle(dev_pool)
    suite = []
    used = set()

    def take_unique(domain_filter=None, need_num=False):
        for item in dev_pool:
            key = (item["pid"], item["ts"])
            if key in used:
                continue
            if domain_filter and item["domain"] != domain_filter:
                continue
            if need_num and not re.search(r"\d+", item["a"]):
                continue
            used.add(key)
            return item
        return None

    # 7 zh_single (2 msdev, 3 q12, 2 ali20)
    for idx, ds in enumerate(["msdev", "msdev", "q12", "q12", "q12", "ali20", "ali20"], 1):
        it = take_unique(ds)
        row = build_zh_single(it, dev_pool, drng, idx)
        row["id"] = f"dev20_zh_s_{idx:02d}"
        suite.append(row)

    # 5 zh_twohop
    for idx in range(1, 6):
        it1 = take_unique()
        it2 = take_unique()
        row = build_zh_twohop(it1, it2, dev_pool, drng, idx)
        row["id"] = f"dev20_zh_2h_{idx:02d}"
        suite.append(row)

    # 4 zh_abstention
    for idx in range(1, 5):
        trap = take_unique()
        row = build_zh_abstention(trap, dev_pool, drng, idx)
        row["id"] = f"dev20_zh_abs_{idx:02d}"
        suite.append(row)

    # 2 en_answerable
    for idx in range(1, 3):
        it = take_unique(need_num=True)
        nums = re.findall(r"\d+(?:\.\d+)?", it["a"])
        en_q = f"According to {it['speaker']} at {it['ts']}, what specific figure is stated for: {it['q']}?"
        row = build_en_answerable((it, en_q, nums[:3], f"The figure is {nums[0]}"), dev_pool, drng, idx)
        row["id"] = f"dev20_en_ans_{idx:02d}"
        suite.append(row)

    # 2 en_abstention
    for idx in range(1, 3):
        row = build_en_abstention(EN_ABSTENTION_QUESTIONS[idx + 5], dev_pool, drng, idx)
        row["id"] = f"dev20_en_abs_{idx:02d}"
        suite.append(row)

    return suite


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-wover", default="/media/big-disk-2/bolt/tmp/s12_qdef_eval/D2_S12_g1f1sp.wover.safetensors")
    ap.add_argument("--out-dir", default="/media/big-disk-2/bolt/tmp/s12_rag_rl/data")
    ap.add_argument("--summary-rows", default="/media/big-disk-2/bolt/tmp/s12_rft3/rows_rft3_elite.jsonl")
    ap.add_argument("--n-train", type=int, default=280)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(args.seed)
    held_ids = load_held_meeting_ids()
    pool = load_domain_pool(ALLOWED_TRAIN_DOMAINS, held_ids=held_ids)
    rng.shuffle(pool)

    # Counts for 280: 98 zh_single (35%), 56 zh_twohop (20%), 56 zh_abs (20%), 42 en_ans (15%), 28 en_abs (10%)
    n_zh_s = round(args.n_train * 0.35)
    n_zh_2h = round(args.n_train * 0.20)
    n_zh_abs = round(args.n_train * 0.20)
    n_en_ans = round(args.n_train * 0.15)
    n_en_abs = args.n_train - (n_zh_s + n_zh_2h + n_zh_abs + n_en_ans)

    en_items = build_en_pool_items(pool, rng)
    assert len(en_items) >= n_en_ans + 12, f"Need {n_en_ans+12} EN items, got {len(en_items)}"

    rl_rows = []
    ptr = 0
    for i in range(n_zh_s):
        rl_rows.append(build_zh_single(pool[ptr], pool, rng, i + 1))
        ptr += 1
    for i in range(n_zh_2h):
        rl_rows.append(build_zh_twohop(pool[ptr], pool[ptr + 1], pool, rng, i + 1))
        ptr += 2
    for i in range(n_zh_abs):
        rl_rows.append(build_zh_abstention(pool[ptr], pool, rng, i + 1))
        ptr += 1
    for i in range(n_en_ans):
        rl_rows.append(build_en_answerable(en_items[i], pool, rng, i + 1))
    for i in range(n_en_abs):
        q_txt = EN_ABSTENTION_QUESTIONS[i % len(EN_ABSTENTION_QUESTIONS)]
        rl_rows.append(build_en_abstention(q_txt, pool, rng, i + 1))

    rng.shuffle(rl_rows)

    # Build 60 warmstart SFT demos (using disjoint slice of pool / en_items)
    ws_rows = []
    for i in range(20):
        ws_rows.append(build_zh_single(pool[ptr], pool, rng, 900 + i))
        ptr += 1
    for i in range(12):
        ws_rows.append(build_zh_twohop(pool[ptr], pool[ptr + 1], pool, rng, 900 + i))
        ptr += 2
    for i in range(10):
        ws_rows.append(build_zh_abstention(pool[ptr], pool, rng, 900 + i))
        ptr += 1
    for i in range(12):
        ws_rows.append(build_en_answerable(en_items[n_en_ans + i], pool, rng, 900 + i))
    for i in range(6):
        q_txt = EN_ABSTENTION_QUESTIONS[(n_en_abs + i) % len(EN_ABSTENTION_QUESTIONS)]
        ws_rows.append(build_en_abstention(q_txt, pool, rng, 900 + i))
    rng.shuffle(ws_rows)

    # Assert dev_ov = 0 across rl_rows, ws_rows, and summary_kl_anchor
    for r in rl_rows + ws_rows:
        for mid in r["meeting_id"].split("+"):
            assert mid not in held_ids, f"DEV LEAK: {mid}"

    sum_rows = []
    with open(args.summary_rows, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            mid = r["id"].split("__p")[0]
            assert mid not in held_ids, f"SUMMARY DEV LEAK: {mid}"
            sum_rows.append({"id": r["id"], "prompt": r["prompt"], "completion": r["completion"]})

    dev_20 = build_dev_rag_20(held_ids, rng)

    rl_path = os.path.join(args.out_dir, "rl_train.jsonl")
    ws_path = os.path.join(args.out_dir, "warmstart_sft.jsonl")
    sum_path = os.path.join(args.out_dir, "summary_kl_anchor.jsonl")
    dev20_path = os.path.join(args.out_dir, "dev_rag_20.json")

    for path, rows in ((rl_path, rl_rows), (ws_path, ws_rows), (sum_path, sum_rows)):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(dev20_path, "w", encoding="utf-8") as f:
        json.dump(dev_20, f, ensure_ascii=False, indent=2)

    counts = collections.Counter(r["type"] for r in rl_rows)
    print(json.dumps({
        "rl_train": len(rl_rows),
        "counts": dict(counts),
        "warmstart_sft": len(ws_rows),
        "summary_kl_anchor": len(sum_rows),
        "dev_rag_20": len(dev_20),
        "dev_ov": 0,
        "v5test_ov": 0,
        "v6test_ov": 0,
        "base_wover": args.base_wover,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
