"""Synthetic zh-TW/English meeting transcripts with a gold fact sheet (2026-11-05, no real mixed meetings available).
Scenario (participants, agenda, facts with traps) -> one LLM call per agenda item -> spoken lines -> fragments and
timestamps assigned here, in the "[m:ss] Sn: text" contract. A fact's gold time = the line that carries its {Fn} tag.
Out: <out>/transcripts/<id>.txt, <out>/gold/<id>.json. Traps target the student's binding errors: proposal not adopted,
number corrected later, two speakers with opposite positions, similar numbers on different subjects.
Usage: synth_meeting.py --url http://127.0.0.1:8636/v1 --model q38 --out data/synth --n 6 [--seed 0] [--parallel 4]
       --url go --model glm-5.3-flash calls OpenCode Go directly (see GO_MODELS). Each call is logged to <out>/usage.jsonl."""
import argparse, json, os, random, re, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor


TAG = re.compile(r"\{F\d+\}\s*(?:(?:decision|proposal|number|action|correction|stance)\s*[，,:：]?\s*)?")


def format_ts(t):
    t = int(t); h, m, s = t // 3600, t % 3600 // 60, t % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


DOMAINS = ["半導體封測廠的良率檢討週會", "SaaS 新創的 sprint planning 與 roadmap 會議", "電商平台雙十一行銷檢討會", "醫院資訊室的 HIS 系統導入會議",
           "外商台灣分公司的季度業務檢討", "硬體廠與海外 vendor 的 RMA 協調會", "金融業法遵與資安稽核會議", "遊戲公司的改版與營運會議",
           "AI 團隊的模型上線 review", "大學研究室與業界的產學合作會議", "物流公司的倉儲自動化專案會議", "人資與主管的招募與績效會議",
           "面板廠的產能與客訴協調會", "IC 設計公司的 tape-out 準備會議", "PCB 廠的環安與 ESG 稽核會議", "車用電子 Tier 1 的 APQP 專案會議", "太陽能案場的開發與併網進度會",
           "離岸風電供應鏈的在地化會議", "建設公司的工地進度與變更設計會議", "室內設計公司與業主的修改討論", "連鎖餐飲的展店與菜單調整會議", "手搖飲品牌的加盟主溝通會",
           "超商總部的鮮食選品會議", "百貨週年慶的招商與檔期會議", "飯店集團的訂房與營收管理會議", "旅行社的出團與危機處理會議", "航空公司地勤的班表與準點率檢討",
           "客運公司的路線調整與司機排班會", "銀行分行的放款與財富管理週會", "保險公司的理賠爭議討論會", "證券商的資訊系統升級會議", "會計師事務所的查帳進度會議",
           "律師事務所的併購案盡職調查會議", "新藥開發公司的臨床試驗進度會", "生技公司的查驗登記與 CMC 會議", "診所集團的看診流程與 CRM 會議", "長照機構的照護品質與人力會議",
           "大學系務會議與招生策略討論", "高中學校的課程與評量會議", "補教業者的線上課程營運會議", "教育新創的產品與校園合作會議", "市政府局處的跨單位專案協調會",
           "公部門的標案規格與採購會議", "區公所與里長的社區改善說明會", "非營利組織的募款與志工會議", "基金會的年度計畫與補助審查會", "媒體公司的編輯台與流量檢討會",
           "廣告代理商與品牌客戶的提案檢討", "影視製作公司的拍攝排程會議", "音樂祭主辦方的場地與贊助會議", "出版社的選書與行銷會議", "電信業者的 5G 專網與客服會議",
           "資安公司的事件應變檢討會", "雲端服務商與客戶的遷移專案會", "ERP 導入顧問與製造業客戶的會議", "農業合作社的產銷與外銷會議", "水產養殖業者與通路的協商會",
           "精密機械廠的外銷與交期會議", "紡織廠的機能布料開發會議", "汽車經銷商的業績與售後服務會議", "電動機車業者的換電站營運會議", "不動產代銷的銷售策略會議",
           "物業管理公司與管委會的區分所有權人會議", "跨境電商的 Amazon 營運與物流會議", "家族企業的接班與組織調整會議", "新創公司的募資與 board meeting", "外商亞太區跨國 all-hands 後的台灣團隊會議"]
SURNAMES = "陳林黃張李王吳劉蔡楊許鄭謝郭洪曾邱廖賴徐周葉蘇莊江呂何羅高蕭潘朱簡鍾彭游詹胡施沈余趙盧梁顏柯孫魏翁戴范宋方鄧杜傅侯曹薛丁卓馬阮董唐藍石蔣古紀姚連馮歐程湯田康姜白汪鄒尤巫鐘黎涂龔嚴韓袁金童陸夏柳邵錢伍倪溫于譚駱熊任甘秦顧毛章史官萬俞雷粘饒張闕凃"
GIVEN = "怡佩雅淑欣婉宜靜惠美麗芳君秀玉珮瑜慧蓉萱庭筱亭婷涵妤芸瑄穎綺晴彤柔詩曉品家志建俊宏明傑偉文昌國政信忠德明宗賢豪哲翔宇軒維承彥勝育仁安凱鈞崇耀冠廷霖祐鴻泰榮誠順達益銘啟煒"
MIX = {"low": "約 5 % 的詞是英文，多半是專有名詞、縮寫與職場常用字（KPI、deadline、demo）",
       "mid": "約 15 % 的詞是英文，專業術語與常用動詞都講英文（review、sync、push、rollback），偶爾一個短句",
       "high": "約 30 % 的詞是英文，常在同一句中切換，也有完整的英文短句（例如 we need to align on this first）"}
SCENARIO = """請為一場台灣職場會議設計情境，只輸出 JSON，不要其他文字。
主題：{domain}。與會者 {spk} 人。議程 {sec} 項。
格式：{{"title": "...", "participants": [{{"id": "S1", "name": "...", "role": "..."}}],
"agenda": [{{"topic": "...", "facts": [{{"id": "F1", "type": "...", "speaker": "S1", "statement": "一句話，含具體內容", "value": "數字或日期，沒有則空字串"}}]}}]}}
每項議程 {facts_per} 個事實，id 全場連續編號。type 只能是：
- decision：會中明確定案
- proposal：有人提議，但會中沒有採納或沒有結論（statement 要寫明沒有定案）
- number：某人報告的具體數字
- action：指定負責人與期限的待辦
- correction：某人先說錯數字後自己或別人更正（value 只寫更正後的值，statement 要寫明原本說的錯誤值）
- stance：兩位與會者立場相反（statement 要寫明誰主張什麼、誰反對）
與會者與被提及的人物，姓名一律從這份名單選：{names}。全場每種 type 至少出現兩次。另外安排至少兩組金額或百分比相近、但主體不同的 number，容易張冠李戴。公司與人物須虛構。"""
SECTION = """請寫出台灣職場會議其中一段的口語逐字稿，像語音辨識的原始結果，不是劇本。
會議：{title}
與會者：{people}
本段議程：{topic}
前一段結尾：{prev}

語言：台灣用語的繁體中文夾雜英文，{mix}。英文照講話原樣寫，不要翻譯、不要加括號註解。
風格：真實口語，有語助詞（嗯、對、那個、就是）、重複、話說一半、插話、離題閒聊，用詞不要書面。說話者多半不互稱姓名，職稱與姓名只偶爾提到。句尾語助詞要少：絕大多數句子不加「啦、喔、耶、齁」，一整段最多出現兩三次，不要讓所有人講話都同一個腔調。
長度：約 {chars} 字，大部分篇幅是圍繞事實的自然討論。
以下事實必須都在本段講出來（數字逐字），由指定的人說出；不要講出這些事實以外的定案、數字或待辦：
{facts}
correction 要真的先講錯值，再更正。proposal 結束時不能出現同意或定案。
格式：每行一次發言「S1: 內容」，只輸出逐字稿。說出某事實的那一行開頭加標記，例如「{{F3}} S2: 內容」。"""


# OpenCode Go, per https://opencode.ai/v2/docs/console/go#endpoints: each model on its own API, with the lowest reasoning it accepts (probed 2026-11-05).
# Models that refuse to stop reasoning get a wider budget, so reasoning does not eat the answer.
GO_BASE = "https://opencode.ai/inference/go"
OFF = {"reasoning_effort": "none"}
GO_MODELS = {"glm-5.3-flash": ("chat", OFF), "deepseek-v4.1-flash": ("chat", OFF), "mimo-v2.6-flash": ("chat", OFF), "hy3": ("chat", OFF),
             "qwen3.8-flash": ("messages", {"thinking": {"type": "disabled"}}),
             "minimax-m3.1-flash": ("chat", {}),   # rejects disabled thinking (error 2013)
             "beam-free": ("chat", {"reasoning_effort": "low"}), "iceman-contributor-free": ("chat", {"reasoning_effort": "low"}),
             "gpt-6-luna": ("responses", {"reasoning": {"effort": "none"}}),
             "muse-spark-1.3-contributor": ("responses", {"reasoning": {"effort": "minimal"}})}
GO_REASONS = {"minimax-m3.1-flash", "beam-free", "iceman-contributor-free", "muse-spark-1.3-contributor"}
GO_NO_TEMPERATURE = {"gpt-6-luna"}
GO_THINKING_BUDGET = 16000
GO_SESSION = f"voxsum-synth-{int(time.time())}"
usage_lock = threading.Lock()


def post(url, body, headers):
    for attempt in range(6):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", **headers}), timeout=1800))
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == 5:
                raise ValueError(f"HTTP {e.code}: {e.read()[:300]}")
        except OSError:
            if attempt == 5:
                raise ValueError("connection failed")
        time.sleep(min(60, 5 * 2 ** attempt))


def go_chat(a, prompt, max_tokens, temperature):
    """Returns (text, finish, usage). Empty text or a cut answer is left to chat() to refuse."""
    api, extra = GO_MODELS[a.model]
    key = open(os.path.expanduser("~/.secrets/opencode_key")).read().strip()
    head = {"User-Agent": "voxsum-synth/1.0", "x-opencode-session": GO_SESSION}
    budget = GO_THINKING_BUDGET if a.model in GO_REASONS else max_tokens
    body = dict(model=a.model, **extra)
    if a.model not in GO_NO_TEMPERATURE:
        body["temperature"] = temperature
    msgs = [{"role": "user", "content": prompt}]
    if api == "responses":
        j = post(GO_BASE + "/openai/v1/responses", {**body, "input": prompt, "max_output_tokens": budget}, {**head, "Authorization": "Bearer " + key})
        text = "".join(c.get("text", "") for i in j.get("output", []) if i["type"] == "message" for c in i["content"])
        return text, "stop" if j.get("status") == "completed" else "length", j.get("usage", {})
    if api == "messages":
        j = post(GO_BASE + "/anthropic/v1/messages", {**body, "messages": msgs, "max_tokens": budget}, {**head, "x-api-key": key, "anthropic-version": "2023-06-01"})
        return "".join(b.get("text", "") for b in j["content"] if b["type"] == "text"), {"max_tokens": "length"}.get(j.get("stop_reason"), "stop"), j.get("usage", {})
    j = post(GO_BASE + "/openai/v1/chat/completions", {**body, "messages": msgs, "max_tokens": budget}, {**head, "Authorization": "Bearer " + key})
    c = j["choices"][0]
    return c["message"].get("content") or "", c.get("finish_reason"), j.get("usage", {})


def chat(a, prompt, max_tokens, temperature=0.8):
    for _ in range(3):
        t0 = time.time()
        if a.url == "go":
            text, finish, usage = go_chat(a, prompt, max_tokens, temperature)
        else:
            body = dict(model=a.model, messages=[{"role": "user", "content": prompt}], max_tokens=a.max_tokens or max_tokens, temperature=temperature,
                        chat_template_kwargs={"enable_thinking": False}, **json.loads(a.extra))
            head = {"Authorization": "Bearer " + open(os.path.expanduser(a.key_file)).read().strip()} if a.key_file else {}
            j = post(a.url.rstrip("/") + "/chat/completions", body, head)
            text, finish, usage = j["choices"][0]["message"].get("content") or "", j["choices"][0].get("finish_reason"), j.get("usage", {})
        with usage_lock, open(f"{a.out}/usage.jsonl", "a") as f:
            f.write(json.dumps(dict(model=a.model, seconds=round(time.time() - t0, 1), finish=finish, chars=len(text), usage=usage)) + "\n")
        if text.strip() and finish != "length":
            return text
        print("empty or cut answer, retry", finish, len(text), flush=True)
    raise ValueError(f"no complete answer after 3 tries ({finish})")


def speak_seconds(t, rng):
    return (len(re.findall(r"[一-鿿]", t)) * 0.21 + len(re.findall(r"[A-Za-z]+", t)) * 0.38) * rng.uniform(0.85, 1.15)


def fragment(text, rng, target):
    """Split one turn at punctuation into ASR-like fragments of about target chars."""
    out, cur = [], ""
    for p in re.split(r"(?<=[，。？！、,?!])", text):
        cur += p
        if len(cur) >= target * rng.uniform(0.5, 1.5):
            out.append(cur.strip()); cur = ""
    if cur.strip():
        out.append(cur.strip())
    return out


def parse_json(s):
    return json.loads(s[s.index("{"):s.rindex("}") + 1])


def make(a, i):
    rng = random.Random(a.seed * 1000 + i)
    sid = f"synth_{a.seed:02d}{i:03d}"; level = rng.choices(list(MIX), a.mix_weights)[0]; minutes = rng.choice(a.minutes); spk = rng.randint(3, 7)
    sec = max(3, round(minutes / a.section_min)); domain = DOMAINS[rng.randrange(len(DOMAINS))]
    if os.path.exists(f"{a.out}/gold/{sid}.json"): return True  # lets a later stage extend --n with the same seed
    names = [rng.choice(SURNAMES) + "".join(rng.sample(GIVEN, 2)) for _ in range(spk + 8)]
    for _ in range(3):
        try:
            sc = parse_json(chat(a, SCENARIO.format(domain=domain, spk=spk, sec=sec, facts_per=a.facts_per, names="、".join(names)), 12000))
            for ag in sc["agenda"]:
                for f in ag["facts"]: f["id"], f["type"], f["speaker"], f["statement"]  # malformed fact -> KeyError -> retry
            if len(sc["agenda"]) >= 2: break
        except (ValueError, KeyError) as e:
            print(sid, "scenario retry", e, flush=True)
    else:
        return None
    people = "、".join(f'{p["id"]} {p["name"]}（{p["role"]}）' for p in sc["participants"])
    t, lines, gold, prev = rng.uniform(0, 3), [], {}, "（會議開始）"
    target = rng.choice([25, 40, 60])
    for ag in sc["agenda"]:
        facts = "\n".join(f'- {{{f["id"]}}} {f["type"]}，{f["speaker"]} 說：{f["statement"]}' + (f'（值：{f["value"]}）' if f.get("value") else "") for f in ag["facts"])
        try:
            raw = chat(a, SECTION.format(title=sc["title"], people=people, topic=ag["topic"], prev=prev, mix=MIX[level], chars=a.section_chars, facts=facts), 6000)
        except ValueError as e:   # never keep a meeting with a missing agenda item
            print(sid, "dropped:", e, flush=True)
            return None
        seg = []
        for l in raw.splitlines():
            m = re.match(r"\s*((?:\{F\d+\}\s*)*)(S\d+)\s*[:：]\s*(.+)", l)
            if m:
                seg.append((m[2], m[1] + m[3].strip()))
        for who, text in seg:
            for frag in fragment(text, rng, target):   # the model also tags mid-line: gold time = the fragment carrying the tag
                for f in re.findall(r"\{(F\d+)\}", frag):
                    gold.setdefault(f, t)
                frag = TAG.sub("", frag).strip()
                if frag:
                    lines.append(f"[{format_ts(t)}] {who}: {frag}")
                    t += speak_seconds(frag, rng) + rng.uniform(0.1, 1.2)
        prev = " / ".join(f"{w}: {TAG.sub('', x)}" for w, x in seg[-3:]) or prev
    tx = "\n".join(lines) + "\n"
    open(f"{a.out}/transcripts/{sid}.txt", "w", encoding="utf-8").write(tx)
    words = re.findall(r"[A-Za-z]+", tx); zh = re.findall(r"[一-鿿]", tx)
    facts = [dict(f, topic=ag["topic"], ts=gold.get(f["id"]), value_in_tx=(f["value"] in tx) if f.get("value") else None) for ag in sc["agenda"] for f in ag["facts"]]
    meta = dict(id=sid, generator=a.model, seed=a.seed, domain=domain, mix=level, seconds=int(t), latin_share=round(len(words) / max(1, len(words) + len(zh)), 3),
                title=sc["title"], participants=sc["participants"], facts=facts)
    json.dump(meta, open(f"{a.out}/gold/{sid}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    miss = sum(f["ts"] is None for f in facts); nov = sum(f["value_in_tx"] is False for f in facts)
    print(sid, level, f"{t / 60:.0f} min", f"{len(lines)} lines", f"{len(tx)} chars", f"latin {meta['latin_share']:.1%}", f"facts {len(facts)} untagged {miss} value_missing {nov}", flush=True)
    return sid


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True); ap.add_argument("--model", default="q38"); ap.add_argument("--out", default="data/synth")
    ap.add_argument("--n", type=int, default=6); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--minutes", type=int, nargs="+", default=[30, 60, 90]); ap.add_argument("--section-chars", type=int, default=1800)
    ap.add_argument("--section-min", type=float, default=6, help="minutes asked per agenda item"); ap.add_argument("--facts-per", default="3 至 5")
    ap.add_argument("--key-file"); ap.add_argument("--extra", default="{}", help="JSON added to the request"); ap.add_argument("--max-tokens", type=int, help="overrides the per-call budget")
    ap.add_argument("--mix-weights", type=float, nargs=3, default=[1, 1, 1], help="low mid high")
    a = ap.parse_args()
    os.makedirs(f"{a.out}/transcripts", exist_ok=True); os.makedirs(f"{a.out}/gold", exist_ok=True)
    with ThreadPoolExecutor(a.parallel) as ex:
        print(sum(r is not None for r in ex.map(lambda i: make(a, i), range(a.n))), "sessions")
