#!/usr/bin/env python3
"""Validateur déterministe des cibles SFT SUMMARY_BRIEF_500 (fidélité).

Six règles dures (conseil Carbon, 2026-12-05) appliquées à un résumé candidat
et au transcript source `[m:ss] Sx: texte`. Aucune dépendance obligatoire ;
OpenCC (tw2sp) est utilisé s'il est installé, sinon une table minimale.

Usage:
  validate_brief_target.py --transcript t.txt --summary s.txt [--json]
  (en bibliothèque) validate(transcript, summary) -> list[Violation]

Code de sortie : 0 = valide, 1 = au moins une violation.

Limite connue (v0) : R1-numeric produit encore des faux positifs sur les nombres
parlés (« 一六八三三 » lu chiffre par chiffre, « 一千二 » pour 1200). À traiter
avant d'en faire une règle bloquante ; R2, R3, R4 et R6 sont fiables sur les
16 extraits du paquet.
"""
import argparse, json, re, sys

try:  # normalisation zh-TW -> zh-CN simplifié (义大利 == 意大利)
    import opencc
    _cc = opencc.OpenCC("tw2sp")
    def norm(s): return _cc.convert(s)
except Exception:  # repli minimal
    _MIN = str.maketrans({"義": "意", "點": "点", "會": "会", "們": "们", "員": "员",
                          "餐": "餐", "麼": "么", "號": "号", "預": "预", "訂": "订",
                          "週": "周", "從": "从", "為": "为", "關": "关", "個": "个",
                          "兩": "两", "對": "对", "價": "价", "標": "标", "議": "议"})
    def norm(s): return s.translate(_MIN)

CN_DIGIT = {"零": 0, "〇": 0, "一": 1, "二": 2, "兩": 2, "两": 2, "三": 3, "四": 4,
            "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
NUM_RE = re.compile(r"\d+(?:\.\d+)?|[零〇一二兩两三四五六七八九]*[十百千點点][零〇一二兩两三四五六七八九十百千點点]*|[零〇一二兩两三四五六七八九]+(?=[天日週周個个月小時时點点元塊块人次成萬万億亿倍位份家檔檔支張张筆笔%％])")
UNIT_RE = r"(?:萬|万|千|百|天|日|週|周|個月|小時|分鐘|點|點鐘|元|塊|人|次|成|%|％)?"
FREQ_RE = re.compile(r"(?:每|隔)[\w]{0,3}[天日週周月]|[\d一二兩两三四五六七八九十半]+[天日週周]一次|[兩两\d]+天一次")
SURNAME_TITLE = re.compile(r"[一-鿿](?:總|总|經理|经理|主任|師傅|师傅|哥|姐)")
GENERIC_TITLES = {"總經理", "总经理"}
BLACKLIST = ["拍板", "一致同意", "遂", "承諾", "承诺"]
DECISION_VERBS = ["決議", "决议", "確認", "确认", "敲定", "決定", "决定"]
AGREE = ["那就這麼定", "那就这么定", "確定", "确定", "就這樣", "就这样", "好，就", "好,就", "可以"]
OBJECT = ["再議", "再议", "再說", "再说", "不行", "不夠", "不够", "太小", "反對", "反对", "問題是", "问题是", "到時候再", "到时候再"]
CAUSAL = re.compile(r"因為|因为|由於|由于|為避免|为避免|以利|針對[^，。；]{1,12}[，,]|针对[^，。；]{1,12}[，,]|因此|所以|遂|導致|导致")
WHITELIST = {"會議", "討論", "與會者", "提議", "預算", "方案", "会议", "讨论", "与会者", "提议", "预算"}


class Violation:
    def __init__(self, rule, detail): self.rule, self.detail = rule, detail
    def __repr__(self): return f"[{self.rule}] {self.detail}"
    def asdict(self): return {"rule": self.rule, "detail": self.detail}


def parse_transcript(text):
    turns = []
    for ln in text.splitlines():
        m = re.match(r"\[(\d+):(\d{2})\]\s*([^:：]{1,8})[:：]\s*(.*)", ln.strip())
        if m:
            turns.append({"t": int(m[1]) * 60 + int(m[2]), "spk": m[3], "text": m[4]})
    return turns


def to_arabic(tok):
    """'兩百五十' -> '250', '三點四' -> '3.4', '12' -> '12' ; None si non convertible."""
    if re.fullmatch(r"\d+(?:\.\d+)?", tok):
        return str(int(float(tok))) if float(tok).is_integer() else tok
    if re.search(r"[點点]", tok):
        ip, _, dp = re.split(r"([點点])", tok, maxsplit=1)
        i = to_arabic(ip) if ip else "0"
        d = "".join(str(CN_DIGIT.get(c, "")) for c in dp)
        return f"{i}.{d}" if i is not None and d else None
    total, cur = 0, 0
    for ch in tok:
        if ch in CN_DIGIT: cur = CN_DIGIT[ch]
        elif ch == "十": total += (cur or 1) * 10; cur = 0
        elif ch == "百": total += (cur or 1) * 100; cur = 0
        elif ch == "千": total += (cur or 1) * 1000; cur = 0
        else: return None
    return str(total + cur)


def numbers(s):
    out = set()
    for m in NUM_RE.finditer(s):
        if not m.group(): continue
        a = to_arabic(m.group())
        if a is not None: out.add(a)
    return out


def bigrams(s):
    s = re.sub(r"[\W_\d]+", "", norm(s))
    return {s[i:i + 2] for i in range(len(s) - 1)}


def sentences(s):
    return [x for x in re.split(r"[。；;！？!?\n]", s) if x.strip() and not x.strip().startswith("#")]


def rule_numeric(turns, summary):
    v = []
    full = "".join(t["text"] for t in turns)
    src_nums = numbers(full)
    for n in sorted(numbers(re.sub(r"\[\d+:\d{2}\]", "", summary))):
        if n not in src_nums:
            v.append(Violation("R1-numeric", f"nombre {n} absent du transcript"))
    # fréquence/durée : co-occurrence avec un bigramme de la même proposition (±80 car.)
    for sent in sentences(summary):
        for fm in FREQ_RE.finditer(sent):
            frag = fm.group()
            ok = False
            for m in re.finditer(re.escape(norm(frag)[:2]), norm(full)):
                win = norm(full)[max(0, m.start() - 80): m.end() + 80]
                rest = bigrams(sent.replace(frag, ""))
                if len(rest & bigrams(win)) >= 2: ok = True; break
            if not ok:
                v.append(Violation("R1-freq", f"« {frag} » sans appui local dans « {sent[:20]}… »"))
    return v


def rule_vocative(turns, summary):
    v = []
    if not any(re.fullmatch(r"S\d+", t["spk"]) for t in turns): return v
    for m in SURNAME_TITLE.finditer(summary):
        if m.group() in GENERIC_TITLES: continue
        v.append(Violation("R2-vocatif", f"nom+titre « {m.group()} » alors que les locuteurs sont S1..S4"))
    return v


def rule_epistemic(turns, summary):
    v = []
    for w in BLACKLIST:
        if w in summary: v.append(Violation("R3-liste-noire", f"mot interdit « {w} »"))
    # 決議/確認 : exige un accord explicite sans objection dans les 5 tours suivants
    for sent in sentences(summary):
        for dv in DECISION_VERBS:
            if dv not in sent: continue
            key = bigrams(sent)
            best, idx = 0, None
            for i, t in enumerate(turns):
                sc = len(key & bigrams(t["text"]))
                if sc > best: best, idx = sc, i
            if idx is None: v.append(Violation("R3-decision", f"« {sent[:20]}… » sans tour source")); break
            near = turns[idx:idx + 6]
            if not any(a in t["text"] for t in near for a in AGREE):
                v.append(Violation("R3-decision", f"« {sent[:20]}… » sans marqueur d'accord"))
            elif any(o in t["text"] for t in turns[idx + 1:idx + 6] for o in OBJECT):
                v.append(Violation("R3-decision", f"« {sent[:20]}… » suivi d'une objection/report"))
            break
    return v


def rule_causal_locality(turns, summary):
    v = []
    for sent in sentences(summary):
        m = CAUSAL.search(sent)
        if not m: continue
        cause, effect = bigrams(sent[:m.start()]), bigrams(sent[m.end():])
        if not cause or not effect: continue
        def turn_hits(bg):
            return [i for i, t in enumerate(turns) if len(bg & bigrams(t["text"])) >= 2]
        ci, ei = turn_hits(cause), turn_hits(effect)
        if not ci or not ei or min(abs(a - b) for a in ci for b in ei) > 2:
            v.append(Violation("R4-causal", f"connecteur « {m.group().strip('，,')} » entre segments éloignés : « {sent[:24]}… »"))
    return v


def rule_lexical(turns, summary):
    v = []
    src = bigrams("".join(t["text"] for t in turns))
    for sent in sentences(summary):
        sent_c = re.sub(r"\[\d+:\d{2}\]", "", sent)
        bg = bigrams(sent_c)
        if bg and not (bg & src) and not any(w in sent_c for w in WHITELIST):
            v.append(Violation("R5-lexical", f"aucun bigramme du transcript dans « {sent_c[:24]}… »"))
    return v


def rule_format(turns, summary):
    v = []
    body = re.sub(r"\s+", "", summary)
    if len(body) > 460: v.append(Violation("R6-longueur", f"{len(body)} > 460 caractères"))
    if len(sentences(summary)) > 10: v.append(Violation("R6-densite", f"{len(sentences(summary))} > 10 propositions"))
    stamps = [int(a) * 60 + int(b) for a, b in re.findall(r"\[(\d+):(\d{2})\]", summary)]
    for a, b in zip(stamps, stamps[1:]):
        if b - a < 65: v.append(Violation("R6-horodatage", f"écart {b - a}s < 65s"))
    tset = [t["t"] for t in turns]
    for s in stamps:
        if tset and min(abs(s - t) for t in tset) > 15:
            v.append(Violation("R6-horodatage", f"[{s // 60}:{s % 60:02d}] ne pointe pas sur un tour réel"))
    return v


RULES = [rule_numeric, rule_vocative, rule_epistemic, rule_causal_locality, rule_lexical, rule_format]


def validate(transcript, summary):
    turns = parse_transcript(transcript)
    out = []
    for r in RULES: out += r(turns, summary)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transcript", required=True); ap.add_argument("--summary", required=True)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    vs = validate(open(a.transcript, encoding="utf-8").read(), open(a.summary, encoding="utf-8").read())
    if a.json: print(json.dumps([x.asdict() for x in vs], ensure_ascii=False, indent=1))
    else:
        for x in vs: print(x)
        print("OK" if not vs else f"{len(vs)} violation(s)")
    sys.exit(1 if vs else 0)


if __name__ == "__main__":
    main()
