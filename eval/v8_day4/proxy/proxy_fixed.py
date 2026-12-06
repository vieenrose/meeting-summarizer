"""Proxy de justesse corrigé (Exp-3 DAY4J).

Règle remplacée : fact_overlap >= 0,5 (substring brut, nombres en graphie arabe seulement).
Nouvelle règle : toutes les parties de l'or doivent être couvertes, après :
  1. normalisation (NFKC, casse, espaces, variantes 臺/台 帳/賬 两/兩 亿/億 万/萬),
  2. nombres : arabe ou CJK (三千兩百, 二點五兆, 五千三 = 5300, 六千三百一 = 6301) et échelles
     (萬/億/兆, thousand/million/billion/trillion) ramenés à une valeur canonique « #valeur »,
  3. synonymes (個人自付 / 個人自理 / 自己承擔 …),
  4. unité : un nombre n'est égal que si sa valeur (échelle incluse) est égale ;
     une alternative nue (sans échelle) est refusée si le même fait porte une échelle,
  5. limites numériques : « #3 » ne couvre pas « #30 ».
"""
import re
import unicodedata
from decimal import Decimal

# ---- normalisation de base -------------------------------------------------
VARIANT = {"臺": "台", "帳": "賬", "两": "兩", "亿": "億", "万": "萬"}
SYNONYMS = [  # (forme, forme canonique) — appliqué après normalisation, plus longue d'abord
    ("個人自付", "自付"), ("個人自理", "自付"), ("自己承擔", "自付"), ("個人承擔", "自付"),
    ("往返", "來回"),
    ("不可以", "不可"), ("不得", "不可"),                       # modal : 不得抵換 = 不可抵換
    ("gigawatt", "gw"), ("megawatt", "mw"),                    # unités : gigawatt = GW
]
IGNORE_WORDS = ["新台幣", "台幣", "美元", "美金", "大約", "約", "元", "個", "$", "approximately", "about"]

CJK_DIGIT = {"〇": 0, "零": 0, "一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
SMALL = {"十": 10, "百": 100, "千": 1000}
BIG = {"萬": 10**4, "億": 10**8, "兆": 10**12}
EN_SCALE = {"thousand": 10**3, "million": 10**6, "billion": 10**9, "trillion": 10**12}
SCALE_MARK_RE = re.compile(r"億|萬|兆|thousand|million|billion|trillion")

_DIG = "〇零一二兩三四五六七八九"
NUM_RE = re.compile(
    r"(\d+(?:\.\d+)?)(thousand|million|billion|trillion|萬|億|兆|%)?"       # arabe (+ échelle)
    r"|([" + _DIG + r"])點([" + _DIG + r"]+)(萬|億|兆)?"                  # décimal CJK : 二點五兆
    r"|[" + _DIG + r"十百千萬億兆]+"                                       # entier CJK
)


def _to_plain(d: Decimal) -> str:
    return format(d.normalize(), "f")


def cjk_int(s: str) -> int | None:
    """三千兩百 -> 3200 ; 十億 -> 1000000000 (à l'échelle près) ; 五千三 -> 5300 ; 六千三百一 -> 6301.
    Retourne None si la chaîne ne contient aucun chiffre ni unité numérique."""
    if not any(ch in CJK_DIGIT or ch in SMALL for ch in s):
        return None
    total, section, num, tail_mult = 0, 0, 0, 1
    for ch in s:
        if ch in CJK_DIGIT:
            num = CJK_DIGIT[ch]
        elif ch in SMALL:
            section += (num or 1) * SMALL[ch]
            num = 0
            tail_mult = 100 if ch == "千" else 1
        elif ch in BIG:
            section += num * tail_mult if num else 0
            total += (section or 1) * BIG[ch]
            section, num, tail_mult = 0, 0, 1000
    section += num * tail_mult if num else 0
    return total + section


def _cjk_decimal(intd: str, frac: str, scale: str | None) -> Decimal:
    v = Decimal(f"{CJK_DIGIT[intd]}." + "".join(str(CJK_DIGIT[c]) for c in frac))
    return v * (BIG[scale] if scale else 1)


def _replace_num(m: re.Match) -> str:
    whole = m.group(0)
    if m.group(1) is not None:                      # arabe
        v = Decimal(m.group(1))
        unit = m.group(2)
        if unit == "%":
            return f"#{_to_plain(v)}%"
        if unit in BIG:
            v *= BIG[unit]
        elif unit in EN_SCALE:
            v *= EN_SCALE[unit]
        return f"#{_to_plain(v)}"
    if m.group(3) is not None:                      # décimal CJK
        return f"#{_to_plain(_cjk_decimal(m.group(3), m.group(4), m.group(5)))}"
    val = cjk_int(whole)
    if val is None:
        return whole
    return f"#{val}"


_NUMCH = r"[\d〇零一二兩三四五六七八九十百千萬億兆點]"
_SCALEW = r"(?=[萬億兆%]|billion|million|trillion|thousand)"


def _join_scale_spaces(s: str) -> str:
    """« 100 億 » -> « 100億 », « 25 billion » -> « 25billion », « 50 % » -> « 50% » ; autres espaces réduits à un seul."""
    s = re.sub(r"(?<=" + _NUMCH + r")\s+" + _SCALEW, "", s)
    return re.sub(r"\s+", " ", s).strip()


def canon(text: str) -> str:
    """Forme canonique : nombres -> « #valeur », graphie et synonymes unifiés, espaces retirés."""
    s = unicodedata.normalize("NFKC", text).lower()
    for a, b in VARIANT.items():
        s = s.replace(a, b)
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)        # 3,500 -> 3500
    s = _join_scale_spaces(s)
    s = NUM_RE.sub(_replace_num, s)
    s = re.sub(r"(#[\d.]+%?)(us|usd)", r"\1", s)     # 25 billion US -> #25000000000
    for a, b in sorted(SYNONYMS, key=lambda x: -len(x[0])):
        s = s.replace(a, b)
    for w in IGNORE_WORDS:
        s = s.replace(w.lower(), "")
    return s


def mantissas(text: str) -> set[str]:
    """Valeurs des nombres SANS leur échelle (100 億 -> « 100 »), pour les parties de l'or sans unité."""
    s = unicodedata.normalize("NFKC", text).lower()
    for a, b in VARIANT.items():
        s = s.replace(a, b)
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)
    s = _join_scale_spaces(s)
    out = set()
    for m in NUM_RE.finditer(s):
        if m.group(1) is not None:
            out.add(_to_plain(Decimal(m.group(1))))
        elif m.group(3) is not None:
            out.add(_to_plain(_cjk_decimal(m.group(3), m.group(4), None)))
        else:
            run = m.group(0)
            if run and run[-1] in BIG:
                run = run[:-1]
            v = cjk_int(run) if run else None
            if v is not None:
                out.add(str(v))
    return out


def has_scale(raw: str) -> bool:
    return bool(SCALE_MARK_RE.search(unicodedata.normalize("NFKC", raw).lower()))


def _alt_regex(alt: str):
    pat = re.escape(alt)
    if alt and alt[-1].isdigit():
        pat += r"(?![\d.])"
    return re.compile(pat)


def fact_covered(response: str, fact: str) -> bool:
    """Un fait est couvert si l'une de ses alternatives (séparées par « / ») apparaît dans la réponse.
    - alternative avec échelle (億, 兆, billion…) : égalité de la valeur complète ;
    - alternative nue (sans échelle) dans un fait sans échelle : même nombre, quelle que soit l'échelle ;
    - alternative nue dans un fait qui porte une échelle : refusée (unité omise)."""
    resp = canon(response)
    alts = [a.strip() for a in fact.split("/") if a.strip()]
    group_scaled = any(has_scale(a) for a in alts)
    for a in alts:
        ca = canon(a)
        if not ca:
            continue
        if not has_scale(a):
            if group_scaled:
                continue                             # unité omise : alternative nue refusée si le fait porte une échelle
            if re.fullmatch(r"#[\d.]+", ca) and ca[1:] in mantissas(response):
                return True
        if _alt_regex(ca).search(resp):
            return True
    return False


def fact_coverage(response: str, gold_facts: list[str]) -> float:
    if not gold_facts:
        return 1.0
    return sum(fact_covered(response, f) for f in gold_facts) / len(gold_facts)


def passes_facts(response: str, gold_facts: list[str]) -> bool:
    """Règle corrigée : toutes les parties de l'or sont couvertes."""
    return fact_coverage(response, gold_facts) == 1.0
