"""ITN for summaries (2026-11-16): spoken Chinese numbers -> digits, for readability only (never edits content).
WeTextProcessing zh ITN + guards: 兩 before units, 幾十/幾百 approximations kept, digits-in-words kept by the FST.
Applied to Bolt's summary/title after verification; ASR input is never touched."""
import re
import cn2an
from itn.chinese.inverse_normalizer import InverseNormalizer

_N = None
_PROTECT = re.compile(r"(?<![百千萬億])[一二三四五六七八九十兩]+分之[一二三四五六七八九十百兩點]+|[千萬億]分之[一二三四五六七八九十百兩點]+|十之八九|"
                      r"(?<![零〇一二三四五六七八九十百千萬億兩點])十分(?![鐘之到至或、~左以內]|$)|幾[十百千萬億]+|[十百千萬]幾|(?:百分之)?[一二三四五六七八九兩]?[十百千萬][多來餘]|數[十百千萬]+|上[百千萬]|雙十一?|十字|"
                      r"(?:一二|二三|三四|四五|五六|六七|七八|八九)(?:十|百|千|萬)?")


def _norm():
    global _N
    if _N is None: _N = InverseNormalizer(enable_0_to_9=False)
    return _N


# units the FST would rewrite as kg, km, lbs, m², °, $ ... (2026-11-16 gate: 一百二十磅 -> 120lbs); kept verbatim, longest first
_UNIT = re.compile("(?<=[零〇一二三四五六七八九十百千萬億兩半0-9\uE001])(?:平方公里|平方公尺|平方米|立方公尺|立方米|千瓦時|千瓦|公斤|公克|千克|毫克|公里|千米|"
                   "公尺|公分|厘米|釐米|毫米|毫升|公升|英里|英尺|英寸|伏特|美元|磅|克|米|度|秒|元)")
_NEW = re.compile(r"[A-Za-z°$¥²³‰℃㎡]")
_CN = "零〇一二三四五六七八九十百千兩"
_MON = {k: i + 1 for i, k in enumerate("一 二 三 四 五 六 七 八 九 十 十一 十二".split())}
_MIXED = re.compile(f"[{_CN}萬億][0-9]|[0-9][{_CN}]")


_SPAN = re.compile(f"[{_CN}萬億點]+")


def _wellformed(c):
    """Every spoken-number span must be a strictly valid numeral (cn2an strict); ASR runs like 一百三三十六 are not."""
    for m in _SPAN.finditer(c):
        w = m.group(0).strip("點").replace("兩", "二").replace("〇", "零")
        if len(w) < 2 or not re.search("[一二三四五六七八九零]", w): continue
        try: cn2an.cn2an(w, "strict")
        except Exception: return False
    return True


def _num(x):
    try: return float(x)
    except ValueError: return None


def _values_kept(c, t):
    """Round trip: every number written in the output must be the strict value of a spoken span (or a digit run) of the input."""
    src = {_num(d) for d in re.findall(r"[0-9]+(?:\.[0-9]+)?", c)}
    for m in _SPAN.finditer(c):
        w = m.group(0).strip("點").replace("兩", "二").replace("〇", "零")
        try: src.add(float(cn2an.cn2an(w, "strict")))   # maximal span only: 六十 -> 60, never 6 and 10
        except Exception: pass
    for d in re.findall(r"[0-9]+(?:\.[0-9]+)?", t):
        v = _num(d)
        if v not in src and v * 10000 not in src and v * 1e8 not in src: return False
    return True


def _clause(c):
    """Normalize one clause; keep the original when the FST leaves a half-converted number or invents a unit."""
    if not c.strip() or c.startswith("["): return c
    if not _wellformed(re.sub("[\uE000\uE002][0-9]+[\uE001\uE003]", "|", c)): return c   # "|": spans on both sides of a hidden word stay separate
    t = _norm().normalize(re.sub(r"兩(?=[十百千萬億])", "二", c))   # 兩百五十萬 -> 二百五十萬 (FST reads 二); c itself is returned on any doubt
    if set(_NEW.findall(t)) - set(c): return c   # a unit or symbol the source does not have
    if ":" not in c: t = re.sub(r"(?<=[0-9]):(?=[0-9])", "比", t)   # 一比三 -> 1:3 -> 1比3
    t = re.sub(r"¥([0-9.]+)", r"\1元", t)
    if "°" in t and "°" not in c and "度" in c and not re.search("攝氏|溫度|氣溫", c): return c
    t = re.sub(r"(?<![0-9])(十[一二]?|[一二三四五六七八九])月(?=[0-9])", lambda m: str(_MON[m.group(1)]) + "月", t)
    t = re.sub(r"(?<![0-9/])0?([1-9]|1[0-2])/0?([1-9]|[12][0-9]|3[01])(?![0-9/])", r"\1月\2日", t) if "/" not in c else t
    if not _values_kept(c, t): return c
    if re.search("[0-9]\uE000|\uE001[0-9]", t): return c
    if _MIXED.search(t) or t.count("~") > 1: return c
    return t


def itn(text: str) -> str:
    out = []
    for line in text.split("\n"):
        keep = {}
        def hide(m):
            k = f"{len(keep)}"; keep[k] = m.group(0); return k
        s = _PROTECT.sub(hide, line)   # (clauses are validated on the visible text; hidden spans are kept verbatim)
        def hide_u(m):
            k = f"\uE002{len(keep)}\uE003"; keep[k] = m.group(0); return k
        s = _UNIT.sub(hide_u, s)
        s = "".join(_clause(c) for c in re.split(r"([，。、；：！？,;]|\[[0-9:]+\])", s))
        for k, v in keep.items(): s = s.replace(k, v)
        out.append(s)
    return "\n".join(out)
