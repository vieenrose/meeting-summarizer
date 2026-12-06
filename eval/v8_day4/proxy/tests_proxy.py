"""Tests unitaires du proxy corrigé. Lancer : python3 -I tests_proxy.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import proxy_fixed as P

CASES = []  # (nom, fonction -> bool)
def case(name):
    def deco(fn):
        CASES.append((name, fn)); return fn
    return deco

def eq(a, b): return a == b

@case("graphie CJK 3200 = 三千兩百")
def _(): return P.canon("三千兩百") == P.canon("3200") and P.fact_covered("答案是三千兩百元", "3200 / 三千兩百")

@case("2.5兆 = 二點五兆 (décimal CJK, échelle 兆)")
def _(): return P.canon("二點五兆") == P.canon("2.5兆") and P.fact_covered("收錯帳 2.5兆", "二點五兆")

@case("10億 = 十億")
def _(): return P.canon("十億") == P.canon("10億") and P.fact_covered("十億元", "10億")

@case("五千三 = 5300 ; 五千四 = 5400")
def _(): return P.canon("五千三") == "#5300" and P.canon("五千四") == "#5400"

@case("六千三百一 = 6301 (transcription corrigée), pas 6310")
def _(): return P.canon("六千三百一") == "#6301" and not P.fact_covered("約6310億元", "6301/六千三百一")

@case("3,500 (séparateur) = 3500 et 三千五百")
def _(): return P.fact_covered("3,500", "3500 / 三千五百") and P.fact_covered("三千五百", "3500 / 三千五百")

@case("unité exigée : 30.211 sans 億 refusé quand le fait porte 億")
def _(): return (not P.fact_covered("30.211", "30.211億元") and not P.fact_covered("30.211", "30.211/30.211億元")
                 and P.fact_covered("30.211億", "30.211億元") and P.fact_covered("30.211億元", "30.211/30.211億元"))

@case("unité exigée : 40 sans GW refusé si le fait porte GW (fait séparé)")
def _(): return P.fact_covered("40 GW", "40") and P.fact_covered("40 GW", "GW") and not P.fact_covered("40", "GW")

@case("205 billion refusé pour 25 billion")
def _(): return not P.fact_covered("205 billion", "$25 billion / 250億美元") and P.fact_covered("25 billion US", "$25 billion / 250億美元")

@case("250億美元 = 25 billion")
def _(): return P.fact_covered("250億美元", "$25 billion / 250億美元") and P.fact_covered("25 billion", "250億美元")

@case("seuil : toutes les parties requises (pas 0,5)")
def _():
    facts = ["3500 / 三千五百", "250億美元 / 兩百五十億美元"]
    return P.fact_coverage("3500 元", facts) == 0.5 and not P.passes_facts("3500 元", facts) and P.passes_facts("三千五百，約250億美元", facts)

@case("synonymes : 個人自理 = 自己承擔 ; 個人自付 couvert")
def _(): return P.fact_covered("個人自理", "自己承擔/個人承擔/他自己承擔") and P.fact_covered("個人自付", "自己承擔/個人承擔/他自己承擔")

@case("unités et modaux : gigawatt = GW ; 不得抵換 = 不可抵換")
def _(): return P.fact_covered("40 個 gigawatt", "GW") and P.fact_covered("不得抵換", "不可抵換")

@case("synonymes : 往返 = 來回")
def _(): return P.fact_covered("往返交通費", "來回交通費")

@case("variantes : 臺/台 et 帳/賬")
def _(): return P.fact_covered("平台", "平臺") and P.fact_covered("收錯帳", "收錯賬")

@case("frontière numérique : #3 ne couvre pas #30")
def _(): return not P.fact_covered("30人", "3") and P.fact_covered("3人", "3")

@case("一個月 / 三十天 / 30天 (toute alternative suffit)")
def _(): return P.fact_covered("三十天", "一個月 / 三十天 / 30天") and P.fact_covered("30天", "一個月 / 三十天 / 30天") and not P.fact_covered("30", "一個月 / 三十天 / 30天")

@case("pourcentage : 50% = 50 %")
def _(): return P.fact_covered("50 %", "50%")

@case("cas 2h_05 : « 100 億 » couvre le fait 100億元 ; le fait nu « 100 » est couvert par 100 億 (même nombre)")
def _(): return P.fact_covered("100 億", "100億元/100 億/100億/新臺幣 100 億") and P.fact_covered("100億", "100") and not P.fact_covered("1000", "100")

@case("unité : fait nu « 30.211 » + fait « 30.211億元 » : 30.211 sans 億 échoue, 30.211億 passe")
def _():
    facts = ["30.211", "30.211億元"]
    return not P.passes_facts("30.211", facts) and P.passes_facts("30.211億", facts)

@case("espaces : « 十億 一個月 » ne fusionnent pas en un seul nombre")
def _(): return P.fact_covered("十億 一個月", "10億") and P.fact_covered("十億 一個月", "一個月")

@case("cas 2h_02 : 三千兩百兆 = 3200兆 (graphie)")
def _(): return P.fact_covered("3200兆", "三千兩百兆")

@case("cas s_02 corrigé : 約6301億元 couvre les deux parties")
def _(): return P.passes_facts("約6301億元，六千三百一", ["6301/六千三百一", "約6301億元/六千三百一"])

@case("dérive négative : 6310 ne passe plus pour 6301")
def _(): return not P.passes_facts("約6310億元", ["6301/六千三百一", "約6301億元/六千三百一"])

def main():
    fails = 0
    for name, fn in CASES:
        try:
            ok = bool(fn())
        except Exception as e:  # noqa
            ok = False; name = f"{name} [EXC {e!r}]"
        print(("PASS " if ok else "FAIL ") + name)
        fails += (not ok)
    print(f"\n{len(CASES)-fails}/{len(CASES)} tests passés")
    return 1 if fails else 0

if __name__ == "__main__":
    sys.exit(main())
