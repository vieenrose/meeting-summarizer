"""Repair the semantic defects a mechanical checker cannot see.

The structural validator only knows whether a citation exists, whether the point is short
enough, and whether all three thirds of the meeting are represented. It cannot tell that a
point is fluent, correctly formatted, well cited and still wrong. A semantic review of all
39 gold summaries against their transcripts found nine such points; this repairs them.

Every replacement below is grounded in a transcript line quoted in `evidence`, and the
corrected wording is taken from what the speakers actually said, not composed freely. Where
the transcript is too garbled to establish the fact, the claim is weakened to what the text
supports rather than guessed at -- an unresolvable line belongs in `limits`, not in a
confident sentence.

Each change is appended to the session's `repairs` list, so the review site shows what was
altered and why alongside the data itself.
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
GOLD = os.path.join(HERE, "..", "runs", "gold", "w4000")

# session -> point number (1-based) -> (kind, old fragment, new fragment, why)
# An `old` of None replaces the whole point body.
REPAIRS = {
    "ivod_16479": [(
        2, "CITATION DRIFT",
        "[39:42][36:22]", "[38:22][38:43]",
        "35.47% 與住宿會館整修的說明在 38:22-38:43；39:42 是報告開頭，36:22 是另一筆 95.38%。",
    )],
    "ivod_17242": [(
        4, "CITATION DRIFT",
        "1:07:46僑委會副委員長表示該專案自去年9月底至1月23日共6件申請，皆來自越南臺商，累計授信166萬美元、保證149萬美元。[44:23][1:07:46]",
        "46:35起說明該專案自去年9月底至1月23日共6件申請，累計保證金額149萬美元；1:07:46補充6件皆為越南臺商。[44:23][46:56][1:07:46]",
        "166萬/149萬兩項金額在 46:35-46:56，不在 1:07:46；1:07:46 只說了六件皆來自越南臺商。",
    )],
    "ivod_17409": [(
        4, "NUMBER ERROR",
        "第27案辦理農民運運普查減列2億9476萬1千元",
        "第27案辦理農民普查改凍結100萬元並提書面報告",
        "2億9476萬1千元是 42:11 的原提案數；1:51:48 通過的決議是改凍結100萬元。",
    )],
    "ivod_17421": [
        (
            2, "CITATION DRIFT", "[25:34]", "[25:34][29:39]",
            "黃建威於 29:14 才被請發言，其反對議程的發言在 29:39 起；25:34 是另一位發言者。",
        ),
        (
            3, "CITATION DRIFT", "[1:08:51]", "[1:20:01][1:08:51]",
            "411,731人與七成集中六都在 1:20:01-1:20:19；1:08:51 是黃建榮談34個團體。",
        ),
    ],
    "ivod_17452": [(
        5, "FABRICATION",
        "最終決議減列150萬元（區域政委員50萬加歐委員100萬）、凍結100萬元，併案處理。 [1:28:00]",
        "最終決議取消減列、凍結5%（約7萬1千元），解凍條件為提出書面報告。 [1:09:27][1:10:27]",
        "減列150萬、凍結100萬是 1:28:00 另一案（40人出國訓練）的決議；第15案在 1:09:27-1:10:27 的決議是取消簡列、凍結5%約7萬1千元。",
    )],
    "ivod_17478": [(
        4, "MISATTRIBUTION",
        "308、317、325改為主決議，凍結5000萬元；",
        "308、317、325改為主決議；",
        "1:07:39 只說三案改為主決議；同句的凍結5000萬屬於農業管理，該筆已列於本點末。",
    )],
    "ivod_14064": [(
        6, "REVERSAL",
        "柯建銘委員批評國民黨今日未出席修憲委員會，質疑國民黨「一黨修憲」",
        "柯建銘委員指出國民黨今日未出席修憲委員會，其餘三黨均到場參與",
        "1:38:39 的逐字稿自相矛盾（「國民黨一黨來黨修憲」與「三黨都來了」並存），只有「國民黨缺席、三黨到場」是文本確實支援的部分。",
    )],
    "ivod_17541": [(
        3, "NUMBER ERROR",
        "另關切新竹至桃園高鐵電力排程造成15萬列車延誤事件。[40:46] [42:43]",
        "另關切新竹桃園段電力異常造成4班列車延誤約5分鐘。[40:46][44:46]",
        "「15萬列車」是 42:43 的辨識錯誤；44:46-45:07 說明實際是4班列車延誤5分鐘。",
    )],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default=GOLD)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    for sid, items in sorted(REPAIRS.items()):
        path = os.path.join(args.gold, sid + ".json")
        doc = json.load(open(path, encoding="utf-8"))
        log = doc.setdefault("repairs", [])
        for point_no, kind, old, new, why in items:
            point = doc["summary"][point_no - 1]
            if old is not None and old not in point:
                print("SKIP %s point %d: fragment not found" % (sid, point_no))
                continue
            fixed = new if old is None else point.replace(old, new)
            print("%s point %d [%s]\n  - %s\n  + %s" % (sid, point_no, kind, point, fixed))
            if args.dry_run:
                continue
            doc["summary"][point_no - 1] = fixed
            log.append({
                "stage": "semantic-review",
                "point": point_no,
                "kind": kind,
                "before": point,
                "after": fixed,
                "why": why,
            })
        if not args.dry_run:
            json.dump(doc, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
