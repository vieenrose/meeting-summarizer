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

# Round 1: findings against the numbered points, before the prose note existed.
# session -> list of (point number (1-based), kind, old fragment, new fragment, why)
# An `old` of None replaces the whole point body.
ROUND1 = {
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


# Round 2: the same review re-run over the repaired corpus, now covering the prose note too.
# Entries carry a surface: "summary" (default, by point number) or "prose" (point is None).
ROUND2 = {
    "ivod_16479": [(
        None, "CITATION DRIFT",
        "執行率僅35.47% [39:42][36:22]",
        "執行率僅35.47% [38:22][38:43]",
        "散文沿用了第一輪已在編號摘要修正掉的錯誤出處；35.47% 與會館整修的說明在 38:22-38:43。",
        "prose",
    )],
    "ivod_14064": [(
        None, "MISATTRIBUTION",
        "洪昇漢委員指出臺灣是亞洲唯一未落實十八歲公民權的民主國家[47:08]",
        "有委員指出臺灣在亞洲國家中是少數未落實十八歲公民權者[1:07:22]",
        "47:08 是另一位委員說明第23案與第50案，未提此事；「亞洲唯一」的說法出自 1:07:22 的另一位發言者，逐字稿的發言者標籤不可靠，故不指名。",
        "prose",
    )],
    "ivod_17380": [(
        6, "CITATION DRIFT", "[1:18:01]", "[2:13:33]",
        "1:18:01 是「暫時保留、撤回」的臨時處置；送出委員會協商的裁示在 2:13:33，教師自己的筆記也標為 DECISION。",
        "summary",
    )],
    "ivod_17449": [(
        4, "CITATION DRIFT", "[1:22:34][1:40:19]", "[1:22:34][1:26:29][1:40:19]",
        "本點含三個子句，出處卻集中在句尾兩處，第3案「改書面、凍結10%」的出處 1:26:29 未被引用。",
        "summary",
    )],
    "ivod_17652": [
        (
            4, "REVERSAL",
            "第六條、第六條之一、第七條、第九條均按行政院版本通過；第三條之一、第五條維持現行條文不修正",
            "第六條、第六條之一、第九條均按行政院版本通過；第三條之一、第五條、第七條維持現行條文不修正",
            "1:00:16-1:00:22 就第七條「建議不要修正」「維持原規」，未依行政院版通過。",
            "summary",
        ),
        (
            None, "REVERSAL",
            "第六條、第六條之一、第七條、第九條均依行政院版本通過[55:29][56:36][57:55][1:01:59]；第五條、第三條之一維持現行條文不予修正[55:14][54:04]",
            "第六條、第六條之一、第九條均依行政院版本通過[55:29][56:36][1:01:59]；第五條、第三條之一、第七條維持現行條文不予修正[55:14][54:04][1:00:21]",
            "散文段落重複了同一個錯誤：第七條在 1:00:21 維持原規定，不在通過之列。",
            "prose",
        ),
    ],
    "ivod_17698": [(
        3, "NUMBER ERROR",
        "第五、十一、十三、十五、十六條不予修正",
        "第五、十一、十三、十、十六條不予修正",
        "第十五條已在 32:36 修正通過，不可能同時列為不予修正；34:19 的不修正清單為第十及第十六條。",
        "summary",
    )],
}

ROUNDS = {1: ROUND1, 2: ROUND2}


# Notes are the source every summary is rendered from, and they are also the per-window
# training rows. A defect left here survives regeneration and ships in the training data,
# so it is repaired at this level too. Keyed by note timestamp rather than index, because
# indices shift. Surface "note".
NOTES = {
    "ivod_17652": [(
        "57:55", "REVERSAL",
        "第七條部分，按行政院版本通過（加速折舊條文已移至初審條例處理",
        "第六條之一按行政院版本通過，接著進入第七條討論（加速折舊條文已移至初審條例處理",
        "57:55 通過的是第六條之一，第七條才剛開始討論；其結果在 1:00:21 為維持原規，同場 1:33:57 的協商結論也記為「第七條不徵定」。",
        "note",
    )],
    "ivod_17698": [(
        "32:36", "NUMBER ERROR",
        "第五條、第十一條、第十三條、第十五條、第十六條均不予修正",
        "第五條、第十一條、第十三條、第十條、第十六條均不予修正",
        "第十五條已在同一則筆記中記為修正通過，不可能同時不予修正；34:19 的清單為第十及第十六條。",
        "note",
    )],
    "ivod_17478": [(
        "1:07:39", "MISATTRIBUTION",
        "308、317、325均改為主決議，凍結5000萬元，要求",
        "308、317、325均改為主決議；農業管理凍結5000萬元，要求",
        "逐字稿在同一句裡先宣布三案改為主決議，再轉到農業管理才講凍結5000萬，兩者不屬同一案。",
        "note",
    )],
    "ivod_17541": [(
        "42:43", "NUMBER ERROR",
        "因電力排程造成15萬列車延誤5至10分鐘之事",
        "因電力異常造成4班列車延誤約5分鐘之事",
        "「15萬」是 42:43 的語音辨識錯誤，44:46-45:07 說明實際為4班列車延誤5分鐘。",
        "note",
    )],
}

ROUNDS[3] = NOTES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default=GOLD)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--round", type=int, default=2,
                    help="1 and 2 are review rounds; 3 repairs the notes those rounds implicated")
    args = ap.parse_args()

    for sid, items in sorted(ROUNDS[args.round].items()):
        path = os.path.join(args.gold, sid + ".json")
        doc = json.load(open(path, encoding="utf-8"))
        log = doc.setdefault("repairs", [])
        for item in items:
            point_no, kind, old, new, why = item[:5]
            surface = item[5] if len(item) > 5 else "summary"
            if surface == "note":
                target = next((n for n in doc["notes"] if n["ts"] == point_no), None)
                if target is None:
                    print("SKIP %s note %s: no note at that timestamp" % (sid, point_no))
                    continue
                point = target["text"]
            elif surface == "prose":
                point = doc["prose"]
            else:
                point = doc["summary"][point_no - 1]
            if old is not None and old not in point:
                print("SKIP %s %s %s: fragment not found" % (sid, surface, point_no))
                continue
            fixed = new if old is None else point.replace(old, new)
            print("%s %s %s [%s]\n  - %s\n  + %s" % (sid, surface, point_no, kind, point, fixed))
            if args.dry_run:
                continue
            if surface == "note":
                target["text"] = fixed
            elif surface == "prose":
                doc["prose"] = fixed
            else:
                doc["summary"][point_no - 1] = fixed
            log.append({
                "stage": "semantic-review-r%d" % args.round,
                "surface": surface,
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
