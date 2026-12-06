"""2026-11-11 human inspection pages (markdown, readable on a phone): one file per dev set with every session's RD summary,
the q38 per-sentence verdicts, the gold points (covered / missed) and code-made remarks on visible weaknesses.
Usage: rd_inspect_md.py ARM OUT_DIR   (ARM e.g. rdsft3p1s2; reads runs/student/ARM-SET, reports/spark/q38_ARM-SET.json, reports/coverage/ARM-SET.json)"""
import json, os, re, sys
from collections import Counter
arm, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
SETS = [("msdev", "MoneyShow (MS-dev)", "data/split_msdev.json", "data/moneyshow/transcripts", "runs/v2/ms-gold-dev"),
        ("q12", "IVOD (q12)", "data/split_rt_quick12.json", "data/v2/transcripts", "runs/v2/w4000"),
        ("ali20", "AliMeeting (ali20)", "data/split_ali20.json", "data/alimeeting/transcripts", "runs/v2/ali-gold")]
AN = re.compile(r"\[(\d+(?::\d+)+)\]"); sec = lambda t: sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(":"))))
norm = lambda s: re.sub(r"\s|^-\s*|\*", "", s.strip())
FILL = re.compile(r"^(?:-\s*)?會議(?:涉及|討論|提及|中提及|中提出|進行中|聚焦|確認|中討論)")
MARK = {"supported": "", "contradicted": "❌ ", "unsupported": "⚠️ "}
tot = []
for tag, name, split, trd, gold in SETS:
    sids = json.load(open(split))["heldout"]
    vr = {}; [vr.setdefault(r["id"], {}).setdefault(norm(r["sentence"]), r) for r in json.load(open(f"reports/spark/q38_{arm}-{tag}.json"))["rows"]]
    cv = {r["id"]: r for r in json.load(open(f"reports/coverage/{arm}-{tag}.json"))["rows"]}
    L = [f"# {name} — {arm}", "", "Légende : ❌ contredit par la transcription (juge q38) · ⚠️ non étayé · 🔁 phrase répétée · ✅ point de référence repris exactement · ◐ repris vaguement · ✗ manquant.", ""]
    idx = []; body = []
    for sid in sids:
        f = f"runs/student/{arm}-{tag}/{sid}.json"
        if not os.path.exists(f):
            body += [f"## {sid}", "", "**Pas de sortie** (échec de génération : dépassement du contexte par emplacement).", ""]; idx.append(f"| {sid} | – | – | – | – | pas de sortie |"); continue
        d = json.load(open(f)); prose = d["prose"]; tx = open(f"{trd}/{sid}.txt", encoding="utf-8").read()
        tts = re.findall(r"^\[(\d+(?::\d+)+)\]", tx, re.M); ts = [sec(x) for x in tts] or [0]; t0, sp = min(ts), max(1, max(ts) - min(ts)); tset = set(tts)
        c = cv.get(sid, {}); reps = {a for a, _ in c.get("repeats", [])}
        sents = []; lines = []
        for ln in prose.split("\n"):
            ln = ln.strip()
            if not ln: continue
            if ln.startswith("#"): lines.append(("h", ln.lstrip("# ").strip())); continue
            for p in re.findall(r"[^。]+。?", ln):
                if norm(p): sents.append(p.strip()); lines.append(("s", len(sents) - 1))
        v = [vr.get(sid, {}).get(norm(s)) for s in sents]
        nv = Counter(x["verdict"] for x in v if x); n = sum(nv.values())
        anc = [a for s in sents for a in AN.findall(s)]; q = Counter(max(0, min(3, (sec(a) - t0) * 4 // sp)) for a in anc); na = max(1, len(anc))
        bad = sorted({a for a in anc if a not in tset}); ac = Counter(anc); rep_a = [(a, k) for a, k in ac.most_common(3) if k >= 3]
        fill = sum(bool(FILL.match(s)) for s in sents); asr = sum(1 for x in v if x and x["verdict"] != "supported" and re.search(r"辨識|聽寫|錯字|同音", x.get("why") or ""))
        gp = [re.sub(r"^\d+\.\s*", "", p) for p in json.load(open(f"{gold}/{sid}.json"))["summary"]]; cov, ex = set(c.get("covered", [])), set(c.get("exact", []))
        third = lambda p: None
        rm = []
        if n and nv["contradicted"] / n >= .15: rm.append(f"taux de contradiction élevé : {nv['contradicted']}/{n} phrases")
        if nv["unsupported"] >= 3: rm.append(f"{nv['unsupported']} phrases non étayées")
        if q[0] / na >= .5: rm.append(f"ancres concentrées au début : {q[0] / na:.0%} dans le premier quart")
        if min(q[i] for i in range(4)) == 0: rm.append("quart(s) de la réunion sans aucune ancre : " + ", ".join(f"Q{i + 1}" for i in range(4) if not q[i]))
        if rep_a: rm.append("même ancre réutilisée : " + ", ".join(f"[{a}] ×{k}" for a, k in rep_a))
        if len(reps) >= 3: rm.append(f"{len(reps)} phrases redondantes (🔁) : la longueur est remplie par des reformulations")
        if sents and fill / len(sents) >= .4: rm.append(f"style creux : {fill}/{len(sents)} phrases commencent par « 會議涉及/討論… » sans sujet ni fait précis")
        if bad: rm.append("ancres absentes de la transcription : " + ", ".join(f"[{a}]" for a in bad[:6]))
        if asr: rm.append(f"{asr} erreur(s) où le juge invoque une faute de reconnaissance vocale recopiée (à lire avec prudence : l'ASR n'est jamais corrigé)")
        if gp and len(cov) / len(gp) < .5: rm.append(f"couverture faible : {len(cov)}/{len(gp)} points de référence")
        if c.get("coverage") is not None and len(ex) == 0 and gp: rm.append("aucun point de référence repris exactement")
        nch = len(re.sub(r"\[\d+(?::\d+)+\]|\s|#|-", "", prose))
        body += [f"## {sid}", "", f"Durée {sp // 60} min · {nch} caractères · {len(sents)} phrases · contredit {nv['contradicted']}/{n} · non étayé {nv['unsupported']}/{n} · couverture {len(cov)}/{len(gp)} (exact {len(ex)}) · ancres par quart {'/'.join(f'{q[i] / na:.0%}' for i in range(4))}", ""]
        body += ["**Remarques**", ""] + ([f"- {x}" for x in rm] or ["- rien de notable par les contrôles automatiques"]) + [""]
        if d.get("plan"): body += ["**Plan écrit par le modèle**", "", d["plan"].lstrip("# "), ""]
        body += ["**Résumé**", ""]
        for kind, x in lines:
            if kind == "h": body += ["", f"**▍{x}**", ""]; continue
            r = v[x]; m = (MARK.get(r["verdict"], "") if r else "") + ("🔁 " if x + 1 in reps else "")
            body.append(f"- {m}{re.sub(r'^-\s*', '', sents[x])}")
            if r and r["verdict"] != "supported": body.append(f"  > {(r.get("why") or "")[:260]}")
        body += ["", "**Points de référence**", ""] + [f"- {'✅' if i in ex else '◐' if i in cov else '✗'} {p}" for i, p in enumerate(gp, 1)] + ["", "---", ""]
        idx.append(f"| {sid} | {sp // 60} | {nv['contradicted']}/{n} | {len(cov)}/{len(gp)} | {q[0] / na:.0%} | {len(rm)} |")
        tot.append((tag, sid, nv["contradicted"], nv["unsupported"], n, len(cov), len(ex), len(gp), q[0] / na, q[3] / na, len(reps), len(sents), fill, len(bad), asr, sp // 60))
    L += ["| session | min | contredit | couverture | ancres Q1 | remarques |", "|---|---|---|---|---|---|"] + idx + [""] + body
    open(f"{out}/{tag}.md", "w", encoding="utf-8").write("\n".join(L))
json.dump(tot, open(f"{out}/_stats.json", "w"))
for tag, _, _, _, _ in SETS:
    r = [t for t in tot if t[0] == tag]; S = lambda i: sum(t[i] for t in r)
    print(tag, len(r), f"contr {S(2)}/{S(4)}={S(2) / S(4):.0%} unsup {S(3) / S(4):.0%} cov {S(5)}/{S(7)}={S(5) / S(7):.2f} exact {S(6) / S(7):.2f} Q1 {sum(t[8] for t in r) / len(r):.0%} Q4 {sum(t[9] for t in r) / len(r):.0%} reps {S(10)}/{S(11)}={S(10) / S(11):.0%} filler {S(12) / S(11):.0%} bad-anchor sessions {sum(t[13] > 0 for t in r)} asr-flag {S(14)}")
    print("  worst:", sorted(((t[2] / max(1, t[4]), t[1]) for t in r), reverse=True)[:3], "low cov:", sorted((t[5] / max(1, t[7]), t[1]) for t in r)[:3])
