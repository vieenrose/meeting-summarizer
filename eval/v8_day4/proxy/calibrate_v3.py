"""Re-échelonne les 105 cas étiquetés avec le proxy corrigé (proxy_fixed.py).

Entrées (copies) : ../data/cases_labeled.csv, ../data/dev_rag_20.json (gold corrigé).
Sorties : ../proxy_calibration_v3.json, ../cases_reranked.csv
Lecture seule ailleurs. Aucun modèle, aucun serveur.
"""
import csv, json, os, sys
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import proxy_fixed as P
from askengine_reward import has_repetition_loop

ROOT = os.path.dirname(HERE)
rows = list(csv.DictReader(open(os.path.join(ROOT, "data/cases_labeled.csv"), encoding="utf-8")))
dev = {q["id"]: q for q in json.load(open(os.path.join(ROOT, "data/dev_rag_20.json"), encoding="utf-8"))}
# Gold d'origine : dev20 = dev_rag_20.json source (avant correction) ; autres sets = colonne gold_facts du CSV
ORIG_DEV = {q["id"]: q["gold_facts"] for q in json.load(open("/media/big-disk-2/bolt/tmp/s12_rag_rl/data/dev_rag_20.json", encoding="utf-8"))}
CANDS = ["day4c", "day4d", "day4e", "day4f", "day4g"]

def kappa(pairs):
    n = len(pairs)
    if not n: return None
    po = sum(a == b for a, b in pairs) / n
    pe = sum((sum(a == c for a, _ in pairs) / n) * (sum(b == c for _, b in pairs) / n) for c in "CI")
    return (po - pe) / (1 - pe) if pe < 1 else 1.0

def stats(rs, field, mode):
    pairs = []
    for r in rs:
        lab = r["label"]
        if mode == "sans" and lab == "U": continue
        if lab == "U": lab = "I"
        pairs.append((r[field], lab))
    n = len(pairs)
    raw = sum(a == b for a, b in pairs) / n if n else None
    return {"n": n, "raw_agreement_pct": round(100 * raw, 1) if raw is not None else None,
            "kappa": round(kappa(pairs), 3) if n else None}

out_rows = []
for r in rows:
    gid = r["id"]
    csv_gold = json.loads(r["gold_facts"])
    gold_old = ORIG_DEV[gid] if gid in ORIG_DEV else csv_gold
    gold_new = dev[gid]["gold_facts"] if gid in dev else csv_gold
    resp = r["response"]
    cov_old = P.fact_coverage(resp, gold_old)
    cov_new = P.fact_coverage(resp, gold_new)
    loop = has_repetition_loop(resp)
    cite_ok = r["cite_exact_ok"] == "True"
    excluded = bool(dev.get(gid, {}).get("exclude_from_rank"))
    v_new = "C" if (cov_new == 1.0) else "I"              # binaire, comparable à l'ancien proxy
    tri_new = "exact" if cov_new == 1.0 else ("faux" if cov_new == 0 else "incertain")
    out_rows.append({
        "cand": r["cand"], "id": gid, "lang": r["lang"], "label": r["label"], "note": r["note"],
        "excluded": excluded, "gold_facts_changed": gold_old != gold_new,
        "gold_old": gold_old, "gold_new": gold_new,
        "proxy_old_fact_ok": r["proxy"],                  # ancien verdict (fact_overlap>=0,5), relu du CSV
        "coverage_old_rescored": round(cov_old, 3),
        "coverage_new": round(cov_new, 3),
        "proxy_new": v_new, "tri_new": tri_new,
        "proxy_old": r["proxy"],
        "pass_full_old": r["proxy_passed"] == "True",
        "pass_full_new": cite_ok and cov_new == 1.0 and not loop,
        "cite_exact_ok": cite_ok, "loop": loop,
        "response": resp,
    })

def summarize(rs):
    return {"n_rows": len(rs),
            "labels": dict(Counter(r["label"] for r in rs)),
            "old": {"sans": stats(rs, "proxy_old", "sans"), "avec": stats(rs, "proxy_old", "avec")},
            "new": {"sans": stats(rs, "proxy_new", "sans"), "avec": stats(rs, "proxy_new", "avec")}}

ALL = out_rows
NOEXC = [r for r in out_rows if not r["excluded"]]
report = {
    "note": "proxy_old = fact_overlap>=0.5 (CSV). proxy_new = toutes parties couvertes (proxy_fixed.py). Labels inchangés (labels.py v2).",
    "pool_all_105": summarize(ALL),
    "pool_excluding_2_cases": summarize(NOEXC),
    "per_candidate_all": {c: summarize([r for r in ALL if r["cand"] == c]) for c in CANDS},
    "per_candidate_excluding": {c: summarize([r for r in NOEXC if r["cand"] == c]) for c in CANDS},
    "tri_distribution_new_excluding": {c: dict(Counter(r["tri_new"] for r in NOEXC if r["cand"] == c)) for c in CANDS},
    "changed_verdicts": [
        {"cand": r["cand"], "id": r["id"], "label": r["label"], "old": r["proxy_old"], "new": r["proxy_new"],
         "coverage_new": r["coverage_new"], "response": r["response"][:160]}
        for r in ALL if r["proxy_old"] != r["proxy_new"]],
    "gold_changed_ids": sorted({r["id"] for r in ALL if r["gold_facts_changed"]}),
    "full_pass_old_vs_new_pool": {"old": sum(r["pass_full_old"] for r in ALL), "new": sum(r["pass_full_new"] for r in ALL)},
}
json.dump(report, open(os.path.join(ROOT, "proxy_calibration_v3.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# cases_reranked.csv : classement par candidat (hors cas exclus) + toutes lignes
cols = ["cand", "id", "lang", "label", "proxy_old", "proxy_new", "tri_new", "coverage_new",
        "pass_full_old", "pass_full_new", "excluded", "gold_facts_changed", "note"]
with open(os.path.join(ROOT, "cases_reranked.csv"), "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in sorted(ALL, key=lambda r: (r["cand"], r["excluded"], r["id"])):
        w.writerow(r)

print(json.dumps({k: report[k] for k in ["pool_all_105", "pool_excluding_2_cases", "tri_distribution_new_excluding", "gold_changed_ids", "full_pass_old_vs_new_pool"]}, ensure_ascii=False, indent=1))
print("\nCHANGED:")
for c in report["changed_verdicts"]:
    print(c["cand"], c["id"], "label", c["label"], "old", c["old"], "->new", c["new"], "cov", c["coverage_new"])
