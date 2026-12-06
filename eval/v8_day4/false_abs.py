import json, re, csv, sys
CANDS = {
 "day4c": "/home/luigi/.cache/v8_day4c/day4c_check_ab.json",
 "day4d": "/home/luigi/.cache/v8_day4d/day4d_check_ab.json",
 "day4e": "/home/luigi/.cache/v8_day4e/day4e_check_ab.json",
 "day4f": "/home/luigi/.cache/v8_day4f/day4f_check_ab.json",
 "day4g": "/home/luigi/.cache/v8_day4g/day4g_check_ab.json",
}
NOMENTION = re.compile(r"沒有提到|未提及|找不到|未提到|沒有提及|並未提到|没有提到|未提供|沒有相關|not mentioned|no mention|do not mention|does not mention|doesn't mention|not stated|not provided|do not contain|not discussed", re.I)
CITE = re.compile(r"\[\[\s*\d+\s*\]\]")
rows_out = []
for cand, path in CANDS.items():
    d = json.load(open(path, encoding="utf-8"))
    for bk in ("check_b_11", "check_b_20"):
        b = d.get(bk, {})
        rows = b.get("rows", [])
        if not rows:
            rows_out.append((cand, bk, "NON RECUPERABLE (no rows)"))
            continue
        ans = [r for r in rows if r.get("gold_indices")]
        abs_ = [r for r in rows if not r.get("gold_indices")]
        fa = [r for r in ans if not CITE.search(r.get("response","") or "") and NOMENTION.search(r.get("response","") or "")]
        fa_nocite = [r for r in ans if not CITE.search(r.get("response","") or "")]
        abs_clean = [r for r in abs_ if NOMENTION.search(r.get("response","") or "") and not CITE.search(r.get("response","") or "")]
        rows_out.append(dict(cand=cand, set=bk, answerable=len(ans), false_abst=len(fa), false_abst_rate=round(len(fa)/len(ans),3) if ans else None,
            no_cite_any=len(fa_nocite), abs_total=len(abs_), abs_clean=len(abs_clean),
            fa_ids=[r["id"] for r in fa]))
for r in rows_out: print(r)
json.dump(rows_out, open("/home/luigi/.cache/v8_exp1a/false_abs_raw.json","w"), ensure_ascii=False, indent=1)
