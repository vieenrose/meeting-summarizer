import json, sys
sys.path.insert(0, '/home/luigi/.cache/v8_exp2b')
from labels import L
from collections import Counter
rows = [json.loads(l) for l in open('/home/luigi/.cache/v8_exp2b/cases.jsonl')]
for r in rows:
    lab, note = L[r['id']][r['cand']]
    r['label'] = lab; r['note'] = note
    r['proxy'] = 'C' if r['proxy_fact_ok'] else 'I'   # proxy verdict on fact_overlap >= 0.5
    r['agree'] = (r['proxy'] == lab)
def kappa(pairs):
    n = len(pairs)
    if n == 0: return None
    cats = ['C', 'I']
    po = sum(1 for a, b in pairs if a == b) / n
    pe = 0.0
    for c in cats:
        pa = sum(1 for a, _ in pairs if a == c) / n
        pb = sum(1 for _, b in pairs if b == c) / n
        pe += pa * pb
    return (po - pe) / (1 - pe) if pe < 1 else 1.0
def stats(rs, mode):
    # mode 'sans': drop U; 'avec': U coded I (not justifiable as correct)
    pairs = []
    for r in rs:
        lab = r['label']
        if mode == 'sans':
            if lab == 'U': continue
        else:
            if lab == 'U': lab = 'I'
        pairs.append((r['proxy'], lab))
    n = len(pairs)
    raw = sum(1 for a, b in pairs if a == b) / n if n else None
    return {'n': n, 'raw_agreement_pct': round(100 * raw, 1) if raw is not None else None,
            'kappa': round(kappa(pairs), 3) if n else None}
out = {'per_candidate': {}, 'pool': {}}
for cand in ['day4c', 'day4d', 'day4e', 'day4f', 'day4g']:
    rs = [r for r in rows if r['cand'] == cand]
    out['per_candidate'][cand] = {
        'label_counts': dict(Counter(r['label'] for r in rs)),
        'proxy_pass_count': sum(1 for r in rs if r['proxy'] == 'C'),
        'divergent_cases': sum(1 for r in rs if (not r['agree']) and r['label'] != 'U'),
        'incertain_cases': sum(1 for r in rs if r['label'] == 'U'),
        'sans_incertain': stats(rs, 'sans'),
        'avec_incertain_as_incorrect': stats(rs, 'avec')}
out['pool'] = {
    'label_counts': dict(Counter(r['label'] for r in rows)),
    'proxy_pass_count': sum(1 for r in rows if r['proxy'] == 'C'),
    'divergent_cases': sum(1 for r in rows if (not r['agree']) and r['label'] != 'U'),
    'incertain_cases': sum(1 for r in rows if r['label'] == 'U'),
    'sans_incertain': stats(rows, 'sans'),
    'avec_incertain_as_incorrect': stats(rows, 'avec')}
# divergence breakdown (pool, sans U)
div = Counter()
for r in rows:
    if r['label'] == 'U' or r['agree']: continue
    div[('proxy FAIL / label OK' if r['proxy'] == 'I' else 'proxy PASS / label KO')] += 1
out['pool']['divergence_direction'] = dict(div)
json.dump(out, open('/home/luigi/.cache/v8_exp2b/proxy_calibration_v2.json', 'w'), ensure_ascii=False, indent=1)
with open('/home/luigi/.cache/v8_exp2b/cases_labeled.csv', 'w') as f:
    cols = ['cand', 'set', 'id', 'lang', 'question', 'gold_indices', 'gold_facts', 'cites', 'cite_exact_ok', 'fact_overlap', 'proxy_fact_ok', 'proxy_passed', 'label', 'proxy', 'agree', 'note', 'response']
    f.write(','.join(cols) + '\n')
    import csv
    w = csv.writer(f)
    for r in rows:
        w.writerow([json.dumps(r[c], ensure_ascii=False) if isinstance(r[c], (list, dict)) else r[c] for c in cols])
print(json.dumps(out, ensure_ascii=False, indent=1))
