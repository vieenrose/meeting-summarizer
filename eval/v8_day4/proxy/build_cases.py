# Joins check_ab rows (day4c..g) with query definitions (question, gold_facts) -> cases.jsonl
import json, re, sys
H = '/home/luigi/.cache/v8_exp1a/harness/'
CAND = {'day4c': '/home/luigi/.cache/v8_day4c/day4c_check_ab.json',
        'day4d': '/home/luigi/.cache/v8_day4d/day4d_check_ab.json',
        'day4e': '/home/luigi/.cache/v8_day4e/day4e_check_ab.json',
        'day4f': '/home/luigi/.cache/v8_day4f/day4f_check_ab.json',
        'day4g': '/home/luigi/.cache/v8_day4g/day4g_check_ab.json'}
dev = {q['id']: q for q in json.load(open(H + 'dev_rag_20.json'))}
b11 = {q['id']: q for q in json.load(open(H + 'g1f1sp_title_rag_check.json'))['check_b']}
def fact_overlap(resp, gold_facts):
    if not gold_facts: return 1.0
    low = resp.lower(); hits = 0
    for f in gold_facts:
        alts = [a.strip() for a in f.split('/') if a.strip()]
        if any(a.lower() in low for a in alts): hits += 1
    return hits / len(gold_facts)
out = []
for cand, path in CAND.items():
    d = json.load(open(path))
    for setname, qset in (('check_b_11', b11), ('check_b_20', dev)):
        for r in d[setname]['rows']:
            q = qset[r['id']]
            gi = r['gold_indices']
            gf = q.get('gold_facts', q.get('expected_facts', []))
            if not gi:  # abstention, not in the answerable set
                continue
            resp = r['response']
            cites = sorted(set(int(x) for x in re.findall(r'\[\[(\d+)\]\]', resp)))
            fo = fact_overlap(resp, gf)
            out.append({'cand': cand, 'set': setname, 'id': r['id'], 'lang': r['lang'],
                        'question': q.get('question', ''), 'gold_indices': gi, 'gold_facts': gf,
                        'response': resp, 'cites': cites,
                        'cite_exact_ok': set(cites) == set(gi),
                        'fact_overlap': round(fo, 3), 'proxy_fact_ok': fo >= 0.5,
                        'proxy_passed': bool(r['passed'])})
with open('/home/luigi/.cache/v8_exp2b/cases.jsonl', 'w') as f:
    for o in out: f.write(json.dumps(o, ensure_ascii=False) + '\n')
print(len(out), 'rows')
