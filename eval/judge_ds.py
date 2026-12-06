#!/usr/bin/env python3
"""Decision-judge dataset from existing q38 (thinking) MCQ answers: one row per (summary, question) with q38's letter.
usage: judge_ds.py OUT_PREFIX  -> OUT_PREFIX.train.jsonl / .test.jsonl (split by meeting, test = every 5th meeting per domain)"""
import json, os, re, sys, glob, collections, hashlib
rows = []; seen = collections.Counter()
for f in sorted(glob.glob('reports/pool_mcq/*.json')):
    r = json.load(open(f)); C = r['candidate']; D = C.rsplit('-', 1)[-1]
    if D == 'ivodL': continue
    qa = f'data/qa_salpool_mcq2/{D}'
    if not os.path.isdir(qa): continue
    for x in r['rows']:
        if 'answers' not in x or not x.get('chars'): continue
        p = f'{C}/{x["id"]}.json'
        if not os.path.exists(p): continue
        s = json.load(open(p)); s = s.get('prose') or s.get('display') or s.get('raw') or ''
        qs = json.load(open(f'{qa}/{x["id"]}.json'))['questions']
        if len(qs) != len(x['answers']): continue
        for q, a in zip(qs, x['answers']):
            if a not in 'ABCDE' or not a: continue
            rows.append(dict(id=x['id'], dom=D.replace('L60k', ''), cand=os.path.basename(C), s=s, q=q['q'], options=q['options'], key=q['key'], trap=bool(q.get('trap')), y=a))
ids = collections.defaultdict(set)
for r in rows: ids[r['dom']].add(r['id'])
test = {i for d, v in ids.items() for k, i in enumerate(sorted(v, key=lambda z: hashlib.md5(z.encode()).hexdigest())) if k % 5 == 0}
tr = [r for r in rows if r['id'] not in test]; te = [r for r in rows if r['id'] in test]
for n, x in (('train', tr), ('test', te)):
    with open(f'{sys.argv[1]}.{n}.jsonl', 'w') as o:
        for r in x: o.write(json.dumps(r, ensure_ascii=False) + '\n')
    c = collections.Counter(r['y'] for r in x); k = collections.Counter(('E' if r['y'] == 'E' else 'ok' if r['y'] == r['key'] else 'wrong') for r in x)
    print(n, len(x), 'meetings', len({r['id'] for r in x}), 'cands', len({r['cand'] for r in x}), dict(c), dict(k), 'median chars', sorted(len(r['s']) for r in x)[len(x)//2], 'max', max(len(r['s']) for r in x))
