#!/usr/bin/env python3
"""Per-meeting table of Bolt pool samples: MCQ (non-trap), contradiction, length, padding defects.
usage: pool_table.py OUT.json SEED [SEED ...]   (long IVOD meetings come from the 60k-truncated set)"""
import json, os, re, sys, collections, statistics as st
L = set(json.load(open('data/split_rdb_ivodL60k.json'))['heldout'])
DOM = {'moneyshow': ['moneyshow'], 'ivod': ['ivod', 'ivodL60k'], 'alimeeting': ['alimeeting'], 'aishell4': ['aishell4']}
PAD = re.compile(r'<[a-z_|]*\|>|_{4,}|字數|篇幅|為符合|為了符合|補充說明：無|（無）{2,}|(.{6,})\1{2,}')
def load(S, D):
    out = {}
    for sub in DOM[D]:
        C = f'pool-bolt4gbt5s{S}-{sub}'
        if not os.path.exists(f'reports/pool_mcq/{C}.json'): continue
        for x in json.load(open(f'reports/pool_mcq/{C}.json'))['rows']:
            if sub == 'ivod' and x['id'] in L: continue
            v = [a for a, t in zip(x['v'], x['trap']) if not t]
            th = [[a for a, t, s in zip(x['v'], x['trap'], x['slice']) if not t and s == k] for k in range(3)]
            p = f'runs/student/{C}/{x["id"]}.json'
            txt = (json.load(open(p)).get('prose') or '') if os.path.exists(p) else ''
            out[x['id']] = dict(dom=D, seed=S, mcq=sum(v) / max(1, len(v)), nq=len(v), thirds=[sum(t) / len(t) if t else None for t in th],
                                trap_false=sum(1 for a, t in zip(x['v'], x['trap']) if t and a), chars=x.get('chars', 0), pad=bool(PAD.search(txt)), sup=0, con=0, uns=0, path=p)
        if os.path.exists(f'reports/pool_contr/{C}.json'):
            for x in json.load(open(f'reports/pool_contr/{C}.json'))['rows']:
                if x['id'] in out and not (sub == 'ivod' and x['id'] in L):
                    k = {'supported': 'sup', 'contradicted': 'con', 'unsupported': 'uns'}.get(x['verdict'])
                    if k: out[x['id']][k] += 1
    return out
tab = collections.defaultdict(dict)
seeds = [int(s) for s in sys.argv[2:]]
for D in DOM:
    per = {S: load(S, D) for S in seeds}
    ids = sorted(set().union(*[set(p) for p in per.values()]))
    for i in ids: tab[i] = {S: per[S][i] for S in seeds if i in per[S]}
    line = []
    for S in seeds:
        r = [x for x in per[S].values()]
        if not r: continue
        ok = [x for x in r if x['chars']]
        j = sum(x['sup'] + x['con'] + x['uns'] for x in r) or 1
        line.append(f"s{S} n={len(r)} empty={len(r)-len(ok)} mcq={sum(x['mcq']*x['nq'] for x in r)/sum(x['nq'] for x in r):.3f} contr={sum(x['con'] for x in r)/j:.3f} con/mtg={sum(x['con'] for x in r)/len(r):.1f} pad={sum(x['pad'] for x in ok)/max(1,len(ok)):.2f}")
    m = [[tab[i][S]['mcq'] for S in seeds if S in tab[i] and tab[i][S]['chars']] for i in ids]; m = [x for x in m if len(x) > 1]
    c = [[tab[i][S]['con'] for S in seeds if S in tab[i] and tab[i][S]['chars']] for i in ids]; c = [x for x in c if len(x) > 1]
    print(D, '|', ' | '.join(line))
    print(f"   per-meeting mcq mean {st.mean(st.mean(x) for x in m):.3f} best {st.mean(max(x) for x in m):.3f} worst {st.mean(min(x) for x in m):.3f} | contradicted mean {st.mean(st.mean(x) for x in c):.1f} best {st.mean(min(x) for x in c):.1f} worst {st.mean(max(x) for x in c):.1f}")
json.dump(tab, open(sys.argv[1], 'w'), ensure_ascii=False)
