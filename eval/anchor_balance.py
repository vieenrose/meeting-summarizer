import json,re,glob
def sec(s):
    p=[int(x) for x in s.split(':')]; v=0
    for x in p: v=v*60+x
    return v
A=re.compile(r'\[(\d+(?::\d+)+)\]')
import sys
for arm in sys.argv[1:]:
 for dom,tr in [('msdev','data/moneyshow/transcripts'),('q12','data/v2/transcripts'),('ali20','data/alimeeting/transcripts')]:
  h=[0]*4;cov=[[0,0] for _ in range(4)]; bad=tot=0
  rows=json.load(open(f'reports/coverage/{arm}-{dom}.json'))['rows']
  for r in rows:
    if 'n_points' in r:
      for i in range(1,r['n_points']+1):
        q=min(3,(i-1)*4//r['n_points']); cov[q][1]+=1; cov[q][0]+= i in r['covered']
  for f in glob.glob(f'runs/student/{arm}-{dom}/*.json'):
    sid=f.split('/')[-1][:-5]; t=A.findall(open(f'{tr}/{sid}.txt').read()); s0,s1=sec(t[0]),max(map(sec,t))
    ts=set(t)
    for a in A.findall(json.load(open(f))['prose']):
        tot+=1; x=(sec(a)-s0)/max(1,s1-s0)
        if a not in ts: bad+=1
        if 0<=x<=1: h[min(3,int(x*4))]+=1
  n=sum(h); print(arm,dom,'anchors by quarter %',[round(100*v/max(1,n)) for v in h],'coverage by point quarter',[round(c/max(1,d),2) for c,d in cov],'anchor not in tx %',round(100*bad/max(1,tot)))
