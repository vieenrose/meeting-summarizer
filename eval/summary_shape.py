import json,os,re,sys,statistics as S
A=re.compile(r"\[(\d+(?::\d+)+)\]"); sec=lambda t:sum(int(x)*60**i for i,x in enumerate(reversed(t.split(":"))))
tr=sys.argv[1]
for tag in sys.argv[2:]:
    d="runs/student/"+tag
    if not os.path.isdir(d): continue
    L=[];Q=[0]*4;W=[];cap=0;dup=[]
    for f in os.listdir(d):
        j=json.load(open(d+"/"+f)); p=j.get("prose") or ""
        if not isinstance(p,str): continue
        ct=(j.get("usage") or {}).get("completion_tokens",0); cap+= ct in (3000,6000)
        L.append(len(p)); ts=[sec(t) for t in re.findall(r"^\[(\d+(?::\d+)+)\]",open(tr+"/"+f[:-5]+".txt").read(),re.M)]; mx=max(ts); n=mx//300+1
        ss=[s for s in re.split(r"(?<=[。！？])",p) if s.strip()]; an=[sec(m.group(1)) for s in ss if (m:=A.search(s))]
        for t in an: Q[min(3,int(4*t/(mx+1)))]+=1
        W.append(len({t//300 for t in an if t<=mx})/n); b=[A.sub("",s).strip() for s in ss]; dup.append(1-len(set(b))/max(1,len(b)))
    s=sum(Q) or 1
    print(f"{tag:16s} n {len(L)} med {int(S.median(L))} capped {cap} dup {S.mean(dup):.2f} quarters {[round(x/s,2) for x in Q]} win5cov {S.mean(W):.2f}")
