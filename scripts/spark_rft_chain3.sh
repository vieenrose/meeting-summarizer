#!/usr/bin/env bash
# 2026-11-09 overnight: after "rft2 DONE", pick the best arm among rft1 epoch 1 and rft2 epochs 0/1 (lowest mean q38 contradicted %
# over msdev/q12/ali20, mean coverage >= spl2000 - 0.03) and launch rft3 (coverage bonus 30) from it.
cd ~/meeting-summarizer; R=reports/spark_rft.txt; W=/media/big-disk-2/spark
until grep -q "rft2 DONE" $R; do grep -qE "rft2.*failed|q38 died|server died|rows failed|SFT failed" $R && { echo "$(date +%m-%d\ %H:%M) chain3: rft2 failed, rft3 not launched" >> $R; exit 1; }; sleep 300; done
A=$(python3 - <<'PY'
import re
L = open("reports/spark_rft.txt", encoding="utf-8").read().splitlines()
def get(pre, tag, pat):
    v = [float(m.group(1)) for d in ("msdev", "q12", "ali20") for l in L if l.startswith(f"{pre}runs/student/{tag}-{d}:") and (m := re.search(pat, l))]
    return sum(v) / len(v) if len(v) == 3 else None
bcov = (.78 + .69 + .89) / 3
arms = [(get("q38judge ", t, r"contradicted (\d+)%"), t, get("", t, r"coverage ([\d.]+)")) for t in ("rft11", "rft20", "rft21")]
ok = [a for a in arms if a[0] is not None and a[2] is not None and a[2] >= bcov - 0.03]
print(f"chain3 arms {arms}", file=open("reports/spark_rft.txt", "a"))
print(min(ok)[1] if ok else "rft11")
PY
)
echo "$(date +%m-%d\ %H:%M) chain3: rft3 from $A" >> $R
bash scripts/spark_rft3.sh rft3 $W/merged-$A $W/spark-$A.gguf > logs/spark_rft3.out 2>&1
