#!/usr/bin/env bash
# 2026-11-09 user: launch rft2 automatically after rft1. Waits for "rft1 DONE", picks the best rft1 epoch on the local 27B judge
# (mean contradicted % over msdev/q12/ali20) and launches rft2 from it only if it beats the spl2000 control (same judge)
# and mean coverage drops <= 0.03 vs spl2000 (.78/.69/.89).
cd ~/meeting-summarizer; R=reports/spark_rft.txt; W=/media/big-disk-2/spark
until grep -q "rft1 DONE" $R; do grep -qE "rft1.*failed|q38 died|server died" $R && { echo "$(date +%m-%d\ %H:%M) chain: rft1 failed, rft2 not launched" >> $R; exit 1; }; sleep 300; done
E=$(python3 - <<'PY'
import re
L = open("reports/spark_rft.txt", encoding="utf-8").read().splitlines()
def contr(tag):
    v = [float(m.group(1)) for d in ("msdev", "q12", "ali20") for l in L if l.startswith(f"q38judge runs/student/{tag}-{d}:") and (m := re.search(r"contradicted (\d+)%", l))]
    return sum(v) / len(v) if len(v) == 3 else None
def cov(tag):
    v = [float(m.group(1)) for d in ("msdev", "q12", "ali20") for l in L if l.startswith(f"runs/student/{tag}-{d}:") and (m := re.search(r"coverage ([\d.]+)", l))]
    return sum(v) / len(v) if len(v) == 3 else None
base = contr("spl2000"); bcov = (.78 + .69 + .89) / 3
arms = [(contr(f"rft1{e}"), e, cov(f"rft1{e}")) for e in (0, 1)]
arms = [a for a in arms if a[0] is not None and a[2] is not None]
ok = [a for a in arms if base is not None and a[0] < base and a[2] >= bcov - 0.03]
print(f"control {base} arms {arms}", file=open("reports/spark_rft.txt", "a"))
print(min(ok)[1] if ok else "none")
PY
)
[ "$E" = none ] && { echo "$(date +%m-%d\ %H:%M) chain: rft1 does not beat spl2000, rft2 not launched" >> $R; exit 0; }
echo "$(date +%m-%d\ %H:%M) chain: rft2 from rft1 epoch $E" >> $R
bash scripts/spark_rft2.sh rft2 $W/merged-rft1$E $W/spark-rft1$E.gguf > logs/spark_rft2.out 2>&1
