#!/usr/bin/env bash
# 2026-11-10 stage D pilot: targets from teacher notes (rdt4) and control = student sentences only at the unified length (rdt4c).
cd ~/meeting-summarizer
for t in rdt4 rdt4c; do N=""; [ $t = rdt4 ] && N="--notes ivod:runs/v2/w4000 moneyshow:runs/v2/moneyshow"
python3 distill/rd_regroup.py --union --limit ${LIM:-24} --out-prefix $t --len-a 800 --len-b 500 --split-prefix data/split_rdb_ $N --specs ivod:data/v2/transcripts moneyshow:data/moneyshow/transcripts; done
echo D0 BUILD DONE
