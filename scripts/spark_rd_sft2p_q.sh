#!/bin/bash
# 2026-11-10 queue for the plan arm: after rdsft2, stop the q38 that rdsft2's eval started, so that rdsft2p also trains on both GPUs.
cd ~/meeting-summarizer; R=reports/spark_rdb.txt
until grep -q "rdsft2 DONE" $R || ! kill -0 2931376 2>/dev/null; do sleep 60; done
Q=$(pgrep -f "ninfer-serve .*--port 879[1]"); [ -n "$Q" ] && kill $Q
until [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1) -lt 6000 ]; do sleep 5; done
sed -i 's/^until grep -q "rdsft2 DONE.*$/:/' scripts/spark_rd_sft2p.sh
exec bash scripts/spark_rd_sft2p.sh
