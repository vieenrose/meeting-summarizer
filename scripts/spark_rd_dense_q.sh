#!/bin/bash
# 2026-11-10 runs the dense-meeting length arms on the rdsft2 epoch-1 eval server (8797) while scripts/spark_rd_sft2.sh evaluates it.
cd ~/meeting-summarizer
until curl -sf localhost:8797/v1/models 2>/dev/null | grep -q "rdsft21" && curl -sf localhost:8791/v1/models >/dev/null; do sleep 30; kill -0 2931376 2>/dev/null || exit 1; done
echo "-- rdsft2 epoch 1 (Q4) + grammar, $(date -u +%H:%M)" >> reports/spark_rddense.txt
PORT=8797 PFX=rdsft21 bash scripts/spark_rd_dense.sh "x15|RD_LEN_SCALE=1.5|msdev" "x20|RD_LEN_SCALE=2.0|msdev" "ad|RD_HI_EXTRA=8|msdev ali20"
curl -sf localhost:8797/v1/models | grep -q "rdsft21" || echo "WARNING server changed during the dense arms" >> reports/spark_rddense.txt
