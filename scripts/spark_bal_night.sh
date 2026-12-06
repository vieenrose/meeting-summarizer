#!/usr/bin/env bash
cd ~/meeting-summarizer; until grep -q 'PILOT DONE' reports/spark_bal_pilot.txt; do sleep 30; done; sleep 10
bash scripts/spark_bal_arm.sh balns; bash scripts/spark_bal_arm.sh balnt; echo NIGHT DONE >> reports/spark_bal_arms.txt
