#!/usr/bin/env bash
# 2026-11-06 run the judge pass once the teacher-DPO chain (pid $1) has ended and released the GPUs.
cd /home/luigi/meeting-summarizer
while kill -0 $1 2>/dev/null; do sleep 60; done
exec bash scripts/q38_synth_judge.sh
