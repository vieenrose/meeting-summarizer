#!/usr/bin/env bash
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
until [ -s reports/synthdev/tx_p500f1-syn-s1.json ]; do sleep 60; done
python3 eval/judge_bake.py
