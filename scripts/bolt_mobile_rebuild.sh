#!/usr/bin/env bash
# 2026-11-15: rebuild Bolt mobile base (GPU0) for the app engine measurement: download BF16, restore mobile4-tf, run bolt_mobile_base.sh.
cd ~/meeting-summarizer; L=logs/bolt_rebuild.log
mkdir -p /media/big-disk-2/bolt
[ -d /dev/shm/mobile4-tf ] || cp -r /media/big-disk-2/shm_archive_20261103/mobile4-tf /dev/shm/ >> $L 2>&1
/home/luigi/.local/bin/hf download nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 --local-dir /media/big-disk-2/bolt/bf16 >> $L 2>&1 || { echo "download failed" >> $L; exit 1; }
bash scripts/bolt_mobile_base.sh >> $L 2>&1
echo "BOLT REBUILD DONE $(date +%H:%M)" >> $L
