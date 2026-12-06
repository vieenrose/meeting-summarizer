#!/usr/bin/env bash
# When the thinking-off run is done, turn GPU0 into a second thinking server and work the list from the end.
cd /home/luigi/meeting-summarizer
until [ $(ls runs/student/ja-bonsai2-off 2>/dev/null | wc -l) -ge 38 ] && ! pgrep -f "journal_agent.py --urls http://127.0.0.1:8090/v1 --parallel 2 --out" >/dev/null; do sleep 120; done
kill $(cat logs/bonsai_off.pid); sleep 20
B=~/Bonsai-demo/bin/cuda
CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=$B nohup $B/llama-server -m /home/luigi/Bonsai-demo/models/bonsai2-gguf/27B/Ternary-Bonsai-2-27B-PTQ1_0.gguf -ngl 99 -c 65536 -np 2 --jinja --reasoning-format deepseek   --reasoning-budget 768 --reasoning-budget-message "思考時間已到，請直接輸出動作。" --port 8090 --alias bonsai > logs/bonsai_think0.log 2>&1 &
echo $! > logs/bonsai_off.pid
until curl -sf localhost:8090/health >/dev/null; do sleep 10; done
REV=$(python3 -c "import json;print(' '.join(reversed(json.load(open('data/split_v2.json'))['heldout'])))")
python3 eval/journal_agent.py --urls http://127.0.0.1:8090/v1 --parallel 2 --think 768 --only $REV --out runs/student/ja-bonsai2-think > logs/ja_think_rev.log 2>&1
echo BOOST DONE
