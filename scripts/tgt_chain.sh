#!/usr/bin/env bash
# 2026-11-11 v2 targets (hard 6-topic / length limit) on Go + q38, then rows + Spark SFT rdsft4q on GPU0 (spark_rd_sft2p.sh recipe).
cd ~/meeting-summarizer; export RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500; P=()
for s in aishell4:data/aishell4/transcripts alimeeting:data/alimeeting/transcripts ivod:data/v2/transcripts moneyshow:data/moneyshow/transcripts; do IFS=: read D TR <<< "$s"
  python3 eval/tgt_go.py data/split_rdb_$D.json $TR data/qa_pool/$D runs/tgt/$D --parallel 12 > logs/tgt_go_$D.log 2>&1 & P+=($!)
  python3 eval/tgt_go.py data/split_rdb_$D.json $TR data/qa_pool/$D runs/tgtq/$D --parallel 2 --model q38 --url http://127.0.0.1:8791/v1/chat/completions > logs/tgt_q38_$D.log 2>&1 & P+=($!); done
for p in "${P[@]}"; do wait $p; done; echo "TGT DONE $(date +%H:%M)"
for D in moneyshow ivod alimeeting aishell4; do ln -sfn ../tgt/$D runs/student/tgtgo-$D-s0raw; ln -sfn ../tgt/$D runs/student/tgtgo-$D-s0-clean; ln -sfn ../tgtq/$D runs/student/tgtgo-$D-s1raw; ln -sfn ../tgtq/$D runs/student/tgtgo-$D-s1-clean; done
python3 distill/build_rd_rows2.py --plan --prefix tgtgo --k 2 --out data/spark_rdsft4q_rows.jsonl
scripts/spark_rd_sft2p.sh rdsft4q tgtgo
