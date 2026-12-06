#!/usr/bin/env bash
# 2026-10-25: Gemma-31B judge gone (5090s used by project-maya); user: judge with OpenCode Go beam-free through
# eval/go_proxy.py (:8710). Every arm (Bonsai one-pass 2B/4B/9B + E2B/E4B v1/v2 agent S5) re-judged with this judge
# so all numbers compare; long zh domains first. Reports: reports/judge_prose{,_tx}_beam_s5-<dom>-<arm>.json.
cd /home/luigi/meeting-summarizer; R=reports/beam_judge.txt
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
J="--judge-url http://127.0.0.1:8710/v1 --judge-model beam-free"
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
for S in "msdev data/split_msdev.json data/moneyshow/transcripts runs/v2/ms-gold-dev 10" \
         "q12 data/split_rt_quick12.json data/v2/transcripts runs/v2/w4000 13" \
         "ali20 data/split_ali20.json data/alimeeting/transcripts runs/v2/ali-gold 20"; do read P SP TR G N <<< "$S"
  for A in bonsai2b1p e2bOPD e4bOPD e2bv1 e4bv1 bonsai4b1p bonsai9b1p; do C=runs/student/s5-$P-$A
    until [ $(ls $C/*.json 2>/dev/null | wc -l) -ge $N ]; do sleep 60; done
    log "== $P $A"
    python3 eval/judge_prose.py --units --candidate $C $J --parallel 4 --split $SP --gold $G \
      --out reports/judge_prose_beam_s5-$P-$A.json 2>&1 | tail -1 | tee -a $R
    python3 eval/judge_prose_tx.py --candidate $C $J --split $SP --transcripts $TR \
      --out reports/judge_prose_tx_beam_s5-$P-$A.json 2>&1 | tail -1 | tee -a $R
  done
done
log "BEAM JUDGE DONE"
