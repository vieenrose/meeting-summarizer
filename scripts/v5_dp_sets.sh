# 2026-11-16 dev+ sets (sourced by v5_dp_eval.sh / v5_dp_contr.sh): dp_set NAME -> SP (meeting split) TR (whole transcripts) QD (questionnaires or empty)
dp_set() { case $1 in
  msdev)  SP=data/split_msdev.json;        TR=data/moneyshow/transcripts;  QD=data/qa_s40_cal/msdev;;
  q12)    SP=data/split_rt_quick12.json;   TR=data/v2/transcripts;         QD=data/qa_s40_cal/q12;;
  ali20)  SP=data/split_ali20.json;        TR=data/alimeeting/transcripts; QD=data/qa_s40_cal/ali20;;
  dpivod) SP=data/v5dp/split_dpivod.json;  TR=data/v2/transcripts;         QD=;;
  dpali)  SP=data/v5dp/split_dpali.json;   TR=data/alimeeting/transcripts; QD=;;
  dpa4)   SP=data/v5dp/split_dpa4.json;    TR=data/aishell4/transcripts;   QD=;;
  tms)    SP=data/v5test/split_ms.json;    TR=data/moneyshow/transcripts;  QD=; TQD=data/v5test/qa_cal/ms;;     # frozen final test: QD empty (coverage is scored
  tivod)  SP=data/v5test/split_ivod.json;  TR=data/v2/transcripts;         QD=; TQD=data/v5test/qa_cal/ivod;;   # on the runs without lists by scripts/v5_final_test.sh)
  ta4)    SP=data/v5test/split_a4.json;    TR=data/aishell4/transcripts;   QD=; TQD=data/v5test/qa_cal/a4;;
  tali)   SP=data/v5test/split_ali.json;   TR=data/alimeeting/transcripts; QD=; TQD=data/v5test/qa_cal/ali;;
  *) echo "unknown set $1" >&2; return 1;;
esac; }
