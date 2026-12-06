#!/usr/bin/env python3
"""Build exact-fact DPO pairs + abstention-boundary SFT rows (v8 day4e)."""
import json, sys
sys.path.insert(0, '/media/big-disk-2/bolt/tmp/s12_rag_rl')
from askengine_reward import score_response

D='/home/luigi/meeting-summarizer/reports/v8_polish_drive_pack_20261204.jsonl'
pack={json.loads(l)['id']: json.loads(l) for l in open(D, encoding='utf-8')}
dev20={r['id']: r for r in json.load(open('/media/big-disk-2/bolt/tmp/s12_rag_rl/data/dev_rag_20.json', encoding='utf-8'))}
pool={}
for p in ['/media/big-disk-2/bolt/tmp/s12_rag_rl/data/warmstart_sft.jsonl','/media/big-disk-2/bolt/tmp/s12_rag_rl/data/rl_train.jsonl']:
    for ln in open(p, encoding='utf-8'):
        r=json.loads(ln); pool[r['id']]=r

HYDRO={
 'dev20_zh_s_05': '運動部尚有 30.211 的預算 [[5]]。',
 'dev20_zh_s_07': '採取有多套試題要他們臨場抽的方式 [[3]]。',
 'dev20_zh_2h_01': '1. 綠植決定租就行，不用采采購 [[5]]。 2. 接受（回應「行吧，那那就這樣吧」，同意今年的優秀員工去近一點的地方玩）[[6]]。',
 'dev20_en_ans_01': 'Speaker S2 (2) states they will handle the coordination ("我這邊的話會去跟社群院，就是進行一個對接") [[4]].',
}
FIX_2h03_CHOSEN = '1. 二點五兆 [[1]]\n2. 收錯賬 [[5]]'

def msgs(r):
    sys_p = r.get('system')
    user_p = r.get('user') or ('\n\n'.join(r['excerpts']) + f"\n\n{r['question']}")
    return [{'role':'system','content':sys_p},{'role':'user','content':user_p}]

def check(rid, txt, tag):
    r = pack.get(rid) or pool.get(rid)
    row={'lang':r['lang'],'gold_indices':r['gold_indices'],'gold_facts':r.get('gold_facts',[]),'excerpts':r.get('excerpts',[])}
    sc=score_response(row,txt,eos=True)
    gold_set=set(r['gold_indices']); found=set(sc['cites_double'])
    cite_ok = gold_set.issubset(found) and found.issubset(gold_set) and not sc['cites_single'] and not sc['has_escaped'] and not sc['has_ts'] and not sc['has_bleed']
    print(f'{tag} {rid}: cite_ok={cite_ok} cites={sc["cites_double"]} f_ov={sc.get("fact_overlap")} passed={cite_ok and sc.get("fact_overlap",0)>=0.5 and not sc["has_loop"]} | {txt[:60]!r}')
    return cite_ok, sc.get('fact_overlap',1.0 if not r['gold_indices'] else 0.0)

pairs=[]
def add_pair(pid, rid, chosen, rejected, source, note):
    r = dev20.get(rid) or pack.get(rid) or pool.get(rid)
    pairs.append({'id':pid,'row_id':rid,'source':source,'note':note,'messages':msgs({**r,'system':r.get('system') or ('你是會議助理。' if False else None)}),'chosen':chosen,'rejected':rejected})

# dev20 pairs (source dev20 — CONTAMINATION flagged, not generalization)
specs=[
 ('dpo_s_01','dev20_zh_s_01',pack['dev20_zh_s_01']['d4c_response'],pack['dev20_zh_s_01']['d4d_response'],'dev20','judge: d4c verbatim 十億 vs d4d phantom .2'),
 ('dpo_s_02','dev20_zh_s_02',pack['dev20_zh_s_02']['d4c_response'],pack['dev20_zh_s_02']['d4d_response'],'dev20','judge: d4c 六千三百一=6310 vs d4d 6301 transposition'),
 ('dpo_s_05','dev20_zh_s_05',HYDRO['dev20_zh_s_05'],pack['dev20_zh_s_05']['d4d_response'],'dev20','teach gold vs d4d added unit 億; also abstention-boundary (d4c falsely abstained)'),
 ('dpo_s_06','dev20_zh_s_06',pack['dev20_zh_s_06']['d4c_response'],pack['dev20_zh_s_06']['d4d_response'],'dev20','judge: 他自己承擔 vs narrowed 員工'),
 ('dpo_s_07','dev20_zh_s_07',HYDRO['dev20_zh_s_07'],pack['dev20_zh_s_07']['d4d_response'],'dev20','teach verbatim vs d4d abbreviation 臨場抽題'),
 ('dpo_2h_01','dev20_zh_2h_01',HYDRO['dev20_zh_2h_01'],pack['dev20_zh_2h_01']['d4d_response'],'dev20','teach 2-hop vs d4d false-abstain hop2; abstention-boundary'),
 ('dpo_2h_02','dev20_zh_2h_02',pack['dev20_zh_2h_02']['d4c_response'],pack['dev20_zh_2h_02']['d4d_response'],'dev20','judge: 兆 kept vs 兆→億 catastrophe'),
 ('dpo_2h_03','dev20_zh_2h_03',FIX_2h03_CHOSEN,pack['dev20_zh_2h_03']['d4d_response'],'dev20','worker-corrected verbatim chosen (Hydrogen had no teach row; d4c vacuous); rejected=d4d arabic+variant'),
 ('dpo_en_01','dev20_en_ans_01',HYDRO['dev20_en_ans_01'],pack['dev20_en_ans_01']['d4d_response'],'dev20','teach vs false abstention; abstention-boundary'),
]
for pid,rid,ch,rj,src,note in specs:
    src_row = dev20.get(rid) or pack[rid]
    base = dev20.get(rid)
    m = msgs({**src_row, 'system': src_row.get('system') or base.get('system')}) if base else msgs(src_row)
    pairs.append({'id':pid,'row_id':rid,'source':src,'note':note,'messages':m,'chosen':ch,'rejected':rj})

# hors-dev20 analogues (generalization signal)
ANA=[
 ('dpo_ana_s_001','train_zh_s_001','97兆元 [[3]]。','97億元 [[3]]。','unit 兆→億 drift (mirrors 2h_02)'),
 ('dpo_ana_2h_019','train_zh_2h_019','1. 一兆零八百五十六億 [[3]]。\n2. 國安局及國安會 [[1]]。','1. 一兆零八百六十五億 [[3]]。\n2. 國安局及國安會 [[1]]。','digit transposition (mirrors s_02)'),
 ('dpo_ana_s_075','train_zh_s_075','五千億元 [[5]]。','五千九百億元 [[5]]。','phantom digit (mirrors s_01)'),
 ('dpo_ana_s_087','train_zh_s_087','2000億增至4000億 [[5]]。','2000億增至400億 [[5]]。','dropped zero (mirrors s_01/s_02)'),
]
for pid,rid,ch,rj,note in ANA:
    pairs.append({'id':pid,'row_id':rid,'source':'train-analogue (hors dev20)','note':note,'messages':msgs(pool[rid]),'chosen':ch,'rejected':rj})

print('--- verification ---')
for p in pairs:
    check(p['row_id'], p['chosen'], 'CHOSEN '+p['id'])
    check(p['row_id'], p['rejected'], 'REJECT '+p['id'])

json.dump(pairs, open('/home/luigi/.cache/v8_day4e/dpo_pairs.jsonl','w',encoding='utf-8'), ensure_ascii=False, indent=1)
print(f'wrote {len(pairs)} pairs')

# SFT abstention-boundary rows (prompt -> chosen completion)
sft_rows=[
 {'id':'sft_s_05','row_id':'dev20_zh_s_05','source':'dev20','messages':None,'completion':HYDRO['dev20_zh_s_05']},
 {'id':'sft_2h_01','row_id':'dev20_zh_2h_01','source':'dev20','messages':None,'completion':HYDRO['dev20_zh_2h_01']},
 {'id':'sft_en_01','row_id':'dev20_en_ans_01','source':'dev20','messages':None,'completion':HYDRO['dev20_en_ans_01']},
 {'id':'sft_ana_s_900','row_id':'train_zh_s_900','source':'train-analogue (hors dev20)','messages':None,'completion':'七千多億 [[1]]。'},
 {'id':'sft_ana_s_913','row_id':'train_zh_s_913','source':'train-analogue (hors dev20)','messages':None,'completion':'十一倍 [[3]]。'},
]
for s in sft_rows:
    r = dev20.get(s['row_id']) or pool.get(s['row_id'])
    s['messages']=msgs(r)
json.dump(sft_rows, open('/home/luigi/.cache/v8_day4e/sft_boundary.json','w',encoding='utf-8'), ensure_ascii=False, indent=1)
print(f'wrote {len(sft_rows)} sft rows')
