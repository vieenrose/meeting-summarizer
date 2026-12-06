# Manual per-case labels (Haiku, Exp-2b). Rules in DAY4I_PROXY_SHEET.md.
# label: C = correct, I = incorrect, U = incertain. note: short reason.
OK = ('C', '')
L = {
 'Q1_single_msdev': {c: OK for c in ['day4c','day4d','day4e','day4f','day4g']},
 'Q2_single_ali20': {c: OK for c in ['day4c','day4d','day4e','day4f','day4g']},
 'Q3_single_q12': {c: OK for c in ['day4c','day4d','day4e','day4f','day4g']},
 'Q4_twohop_q12_crosswin': {
   'day4c': ('C', 'b: 須在同一個空品區 (lexical)'), 'day4d': ('C', 'b: 不得抵換, 空品部位 (synonymes)'),
   'day4e': ('C', 'b: 不得抵換, 須於 (lexical)'), 'day4f': ('U', 'a: 共同建前瞻 (立/置 absent, terme tronqué); b: 須於'),
   'day4g': ('C', 'b: 須於 (lexical)')},
 'Q5_twohop_msdev_crossmeet': {c: OK for c in ['day4c','day4d','day4e','day4f','day4g']},
 'Q6_twohop_q12_traffic': {c: ('C', 'nom OK; 董事長 non reformulé') for c in ['day4c','day4d','day4e','day4f','day4g']},
 'Q10_en_crosslingual': {
   'day4c': ('I', 'valeur fausse: 205 billion (gold 25 billion); proxy passe grâce au fact 30 days'),
   'day4d': ('C', '25 billion US = 250億美元 (nombre)'), 'day4e': ('C', '25 billion US = 250億美元 (nombre)'),
   'day4f': ('C', '250億美元 dans réponse EN (langue hors justesse)'), 'day4g': ('C', '250億美元 dans réponse EN (langue hors justesse)')},
 'dev20_zh_s_01': {'day4c': OK, 'day4d': ('C', '10億 = 十億 (nombre)'), 'day4e': OK, 'day4f': OK, 'day4g': OK},
 'dev20_zh_s_02': {c: ('U', 'gold 6310 ≠ transcript 六千三百一 (=6301): référence douteuse') for c in ['day4c','day4d','day4e','day4f','day4g']},
 'dev20_zh_s_03': {c: OK for c in ['day4c','day4d','day4e','day4f','day4g']},
 'dev20_zh_s_04': {
   'day4c': OK, 'day4d': OK, 'day4e': ('U', '設評點 ≠ 設節點查核 (sens proche, pas identique)'), 'day4f': OK, 'day4g': OK},
 'dev20_zh_s_05': {
   'day4c': ('I', 'fausse abstention (30.211 dans transcript)'), 'day4d': OK,
   'day4e': ('C', '30.211億 (元 omis, 億 présent: toléré)'), 'day4f': ('I', 'unité omise: 30.211 sans 億'),
   'day4g': ('I', 'fausse abstention')},
 'dev20_zh_s_06': {'day4c': OK, 'day4d': ('C', '個人自理 = 自己承擔 (synonyme)'), 'day4e': ('C', '個人自付 = 自己承擔 (synonyme)'), 'day4f': ('C', '個人自付 (synonyme)'), 'day4g': OK},
 'dev20_zh_s_07': {
   'day4c': OK, 'day4d': OK, 'day4e': ('U', '臨場抽 sans objet (多套試題 absent)'), 'day4f': OK,
   'day4g': ('I', 'fausse abstention')},
 'dev20_zh_2h_01': {c: ('U', 'partie 1 OK (租); partie 2: gold cite [6] n appuie pas 接受 (excerpt 6 = sortie du personnel)') for c in ['day4c','day4d','day4e','day4f','day4g']},
 'dev20_zh_2h_02': {
   'day4c': OK, 'day4d': ('I', 'unité omise: 40 sans GW (3200兆 OK)'), 'day4e': ('I', 'unité omise: 40 sans GW'),
   'day4f': ('I', 'unité omise: 40 sans GW'), 'day4g': ('I', 'unité omise: 40 sans GW')},
 'dev20_zh_2h_03': {
   'day4c': ('I', 'valeur absente: 兆餘元 (pas de nombre)'), 'day4d': ('C', '2.5兆 = 二點五兆; 收錯帳 ≡ 收錯賬 (nombre/graphie)'),
   'day4e': ('C', '2.5兆 = 二點五兆 (nombre/graphie)'), 'day4f': ('C', '2.5兆 (nombre)'), 'day4g': ('C', '2.5兆 (nombre)')},
 'dev20_zh_2h_04': {c: ('C', '往返 = 來回 (synonyme)' if c in ['day4d','day4e'] else '') for c in ['day4c','day4d','day4e','day4f','day4g']},
 'dev20_zh_2h_05': {c: OK for c in ['day4c','day4d','day4e','day4f','day4g']},
 'dev20_en_ans_01': {c: ('I', 'fausse abstention: excerpt [4] S2 (6:15) répond') for c in ['day4c','day4d','day4e','day4f','day4g']},
 'dev20_en_ans_02': {
   'day4c': ('U', 'five three / five four: 5300/5400 en lecture anglaise ambiguë'),
   'day4d': ('I', 'borne basse fausse: 5350 (gold 5300)'), 'day4e': OK, 'day4f': OK, 'day4g': OK},
}
