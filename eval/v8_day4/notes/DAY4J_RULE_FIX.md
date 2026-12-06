# DAY4J — Correction de la règle de justesse (Exp-3)

Statut : TERMINÉ, **porte NON franchie** (seuils 92 % / 0,85 non atteints).

## Livrables (`~/.cache/v8_exp3/`)
- `DAY4J_RULE_FIX.md` (ce fichier)
- `harness/proxy_fixed.py` — proxy corrigé (normalisation nombres, unité, synonymes, « toutes les parties »)
- `harness/tests_proxy.py` — 24 tests unitaires, tous passés (`python3 -I tests_proxy.py`)
- `harness/calibrate_v3.py` — re-échelonnage des 105 cas
- `proxy_calibration_v3.json`, `cases_reranked.csv`
- `data/dev_rag_20.json` (copie corrigée), `data/cases_labeled.csv` (copie d'entrée)
- Copies harnais : `harness/eval_askengine_tflite.py`, `askengine_reward.py`, `labels.py`, `metrics.py` (non modifiées ; le proxy corrigé vit dans `proxy_fixed.py`)

## Corrections de données (copie seulement, source `/media/big-disk-2` intacte)
- `dev20_zh_s_02` : gold `6310` → `6301` (les deux écritures). Transcription `今天的六千三百一` = 6301. Seul gold modifié dans le pool.
- `dev20_zh_2h_01` : `exclude_from_rank: true` + note. Chunk [6] (優秀員工 去近一點的地方玩) n'appuie pas la 2e partie (小陳 accepte le plan) ; partie 1 OK ([5] 租).
- `dev20_en_ans_01` : `exclude_from_rank: true` + note. Gold `2` absent des excerpts ; la question demande un nom de responsable.

## Règles du proxy corrigé (`proxy_fixed.py`)
1. Normalisation : NFKC, casse, variantes 臺→台, 帳→賬, 两→兩, 亿→億, 万→萬, espaces réduits (jamais fusionnés entre deux nombres).
2. Nombres arabes ou CJK ramenés à une valeur canonique `#valeur` : 三千兩百→3200, 二點五兆→2.5e12, 十億→1e9, 五千三→5300, 六千三百一→6301, 3,500→3500, 25 billion / 250億美元 → 25e9.
   Convention CJK fixée : un chiffre nu après 千 vaut la centaine (五千三=5300), après 百 il vaut l'unité (六千三百一=6301).
3. Unité : une alternative **avec échelle** (億/萬/兆/billion…) exige la valeur complète (30.211 ≠ 30.211億). Une alternative **nue** dans un fait sans échelle couvre le même nombre quelle que soit l'échelle (100 couvre 100億). Une alternative nue dans un fait qui porte une échelle est refusée (unité omise).
4. Frontière numérique : `#3` ne couvre pas `#30`.
5. Synonymes : 個人自付/個人自理/自己承擔/個人承擔 → 自付 ; 往返→來回 ; 不可以/不得→不可 ; gigawatt→gw, megawatt→mw ; 「個」 ignoré (classificateur).
6. Règle de passage : **toutes** les parties de l'or couvertes (remplace `fact_overlap >= 0,5`).

## Résultats (105 cas, labels inchangés ; sans U sauf mention)
Accord brut / kappa, ancien proxy → proxy corrigé :

| Candidat | Ancien (sans U) | Corrigé (sans U) | Corrigé (U compté faux) | Classement corrigé hors exclus (exact / faux / incertain) |
|---|---|---|---|---|
| day4c | 83.3 % / κ 0.471 (n=18) | 83.3 % / κ 0.62 (n=18) | 85.7 % / κ 0.71 (n=21) | exact 11 / faux 2 / incertain 6 |
| day4d | 73.7 % / κ 0.296 (n=19) | 84.2 % / κ 0.578 (n=19) | 85.7 % / κ 0.674 (n=21) | exact 13 / faux 1 / incertain 5 |
| day4e | 88.2 % / κ 0.605 (n=17) | 94.1 % / κ 0.767 (n=17) | 95.2 % / κ 0.889 (n=21) | exact 14 / faux 1 / incertain 4 |
| day4f | 77.8 % / κ 0.368 (n=18) | 83.3 % / κ 0.571 (n=18) | 85.7 % / κ 0.696 (n=21) | exact 12 / faux 1 / incertain 6 |
| day4g | 94.7 % / κ 0.855 (n=19) | 89.5 % / κ 0.732 (n=19) | 90.5 % / κ 0.788 (n=21) | exact 13 / faux 2 / incertain 4 |

Pool (105 cas) :
- Ancien proxy, sans U : 83,5 % / κ 0,515 (n=91) ; avec U=faux : 81,9 % / κ 0,57 (n=105)
- Corrigé, sans U : **86.8 % / κ 0.649** (n=91) ; avec U=faux : **88.6 % / κ 0.75** (n=105)
- Hors les 2 cas exclus : sans U 86,0 % / κ 0,573 ; avec U=faux 87,4 % / κ 0,689

Passage « réponse exacte complète » (avec citations) : 72 → 63 sur 105.

Note « incertain » : le proxy est binaire (C/I, comme l'ancien) ; la colonne incertain = couverture partielle des parties de l'or (0 < couverture < 1), faux = couverture 0.

### IDs qui changent de verdict (ancien → corrigé)
- Passent de I à C (corrigés, conformes aux labels) : `dev20_zh_s_01` (d), `dev20_zh_s_06` (d,e,f), `dev20_zh_2h_03` (d,e,f,g).
- Passent de C à I (à vérifier) : `Q6_twohop_q12_traffic` (c,d,e,f,g — label C, « 董事長 » absent), `dev20_zh_s_04` (c,d,f,g — label C, gold 完工設節點查核 vs réponse 完工階段查核), `dev20_zh_s_07` (c,d,f — label C, gold 多套試題臨場抽 absent), `dev20_zh_2h_02` (c : GW), `dev20_zh_s_05` et `dev20_zh_2h_05` (partie de nombre), `Q4_twohop_q12_crosswin` (d,e,g : 空品部位 / 不得抵換 ; corrigé en partie par les modaux, pas en totalité).
- Passent de C à I et label I (bon): `Q10_en_crosslingual` (c : 205 billion), `dev20_zh_2h_03` (c : 兆餘元).
- U : `dev20_zh_s_02` (gold corrigé, labels U gardés), `dev20_en_ans_02`, `dev20_zh_2h_01` (exclu).

## Statut de la porte
**NON franchie.** Il reste 12 désaccords sur 91 (ex-U) : 
1. `Q6_twohop_q12_traffic` (5 cands) : le gold exige « 楊維富董事長 » ; le label accepte « 楊維富 » seul. Décision à prendre sur le gold (titre optionnel) — pas un défaut de normalisation.
2. `dev20_zh_s_04` (4 cands) : paraphrase sémantique « 完工階段查核 » ≈ « 完工設節點查核 ». Il faut une alternative au gold ou une décision de label.
3. `dev20_zh_s_07` (3 cands) : label C sans « 多套試題 » dans la réponse. Revoir le label.
Pour atteindre 92 % il faut ≈ 5 désaccords corrigés de plus sur 91 ; pour κ 0,85 il faut ≈ 7 à 8 de moins. Un proxy lexical ne couvre pas ces paraphrases sans élargir le gold ou le label : il faut une décision humaine sur les 3 points ci-dessus (ou un juge sémantique, hors périmètre de cette tâche, sans GPU ici).

## Vérifications
- Les réponses de `cases_labeled.csv` sont identiques, par candidat, aux 21 réponses answerable de `~/.cache/v8_day4*/day4{c..g}_check_ab.json` (0 différence).
- Aucun serveur touché, aucun GPU, aucune écriture hors `~/.cache/v8_exp3/`. Aucun fichier de `/media/big-disk-2` ni de `~/.claude/jobs` modifié.
- Disque : 82 Go disponibles à l'ouverture ; les livrables pèsent < 1 Mo.

## Ce qui reste
- Décider des 3 points ci-dessus (gold/label), puis relancer `calibrate_v3.py`.
- Les labels U liés à `dev20_zh_s_02` peuvent être relus maintenant que le gold est corrigé (non fait : relabel manuel hors périmètre).
