# DAY4I — Feuille d'arbitrage du proxy de justesse (Exp-2b)

Date : 2026-12-05. Aucun serveur lancé, aucune mesure relancée. Lecture seule de ~/.cache/v8_day4{c,d,e,f,g}/*_check_ab.json et ~/.cache/v8_exp1a/harness/ (questions + gold_facts). Écritures uniquement dans ~/.cache/v8_exp2b/. Disque `/` : 82 Go libres au départ (seuil 70 Go).

## Périmètre
- 5 candidats (day4c, day4d, day4e, day4f, day4g) × 21 cas répondables (B-11 : 7 ; dev20 : 14) = 105 étiquettes.
- Abstentions non étiquetées (le proxy `fact_overlap` ne s'applique pas).
- Source des questions/gold : `harness/dev_rag_20.json` (dev20) et `harness/g1f1sp_title_rag_check.json` (B-11). Les rows check_ab ne contiennent ni question ni gold_facts.
- Verdict proxy = `fact_overlap >= 0,5` (askengine_reward.py), recalculé et identique au `passed` enregistré.

## Règles d'étiquetage (écrites avant le labeling)
- R1 nombres : arabe = CJK = 萬/億/兆 quand la valeur est la même.
- R2 unité : l'unité d'échelle/mesure de l'or est obligatoire ; le mot monétaire seul peut tomber. Nombre nu = unité omise = incorrect.
- R3 justesse : valeur demandée présente et juste, chaque partie d'une question double ; valeur fausse / fait manquant / fausse abstention = incorrect ; synonymes et graphies = corrects.
- R4 doute : référence gold contredite par la transcription, ou sens ambigu/tronqué = incertain.

## Résultats
| Candidat | Proxy pass | Désaccords | Incertain | Accord brut (sans incertain) | κ (sans) | Accord brut (incertain = incorrect) | κ (avec) |
|---|---|---|---|---|---|---|---|
| day4c | 17/21 | 3 | 3 | 83,3 % (n=18) | 0,47 | 76,2 % | 0,40 |
| day4d | 13/21 | 5 | 2 | 73,7 % (n=19) | 0,30 | 76,2 % | 0,46 |
| day4e | 14/21 | 2 | 4 | 88,2 % (n=17) | 0,61 | 85,7 % | 0,67 |
| day4f | 13/21 | 4 | 3 | 77,8 % (n=18) | 0,37 | 81,0 % | 0,58 |
| day4g | 15/21 | 1 | 2 | 94,7 % (n=19) | 0,86 | 90,5 % | 0,77 |
| **Pool** | 72/105 | 15 | 14 | **83,5 % (n=91)** | **0,52** | **81,9 %** (n=105) | **0,57** |

- Seuils Carbon (brut ≥ 92 %, κ ≥ 0,85) : non atteints au pool. Seul day4g les franchit en « sans incertain » (94,7 % / 0,86), sur n=19 seulement.
- Désaccords pool : 11 où le proxy échoue alors que l'étiquette est correcte (faux négatifs : graphie, synonyme, « 6301 » ; « 臨場抽 » sans objet (s_07).), 4 où le proxy passe alors que l'étiquette est incorrecte (faux positifs).
- Faux positifs notables : Q10 day4c (« 205 billion » passe parce que « 30 days » matche) ; 2h_03 day4c (« 兆餘元 » sans valeur, passe grâce à « 收錯賬 ») ; en_ans_02 day4d (« 5350 to 5400 », passe grâce à « 5400 »). Le seuil « un fait sur deux » est la cause commune.
- Causes des faux négatifs : nombres CJK vs arabe (dev20_zh_s_02 / 2h_02 / 2h_03 / s_01), synonymes (個人自付/自理 vs 承擔 ; 往返 vs 來回), unité absente (40 vs 40 GW ; 30.211 vs 30.211億).
- Référence douteuse (incertain) : dev20_zh_s_02 gold « 6310 » alors que la transcription dit 六千三百一 (6301) ; dev20_zh_2h_01 partie 2, gold cite [6] qui ne soutient pas « 接受 ».

## Recommandation
Le proxy n'est pas utilisable comme porte. Correction avant recalibrage : normaliser nombres (arabe/CJK/萬億兆) et synonymes ; exiger l'unité d'échelle ; remplacer « ≥ 0,5 » par « toutes les parties présentes » ; corriger les 2 références douteuses. Sinon rester à la lecture manuelle. Recalibrer ensuite sur ce même jeu de 105 cas.

## Limites
- Étiquettes faites par un seul labeler (moi), sans second avis : le κ est fragile (n=17–21 par candidat).
- Les 14 incertains sont à arbitrer par le owner (ARBITRAGE.html, bloc A).
- Pas de recalcul BF16 ni de relance serveur.
