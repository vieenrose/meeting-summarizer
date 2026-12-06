# Test final gelé — protocole préenregistré (2026-11-16)

Écrit avant toute génération, tout jugement et toute lecture sur `data/v5test`.

## Candidat (fixé par l'utilisateur le 2026-11-16, 15:55)

- Modèle : `/media/big-disk-2/v5g0/g0m-q4km.gguf` (Bolt 4GB + `psent3n` fusionnés, Q4_K_M ; sha256 `14f25cbf5e570f94…`), sans round 5.
- Format compact gelé : `RD_SENT_CHARS=36 RD_LO_FLOOR=2 RD_MEET_TOPICS=3,6 RD_LEN_A=500 RD_LEN_B=250 RD_PART_FLOOR=300
  RD_LEN_CAP=1200`, parties de 32k tokens, T 0,2, **sans les listes `## 決定` / `## 待辦`** (coupe exacte par
  `eval/strip_lists.py`, équivalente à l'arrêt de la génération à `## 決定`).
- Référence : mobile-v2 (agent E4B OPD1, moteur fusé CPU, arguments de déploiement de `scripts/mv2_test.sh`), une sortie par réunion.

## Données

`data/v5test`, 120 réunions (ms 24, ivod 25, a4 46, ali 25 ; sha256 du manifeste `0f0f1a46…`), jeux `tms tivod ta4 tali`.
Bolt : 4 seeds (1–4). Bras `g0mcT-n32k` (avec listes, non lu) → `g0mcTNL-n32k` (lu).

## Mesures

- Contradiction : juge q38, unités bornées par ligne, titres non jugés (`--strip-titles --retrieve-uncited`), même commande pour
  les deux systèmes ; lignes parasites retirées (`JUNK=author`).
- Couverture : questionnaires calibrés `data/v5test/qa_cal` (produits sans lire aucun candidat), juge d3-turbo
  (`eval/qa_score_d3.py --pe 0.3`) ; « à longueur égale » = mobile-v2 ramené à la longueur de Bolt par réunion
  (`eval/len_equal.py`, variantes u, r1, r2), lu par `eval/cov_equal.py`.
- Bootstrap : réunions rééchantillonnées dans chaque jeu, IC à 95 %, poids égal par jeu (`eval/arm_boot.py`).

## Critères (dans cet ordre, aucun autre n'est décisif)

1. **Primaire** : contredites par 1000 caractères, Bolt − mobile-v2, poids égal par jeu : Δ < 0 avec l'IC à 95 % sous 0.
2. **Taux de contradiction** (secondaire) : Δ en points, IC rapporté ; « acquis » seulement si l'IC est sous 0.
3. **Non-infériorité par jeu** sur le taux : borne haute de l'IC ≤ +3 pts (estimation ponctuelle pour un jeu de moins de 20 réunions).
4. **Couverture à longueur égale** : Δ ≥ 0 (IC rapporté). La couverture absolue est rapportée, sans seuil (le format court la baisse).
5. **Non supporté** : rapporté ; l'écart est aussi lu à l'extrait élargi (`eval/unsup_recheck.py`), garde ≤ +1 pt à l'élargi.
6. **Sensibilité** : mêmes lectures sur `tms14 + tivod + ta4` (réunions tenues hors des deux entraînements).

Verdict : « Bolt bat mobile-v2 » si 1 et 3 passent et 4 ≥ 0 ; le taux (2) est rapporté tel quel. Le test est lu une seule fois ;
aucun réglage (format, seuil, filtre, seed) n'est modifié après lecture. Les réunions sans sortie d'un des deux systèmes ou sans
questionnaire sont comptées et rapportées, jamais remplacées.

## Lecture (commandes fixées avant lecture)

```
export CONTR=reports/v5_contr_lu SETS=tms,tivod,ta4,tali REF=q38-s5-SET-e4bOPD JUNK=author
python3 eval/arm_boot.py g0mcTNL-n32k                                         # critères 1, 2, 3, 5 + couverture absolue
IDS=data/v5test/ids_sensitivity.json SETS=tms,tivod,ta4 python3 eval/arm_boot.py g0mcTNL-n32k   # critère 6
python3 eval/cov_equal.py g0mcTNL-n32k mv2eqT tms tivod ta4 tali              # critère 4
python3 eval/unsup_recheck.py reports/v5_final_unsup.jsonl g0mcTNL-n32k:SET q38-s5:SET:e4bOPD   # critère 5, extrait élargi
```

## Résultat (lecture unique, 2026-11-17 04:18 ; sorties brutes : `reports/v5_final_read.txt`)

**Verdict : Bolt bat mobile-v2** (critères 1 et 3 passent, critère 4 ≥ 0). Rien n'a été réglé après la lecture.

Jeux dans l'ordre `tms / tivod / ta4 / tali` ; Δ = Bolt − mobile-v2, IC à 95 %, poids égal par jeu.

| | mobile-v2 | Bolt (g0mc Q4_K_M, sans listes) | Δ |
|---|---|---|---|
| Contredites / 1000 caractères (critère 1) | 7,48 / 9,73 / 5,78 / 7,52 | 4,67 / 5,66 / 3,36 / 3,81 | **−3,25 [−3,99, −2,63]** (−43 %) |
| Taux de contradiction, % (critère 2) | 15,2 / 20,1 / 10,2 / 12,8 | 12,6 / 18,2 / 8,51 / 9,15 | **−2,45 pts [−3,72, −1,21]** (−18 %) |
| Contredites par réunion | 12 / 33,2 / 5,3 / 7,24 | 2,3 / 3,67 / 1,47 / 1,38 | −12,2 (−81 %) |
| Couverture à longueur égale (critère 4, n = 104) | 0,256 / 0,221 / 0,387 / 0,341 | 0,353 / 0,255 / 0,497 / 0,409 | **+0,077 [+0,037, +0,115]** |
| Couverture absolue (n = 104) | 0,739 / 0,746 / 0,752 / 0,668 | 0,358 / 0,262 / 0,488 / 0,414 | −0,346 [−0,39, −0,30] |
| Réponses correctes / 1000 caractères | 2,93 / 1,10 / 6,26 / 6,93 | 4,63 / 2,04 / 8,52 / 11,4 | +2,35 [+1,74, +3,01] |
| Non supporté, extrait étroit, % (critère 5) | 3,22 / 4,26 / 3,17 / 2,83 | 4,10 / 5,95 / 3,94 / 5,10 | +1,40 pt [+0,65, +2,19] |
| Non supporté, extrait élargi, % | 1,16 / 1,50 / 1,13 / 0,71 | 0,68 / 0,69 / 0,50 / 0,46 | −0,54 pt [−0,85, −0,23] |
| Longueur (caractères) | 1600 / 3410 / 917 / 963 | 493 / 648 / 437 / 362 | −66 % [−68, −65] |

- **Critère 1 (primaire)** : passe ; par jeu −2,81 [−3,76, −1,88] / −4,06 [−5,91, −2,75] / −2,42 [−3,63, −1,46] / −3,71 [−5,61, −1,98].
- **Critère 2** : acquis (IC sous 0). Par jeu : −2,60 [−4,64, −0,51] / −1,86 [−4,63, +1,09] / −1,66 [−3,58, +0,20] / −3,66 [−6,93, −0,43].
- **Critère 3** : bornes hautes −0,51 / +1,09 / +0,20 / −0,43 pt, toutes ≤ +3 → passe.
- **Critère 4** : passe ; par jeu +0,097 [+0,010, +0,190] / +0,034 [−0,042, +0,114] / +0,110 [+0,049, +0,172] / +0,068 [−0,019, +0,141]
  (n = 22 / 21 / 38 / 23). La couverture absolue est divisée par deux : c'est le prix du format court (2 à 5 fois moins de texte selon le jeu).
- **Critère 5** : à l'extrait étroit Bolt a +1,4 pt de phrases non supportées (significatif sur tivod et tali). À l'extrait élargi
  (`eval/unsup_wide_boot.py`), 56–83 % de ces phrases de Bolt sont en fait supportées ailleurs dans la réunion (35–56 % pour mobile-v2) :
  l'écart devient −0,54 pt [−0,85, −0,23] ; en comptant aussi celles que l'extrait élargi juge contredites, −0,32 pt [−0,79, +0,14].
  Garde ≤ +1 pt respectée dans les deux lectures. Contrôle de bruit (même extrait rejugé) : 78–95 % restent « non supporté ».
- **Critère 6** (`tms14 + tivod + ta4`, hors des deux entraînements) : contredites / 1000 caractères −3,05 [−3,89, −2,35] ;
  taux −1,98 pt [−3,39, −0,54] ; non supporté +1,15 pt [+0,24, +2,08] ; couverture absolue −0,376. Même conclusion.

Décompte : contradiction sur 120/120 réunions pour les deux systèmes. Couverture sur 104/120 : 16 réunions (ms 2, ivod 4, a4 8, ali 2)
n'ont pas de questionnaire calibré ; elles ne sont pas remplacées.

Incidents (aucun n'a modifié une sortie, un réglage ou une commande de lecture) :
- La conversion mobile-v2 de `ta4` a échoué au premier passage (connexion refusée sur les 46 journaux, d'où le `ZeroDivisionError` du juge
  dans `logs/v5_final_mv2.log`) ; relancée à l'identique par `scripts/v5_final_mv2_fix_ta4.sh`.
- La ligne de synthèse du juge pour mobile-v2 sur `tali` (13 % de contredites) a été vue dans un journal avant la lecture ; elle ne concerne
  que la référence, et le candidat comme le format étaient déjà fixés.
- Une garde de la chaîne d3 s'est déclenchée à tort (motif `pgrep -f` non ancré) ; chaîne relâchée à la main, mêmes commandes.
- Le test porte sur le Q4_K_M (llama.cpp). Le modèle sur la grille mobile (int8, QAT) est un autre binaire, évalué à part sur dev+ (`docs/v5-qat-plan.md`).
