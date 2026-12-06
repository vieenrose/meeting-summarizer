# DAY4H — Exp-1(a) : audit quant + portique fausse-abstention

Date : 2026-12-05. Sans entraînement. Serveur propre : :8872 (LiteRT :8871/:8851 non touchés).

## Garde disque
- `/` : 97 Go libres au départ (seuil 62 Go) ; `/media/big-disk-2` : 56 Go (lecture seule pour nous).
- Écritures : uniquement `~/.cache/v8_exp1a/`. Rien supprimé.

## Provenance (étape 2) — fait
Copies lecture seule dans `~/.cache/v8_exp1a/harness/` ; originaux toujours en scratch `/media/big-disk-2`. Détail : `~/.cache/v8_exp1a/PROVENANCE.txt`.

## Portique fausse-abstention (étape 3) — fait, sans relancer d'eval
Source : `day4{c,d,e,f,g}_check_ab.json` (rows : réponse brute + gold). Script : `harness/false_abs.py`. CSV : `false_abstention.csv`.
Définition : cas répondable (gold non vide), zéro `[[k]]`, et réponse qui dit ne pas mentionner l'information.

| Candidat | Fausses abst. / répondables (21 = B-11 7 + B-20 14) | Taux | Abst. propres / total abst. (10) |
|---|---|---|---|
| day4c | 2 / 21 | 9,5 % | 10 / 10 |
| day4d | 1 / 21 | 4,8 % | 10 / 10 |
| day4e | 1 / 21 | 4,8 % | 10 / 10 |
| day4f | 1 / 21 | 4,8 % | 10 / 10 |
| day4g | 3 / 21 | 14,3 % | 10 / 10 |

- Seuil Carbon « fausse-abstention ≤ 5 % » : passé par day4d/e/f (1 cas sur 21 = 4,8 %), échoué par day4c et day4g. Un seul cas fait basculer : n trop petit pour trancher finement.
- Cas récurrent : `dev20_en_ans_01` (« The meetings do not mention it. », gold [4]) dans les 5 candidats.
- Pas de « non récupérable » : les rows JSON contiennent toutes les réponses brutes.

## Delta quant (étape 3b) — EN COURS
- Merge BF16 de l'adaptateur `stage4e_ckpts/ckpt_end/policy` sur `/media/big-disk-2/bolt/bf16` : fait → `~/.cache/v8_exp1a/merged_bf16/` (15 Go, 0 NaN/Inf). Log : `merge_day4e.log`.
- Serveur PyTorch BF16 sur GPU 0 (0 % d'utilisation, 1,7 Go retenus avant chargement) : `harness/bf16_server.py` sur :8872.
- Reste : 31 cas (14+6 dev20, 11 B-11) ; comparaison avec `passed` du `.tflite` day4e.

## Calibrage du proxy `ans_fact_ok` (étape 5) — NON CALCULABLE
- Les justesses manuelles de day4c/d/e (10/14, 6/14, 7/14) n'existent que sous forme de compte agrégé dans les rapports ; aucune étiquette manuelle par cas n'est consignée.
- Les comptes proxy `ans_fact_ok` sont identiques pour ces trois candidats (10, 6, 7), mais la concordance agrégée ne donne pas un accord par cas : accord brut et kappa ne peuvent pas être calculés.
- Statut : « non récupérable » pour le kappa. Il faut une relecture manuelle par cas (21 réponses × candidats) avant de réclamer l'accord ≥ 92 % / kappa ≥ 0,85.

## Delta quant — RÉSULTAT (étape 3b, fait)
Source : `delta_quant.json`. BF16 (merge day4e `ckpt_end/policy`, serveur PyTorch GPU 0, arrêté ensuite) vs `.tflite` day4e (`day4e_check_ab.json`), mêmes prompts et même grader, 31 cas.

| Jeu | n | BF16 | tflite |
|---|---|---|---|
| B-11 | 11 | 11 | 11 |
| B-20 | 20 | 16 | 13 |
| Total | 31 | 27 (87,1 %) | 24 (77,4 %) |

- **delta_quant = +9,7 points** (BF16 meilleur), mais réparti sur 3 cas seulement, tous en B-20 : `zh_s_02`, `zh_s_06`, `2h_02`.
- Lecture : ces 3 écarts sont surtout lexicaux. `6301` vs `六千三百一` (même valeur), `個人自付` vs `個人承擔` (quasi synonymes), `40` vs `40 GW` (unité omise). Le proxy `fact_overlap` les compte comme échecs. Le vrai delta sémantique est donc probablement ≤ 1 cas.
- Aucun cas où seul le BF16 échoue.
- Limite : une seule passe d'échantillonnage (T=0,2) par modèle ; bruit non mesuré.

## Calibrage proxy (étape 5) — NON CALCULABLE
Voir `proxy_calibration.json`. Accord et kappa impossibles faute d'étiquettes manuelles par cas.

## Avis (une ligne)
Ce qui bloque vraiment day4e : `dev20_en_ans_01` (abstention fausse sur une question répondable) présent dans les 5 candidats, plus `2h_01` (abstient sur la 2e partie) et `2h_03` (réponse fausse) ; la quantification n'est pas le goulot (delta ≈ 0 à 1 cas réel).
