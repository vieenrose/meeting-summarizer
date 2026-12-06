# Gel Prime8 jour 4 : `day4e` — paquet de remise au Mainteneur

Décision du propriétaire, 6 déc. 2026 00:0x UTC, sur l'item Orca 90 (réponse `e2011` à la question `e1999`) : **« On gèle `day4e` et on rend la main au Mainteneur »**. Ce fichier est la remise. Aucune mesure, aucun GPU, aucun entraînement n'ont été relancés pour l'écrire.

## 1. L'artefact gelé

| | |
|---|---|
| Livrable | `~/.cache/v8_day4e/model_split_lm_v8_d4e.tflite` |
| Taille | **2 661 121 280 octets** (sous la garde des 2,66 Go) |
| sha256 | `35a131e2c45cb58566105af89bf2728ecb68fe3a96ec688322e7fce43016fe67` — **revérifié le 6 déc. 00:15 UTC** |
| Compagnons | `.tflite.ids` (126 944 o), `split8lm_v8_d4e.wcache` (2 635 991 760 o) |
| Rapport | `~/.cache/v8_day4e/DAY4E_REPORT.md` (9 831 o) |
| Généalogie | base bf16 `/media/big-disk-2/bolt/bf16` (lecture seule) + LoRA DPO **13 paires / 34,9 M paramètres entraînables / 6 pas / 37,2 s / pic 15 284 Mo**, export depuis `stage4e_ckpts/ckpt_end` ; K = 31 735 ids, 0 `<unused*>` ; 688 tenseurs polis (`pc_int8=101`, `bw_int4=243`) ; 0 NaN/Inf sur 2 077 tenseurs |

## 2. Chiffres retenus pour le gel

Échelle officielle unique : vague de **12 jugements Gemini 4 Hydrogen** sur Gemini Task (Web, jamais `agy`), 168 jugements, même barème pour les six candidats, mêmes 14 items répondables de `dev20`.

| Indicateur | `day4e` |
|---|---|
| Citations `[[k]]` exactes (dev20, 14 répondables) | **12/14 = 85,7 %** |
| Justesse | **11/14** selon le juge, **12/14** après retrait d'une faute imaginaire (voir §3) |
| Citations en retirant `dev20_en_ans_01` | **12/13 = 92,3 %**, au-dessus de la garde produit de 90 % |
| Check A (titres, 7 réunions multi-fenêtres) | **7/7** mono-line, 0 bleed, 5 titres multi-fenêtres |
| Check B-11 | 7/7 citations, 7/7 justesse, 4/4 abstentions, **anglais 2/2** |
| Abstention sur dev20 | 6/6, **fausse abstention 4,8 %**, abstention propre 10/10 |
| Boucles / fuites de timestamp / bleed / citations mal formées | 0 / 0 / 0 / 0 |

Rien de tout cela n'a été produit par un proxy automatique : le proxy `ans_fact_ok` **n'est pas retenu comme porte** (justification §4).

## 3. Trois défauts de `dev20` à connaître avant de citer ces chiffres

`dev20` (`/media/big-disk-2/bolt/tmp/s12_rag_rl/data/dev_rag_20.json`, **intact, je n'y ai rien touché**) porte trois défauts relevés par Exp-2b, Exp-3 et l'audit local :

1. **`dev20_zh_s_02` : l'or est faux.** Il porte `['6310/六千三百一', '約6310億元/六千三百一']` alors que le chunk cité `[[5]]` dit verbatim « S2: 今天的**六千三百一**呢其實是四月七號以來的最小量嘛 » — soit **6301**. Le juge Hydrogen, qui comparait à `6310`, a condamné **les six candidats** sur ce cas. La « seule faute numérique restante » imputée à `day4e` et `day4f` est donc une faute imaginaire : leur justesse réelle sur cette liste est **12/14**. Copie d'or corrigée : `~/.cache/v8_exp3/data/dev_rag_20.json`.
2. **`dev20_zh_s_06` : `gold_facts` incomplet** (synonymes `個人自付` / `個人自理` / `自己承擔` non reconnus), corrigé dans la même copie.
3. **`dev20_en_ans_01` : item non discriminant.** La bonne réponse est hors fenêtre de récupération ; les six candidats échouent. À sortir du classement, à garder comme diagnostic.

Reste à arbitrer par le Mainteneur : **`dev20_zh_2h_01`** (les six candidats échouent aussi ; le chunk cité `[5]` n'appuie pas la seconde partie de la réponse attendue, or `[5,6]`).

## 4. Ce qui n'est **pas** vérifié — à ne pas reprendre comme acquis

- **Le proxy de justesse n'est pas une porte.** Reparé hors ligne (Exp-3) : accord brut avec les étiquettes manuelles **86,8 %**, Cohen **κ 0,649** sur les 91 cas sûrs (88,6 % / κ 0,75 en comptant les 14 cas incertains comme faux). Seuils du propriétaire : **92 % et κ ≥ 0,85**. Les 12 désaccords restants ne sont plus des bugs de normalisation mais **une seule définition à trancher** : l'or exige-t-il le titre (« 楊維富**董事長** »), la formulation exacte (« 完工**設節點**查核 » contre « 完工**階段**查核 ») et chaque élément (« 多套試題 ») ? Réponse stricte ⇒ ce sont mes étiquettes manuelles qui deviennent fausses et le proxy devient porte ; réponse tolérante ⇒ seul un jugement sémantique (humain ou juge) tranche.
- **Le juge est Gemini 4 Hydrogen, pas un humain**, et il n'a pas revu les or de §3.
- **Lock-128 n'existe pas.** Le critère d'arrêt posé par Carbon (« si Exp-2 + Exp-1 ne dépasse pas `day4e` + Exp-1 de +5 pp sur le grounded QA de Lock-128 … geler et livrer ») n'a donc **pas** pu être évalué : ce gel est un arbitrage du propriétaire, pas une porte franchie. Lock-128 = 128 cas RAG sur 25 réunions jamais vues, partagées par réunion source, jamais par paire de questions.
- **Les deux gardes numériques sont morts.** Côté moteur : `mfa::Engine` ne reçoit que des token ids, `GenerateConfig` (`mfa_guards.h:135-160`) n'a aucun champ chunk, le découpage et la notation `[[k]]` vivent côté Python (`mfa_engine.h`, rapport `~/.cache/v8_exp1b/DAY4H_NUMGUARD.md`). Côté appelant : `numguard.py` (9 tests OK) mesuré sur `:8875` avec la garde active — **0 correction numérique**, 2 régressions dont une bascule de langue, p95 **4,82 s → 9,82 s**, 9,7 % de fausses re-requêtes contre 2 % de seuil (`~/.cache/v8_exp2a/DAY4I_NUMGUARD_APP.md`). Un chiffre faux n'est pas récupérable par contrainte sans entraînement.
- **RAM mobile de `day4e` non mesurée** (les 2,005–2,023 GB relevés sur Note10+ concernent Prime6-2GB, pas Prime8).

## 5. Artefacts de la journée 4

- Exp-1a audit : `~/.cache/v8_exp1a/DAY4H_EXP1_AUDIT.md` (+ `false_abstention.csv`, `delta_quant.json`, `proxy_calibration.json`) — la quantification n'est pas en cause (3 écarts dont 2 de graphie).
- Exp-1b garde moteur : `~/.cache/v8_exp1b/DAY4H_NUMGUARD.md`.
- Exp-2a garde appelant : `~/.cache/v8_exp2a/DAY4I_NUMGUARD_APP.md`.
- Exp-2b étiquetage des 105 cas : `~/.cache/v8_exp2b/{cases_labeled.csv,ARBITRAGE.html,DAY4I_PROXY_SHEET.md,proxy_calibration_v2.json}`.
- Exp-3 réparation de la règle : `~/.cache/v8_exp3/{DAY4J_RULE_FIX.md,cases_reranked.csv,proxy_calibration_v3.json,harness/proxy_fixed.py,harness/tests_proxy.py}` (24 tests unitaires).
- Rapports candidats : `DAY4E_REPORT.md`, `DAY4F_REPORT.md`, `DAY4G_REPORT.md`, `v8_day4d/day4_mid_vs_end_report.md`. `day4c` (hors pool) n'en a pas.
- Diagnostic Carbon (1 unité, Gemini Task, sortie brute Drive du diagnostic Carbon, dossier v8_day4_sorties_2026-12-05) : recommande Exp-1 sans ré-entraînement avant toute nouvelle manche DPO — chemin suivi.

## 6. Ce que le Mainteneur a maintenant à décider

1. Passer `day4e` en revue et trancher la **porte de release** avec les chiffres ci-dessus (et leur nature : arbitrage, non porte).
2. Trancher la règle **stricte ou tolérante** (§4) : c'est ce qui bloque la validation de tout jugement automatique.
3. Décider du sort de `dev20_zh_2h_01` et de la réintégration de la copie d'or corrigée dans le jeu officiel.
4. Mise à jour du README et publication (conserver les exemples comparatifs déjà présents).

Rien n'a été supprimé, aucun serveur LiteRT touché (`:8871` et `:8851` intacts), aucune écriture hors `~/.cache/v8_exp*/` et ce fichier.
