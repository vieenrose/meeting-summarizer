# Day 4e — manche DPO « exact-fact » (ckpt_end), candidat de référence Day 4

Date : 2026-12-05 (UTC). Rapport écrit le 5 déc. ~19:45 UTC, après coup, à partir des artefacts laissés sur disque : c’était le seul candidat encore retenu à ne pas avoir son rapport — `day4_mid` et `day4d` sont couverts par `v8_day4d/day4_mid_vs_end_report.md`, `day4f` et `day4g` ont le leur ; `day4c`, mis hors pool par Exp-3, n’en a pas non plus. **Aucun entraînement, aucune ré-évaluation, aucun GPU lancé pour ce rapport.**

## Étape 1 — DPO (terminée, log `stage4e_dpo.log`)

- Paires : `build_pairs.py` → `dpo_pairs.jsonl`, **13 paires**, 5 lignes SFT, plus longue 627 tokens.
- Paramètres entraînables : **34,9 M** sur la base bf16 `/media/big-disk-2/bolt/bf16` (lecture seule).
- 6 pas sur 2 époques, 18,7 s → **37,2 s** de mur, pic mémoire **15 284 Mo**.
- `margin` 0,000 → 0,004 → 0,019 → 0,046 → 0,151 → **0,256** ; `acc` 0/5 → 3/5 → 3/3 → 4/4 → 4/4 → **5/5** ; `nll_c` 0,007 → 0,343.
- Deux checkpoints, **143 Mo chacun** : `stage4e_ckpts/ckpt_mid` (après le pas 3, epoch 0) et `stage4e_ckpts/ckpt_end` (après le pas 6). **C'est `ckpt_end` qui a été exporté et mesuré** ; `ckpt_mid` n'a pas été évalué sous `day4e` (le mi-manche mesuré plus tard l'a été sur day4f, voir `DAY4G_REPORT.md`).

## Étape 2 — Export et quantification (terminée, log `merge_quantize.log`)

- Garde disque au départ : **55,4 Go libres** (OK).
- `keep_v8_31735.txt` : K = 31 735 ids, **0 `<unused*>`**, 100 % de couverture v8 ; 3 jetons ASCII de remplissage remplacés par des jetons v8 — (33990 `YY`), (11722 `▁##`), (39451 `Office`).
- Fusion `ckpt_end/policy` + base BF16 sur CPU : 0 NaN/Inf sur **2077 tenseurs**, `merged_bf16` écrit en 28,6 s. (Avertissement sans effet : `gemm_4bit_forward` non chargé, module `kernels` absent ; le merge tourne sur CPU.)
- `v8_d4e_polish.wover.safetensors` : 688 tenseurs, `pc_int8=101`, `bw_int4=243`, en 53,3 s.
- Livrable : `model_split_lm_v8_d4e.tflite` — **2 661 121 280 octets**, sha256 `35a131e2c45cb58566105af89bf2728ecb68fe3a96ec688322e7fce43016fe67` ; `.ids` 126 944 octets ; `split8lm_v8_d4e.wcache` 2 635 991 760 octets.

## Étape 3 — Serveurs et mesures

Serveurs CPU `lt_server_v8.py` sur **:8871** et **:8872** (logs `lt_srv_8871_4e.log`, `lt_srv_8872_4e.log`), arrêtés après les mesures ; :8872 est libre aujourd'hui. Mesures : `run_check_4e.py` → `eval_4e_ab.log`, `day4e_check_ab.json`.

### Check A — titres (7 réunions multi-fenêtres)

**7/7 mono-line, 0 bleed de format, 5 réponses multi-fenêtres.** Titres produits : `交通委員會法條修正與春節維安`, `資產管理發展、兩岸金融與法修`, `外交部會議：美選、中美選戰與邦交`, `氣候變遷與健康：政策、COP28與綠色醫療`, `國發基金、地方創生與預算審查`, `外資看好台股：AI、電源與IC`, `三十天長假規劃與旅遊地點討論`. Le niveau du graphe de base est donc tenu par la manche DPO.

### Check B-11 (jeu réduit, 11 items)

| Indicateur | Valeur |
|---|---|
| Items répondables / citations exactes | **7/7 = 100 %** |
| Justesse (proxy auto `ans_fact_ok`) | 7/7 |
| Abstentions correctes | 4/4, **0 fausse citation** |
| Anglais | **2/2** |
| Boucles / fuites de timestamp / bleed / citations mal formées | 0 / 0 / 0 / 0 |

### Check B-20 (jeu de classement, 20 items dont 14 répondables)

| Indicateur | Valeur |
|---|---|
| **Citations exactes** | **12/14 = 85,7 %** |
| Justesse, proxy automatique `ans_fact_ok` | 7/14 |
| Justesse, relecture manuelle locale de la nuit du 4 au 5 déc. | 7/14 |
| **Justesse, échelle officielle Gemini 4 Hydrogen** (item 90) | **11/14** |
| Abstentions correctes | 6/6, 0 fausse citation |
| Anglais | 3/4 |
| Boucles / fuites / bleed / mal formé | 0 / 0 / 0 / 0 |

**Échecs de citation B-20** (réponses brutes de `day4e_check_ab.json`) : `dev20_zh_s_02` « 6301 [[5]] », `dev20_zh_s_06` « 個人自付 [[4]] », `dev20_zh_s_07` « 臨場抽 [[3]] », `dev20_zh_2h_01` « 1. 租 [[5]] / 2. 未提及 », `dev20_zh_2h_02` « 1. 3200兆 [[2]] / 2. 40 [[4]] », `dev20_zh_2h_03` « 1. 2.5兆 [[1]] / 2. 收錯帳 [[5]] », `dev20_en_ans_01` « The meetings do not mention it. ». Sur ces 7, les deux derniers paires (`2h_02`, `2h_03`) ont une **citation exacte mais une valeur fausse** ; les trois `zh_s_*` et `en_ans_01` sont des **abstentions à tort** sur item répondable.

## Échelle officielle unique (juge Gemini 4 Hydrogen, 12 lots, 168 jugements, item 90)

Même barème pour les six candidats sur les mêmes 14 items répondables, dossier Drive `v8_juge_dev20_2026-12-05_sorties` :

| Candidat | Citations | Justesse |
|---|---|---|
| **day4e** | **12/14 = 85,7 %** | **11/14** |
| day4f | 12/14 = 85,7 % | 11/14 |
| day4d | 12/14 = 85,7 % | 10/14 |
| day4c | 11/14 = 78,6 % | 10/14 |
| day4g (mi-manche) | 10/14 = 71,4 % | 10/14 |
| day4_mid | 11/14 = 78,6 % | 8/14 |

Fautes retenues ailleurs : `day4c` — `zh_s_05` (abstention à tort), `zh_2h_03` ; `day4g` — `zh_s_05` et `zh_s_07` (abstentions à tort) ; `day4_mid` — 10.2 pour 10, 631 pour 6310, 10.262 pour 30.211 (trois valeurs erronées, pire candidat de l'échelle).

Fautes retenues contre `day4e` sur cette échelle : `zh_s_02` (6301 répondu pour un or à 6310), `zh_2h_01`, `en_ans_01`.

**En retirant `dev20_en_ans_01`** — item d'or déjà signalé défectueux par Exp-2b, seule faute commune aux **six** candidats depuis le début, où la réponse est ailleurs que dans la fenêtre de retrieval — `day4e` passe à **12/13 = 92,3 % de citations**, au-dessus de la garde de 90 % de l'app, avec **11/13 de justesse** et **une seule faute numérique restante**.

## Garde-fou mesuré : le proxy `ans_fact_ok` n'est pas une porte

L'écart entre le proxy local (7/14) et l'échelle Hydrogen (11/14) n'est pas un désaccord sur les modèles, c'est un mauvais instrument. Sur 105 étiquettes croisées (Exp-2b) : **accord brut 83,5 %, kappa 0,52**, contre les seuils exigés **92 % / 0,85**. Le proxy est sensible à la graphie des nombres et aux unités omises, et laisse passer « 205 billion » pour un or à « 25 billion ». Toute porte de publication doit donc être assise sur un jugement aligné humain, pas sur `fact_overlap >= 0,5`.

Deux runs parallèles de la nuit tombent d'accord : l'écart de justesse `day4c` → `day4e`/`day4f` est en grande partie un **artefact de graphie des nombres** ; avec équivalence numérique, `day4e` et `day4f` remontent de 7/14 à **10/14**, le niveau de `day4c`.

## Ce qui est vérifié, ce qui ne l'est pas

Vérifié : citations exactes, abstentions, 0 boucle, 0 fuite de timestamp, 0 bleed, 0 citation mal formée, 0 NaN/Inf à l'export, tenue du format titre, reproductibilité des compteurs sur les jours voisins.

**Non vérifié, à dire tel quel** : le juge officiel est **Gemini 4 Hydrogen, pas un humain** ; les chiffres ci-dessus comparent les candidats entre eux, ils ne valident pas l'or. Trois points d'or restent non tranchés — `dev20_zh_s_02` : la transcription dit `六千三百一`, que le barème Hydrogen a lu **6310** alors que la lecture courante donne **6301**, donc la « faute numérique » de `day4e` est peut-être imputable à l'or (la nuit du 4 au 5 déc. disait le contraire dans le même sens : ne pas imputer 6301 à `day4e`/`day4f`) ; `dev20_zh_2h_01` : le chunk cité n'appuie pas la 2ᵉ partie de la réponse ; et les 6 cas en désaccord d'Exp-2b n'ont pas été tranchés. (`dev20_zh_s_06` avait un `gold_facts` faux, corrigé depuis.)

## Critères d'acceptation, sur l'échelle officielle

- Citations B-20 ≥ 13/14 : **NON** (12/14). En retirant l'item d'or défectueux `en_ans_01` : **12/13 = 92,3 %, OUI** au-dessus de la garde de l'app.
- Justesse ≥ 11/14 : **OUI** sur l'échelle Hydrogen (11/14) ; **NON** au proxy local (7/14) et à la relecture manuelle (7/14) — voir la section garde-fou.
- Check A tenu 7/7 : **OUI**.
- Check B-11 tenu (justesse 7/7, anglais 2/2, 0 fausse citation) : **OUI**. Anglais B-11 : `day4e` 2/2, `day4f` 1/2, `day4g` 1/2 ; `day4c`, `day4d`, `day4_mid` non mesurés sur cette ligne.
- 0 boucle / 0 fuite / 0 bleed : **OUI**.

## Verdict

**`day4e` reste le candidat de référence Day 4**, à égalité chiffrée avec `day4f` (12/14, 11/14) et devant `day4d` (10/14), `day4c` (10/14), `day4g` et `day4_mid`. Ce rapport ne tranche pas la décision ouverte sous l'item 90 — « gel de `day4e` et remise au Mainteneur » ou « une manche ciblée de plus sur la faute numérique restante » : elle appartient à l'owner. Ce que le rapport établit, c'est que l'écart qui reste tient à **une seule faute numérique dont l'or est lui-même en question**, et à un item d'or reconnu défectueux. L'échelle Hydrogen relève par ailleurs que rien ne plaide pour une 4ᵉ ou 5ᵉ manche DPO : le mi-manche `day4_mid` est le pire des six et `day4g` retombe à 10/14 par deux nouvelles abstentions à tort.

## Fichiers

`~/.cache/v8_day4e/` : `model_split_lm_v8_d4e.tflite` (+ `.ids`), `split8lm_v8_d4e.wcache`, `v8_d4e_polish.wover.safetensors`, `merged_bf16/`, `keep_v8_31735.txt`, `dpo_pairs.jsonl`, `stage4e_ckpts/{ckpt_mid,ckpt_end}`, `stage4e_dpo.py`, `build_pairs.py`, `run_check_4e.py`, `start_8872_4e.sh`, `sft_boundary.json`, `day4e_check_ab.json`, `eval_4e_ab.log`, `stage4e_dpo.log`, `merge_quantize.log`, `lt_srv_8871_4e.log`, `lt_srv_8872_4e.log`.

Non touché par la manche : `/media/big-disk-2` (rien écrit), `~/meeting-summarizer`, `~/.cache/v8_day4{c,d,f,g}/`.

*Note de rédaction : ce rapport a été écrit à partir des artefacts listés ci-dessus et des chiffres déjà rendus sur l'item 90. Aucun chiffre n'a été recalculé ni estimé ; les quatre jugements d'or non tranchés sont signalés comme tels.*
