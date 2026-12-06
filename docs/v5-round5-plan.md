# Round 5 (P2) — DPO par phrase on-policy, format compact — plan du 2026-11-16, révisé 15:45

Statut : **seconde revue reçue : GO pour l'amont (rollouts, jugement, alternatives, comptage des paires),
entraînement suspendu aux corrections du §9** (codées le 2026-11-16, restent les gates et la décision de format).
Relecture du quota avant tout entraînement.
Contexte : `docs/review-2026-11-16.md` §5 P2, §7.2 (barre), §7.7 (format compact), §7.8 (unité du juge) ; rounds
précédents : mémoires `bolt-dpo-long-context`, `pool-pair-labels-noisy`, `rewrite-dpo-closed`, `opd-onpolicy-distill`.

Ce qui a changé depuis la version du matin : unité du juge bornée par la ligne partout (titres non jugés), diagnostic
des « non supportées », filtres de paires (dédoublonnage inter-seeds, plafond par réunion, confirmation à l'extrait
élargi, accord de deux juges), validation par réunion, gardes de sélection (domaine, spécificité), ordre séquentiel
avec arrêt pour futilité, contrôle de circularité par second juge sur tout un seed de dev+.

## 1. Pourquoi un round, et ce qu'il doit rendre

État du candidat `g0mc` (= `psent3n` fusionné, `g0m-q4km.gguf`, format compact), q38, unité bornée par la ligne,
4 seeds, bootstrap par réunion, poids égal par set, contre mobile-v2 :

| | dev (43 réunions) | jeux longs (15, `ps3ncL`) |
|---|---|---|
| contredites / 1000 car. (primaire §7.2) | −2,19 [−2,88 ; −1,53] (−32 %) : **acquis** | −1,29 [−2,11 ; −0,51] (−20 %) : **acquis** (ms 4,6 / 6,8 ; ali 5,7 / 5,6 ; ivod 4,9 / 6,6) ; sans listes −2,18 [−3,01 ; −1,30] (−34 %) |
| taux d'unités contredites | −1,36 pt [−3,03 ; +0,29], P = 0,947 (ms −2,7 ; q12 −0,5 ; ali20 −0,9) | +0,55 [−1,8 ; +2,8] : **non acquis** |
| non supportées | +1,05 [+0,05 ; +2,1] | +4,78 [+3,08 ; +6,52] |
| couverture à longueur égale | +0,158 [+0,115 ; +0,198] | +0,086 |

Variante sans listes (`決定` / `待辦` retirées, décision de format en attente de l'utilisateur) : dev −2,37
[−4,17 ; −0,59] P = 0,997 ; longs −1,16 [−3,55 ; +1,28] P = 0,817. Taux par type d'unité sur les longs : première
phrase d'un sujet 16,2 %, autres phrases 11,8 %, `待辦` 20,0 %, `決定` 18,4 %.

**Référence dev+** (`g0mc-n32k`, 148 réunions × 4 seeds, jugée 15:02) : taux moyen par réunion **14,3 %** ; par set
msdev 13,5, q12 17,0, ali20 9,8, `dpivod` **23,4**, `dpali` 9,1, `dpa4` 6,4 (non supportées 2,3 à 6,4 %). Les 45
réunions ivod jamais vues sont 6 pts au-dessus de q12 (pas un effet du nombre de parties : 22,3 % à une partie, 25,0 %
à deux) : ivod est le domaine où le taux se joue, et q12 le sous-estimait. Par type d'unité sur les trois sets
nouveaux : première phrase 12,9 %, autres 14,1 %, `待辦` 22,3 %, `決定` 23,9 % (`dpivod` : 19,2 / 21,3 / 33,3 / 32,0).
Pas de sortie mobile-v2 sur ces sets : dev+ sert à comparer des bras Bolt entre eux, pas à la barre.

**Diagnostic des « non supportées »** (`eval/unsup_recheck.py`, `reports/v5_unsup/long_m.jsonl`, 291 unités) : la
grammaire n'admet qu'une citation par phrase et le juge ne lit que [−30 s ; +150 s] autour d'elle. Rejugées avec un
extrait élargi (fenêtre citée + fenêtres retrouvées pour chaque proposition, **dans la réunion membre** de la citation),
les non-supportées tombent de

| % des unités | Bolt avant → après | mobile-v2 avant → après | écart avant → après |
|---|---|---|---|
| mslong | 5,1 → 1,9 | 3,3 → 1,0 | +1,8 → +0,9 |
| alilong | 10,7 → 1,9 | 1,8 → 0,7 | +8,9 → +1,2 |
| ivlong | 7,7 → 3,6 | 4,1 → 1,3 | +3,6 → +2,3 |

L'écart de non-supporté est donc surtout un artefact de fenêtre (citation mal placée ou phrase qui fusionne deux
passages), pas de l'invention. Contrepartie honnête : une partie des non-supportées devient « contredite » avec
l'extrait élargi (Bolt +0,8 / +1,5 / +1,3 pt du total, mobile-v2 +0,6 / +0,3 / +0,6) : ~+0,7 pt de plus pour Bolt.
**Contrôle symétrique sur les « contredites »** (`reports/v5_unsup/long_contr.jsonl`) : rejugées avec l'extrait élargi,
39 % des contredites de Bolt (280 unités ; ms 28 / ali 46 / ivod 38 %) et 32 % de celles de mobile-v2 (602 ; 35 / 25 /
32 %) deviennent « supportées » ; rejugées à l'identique, 93 % et 92 % restent contredites (bruit ≈ 5–8 %). L'effet est
donc comparable pour les deux systèmes (la barre contre mobile-v2 n'en dépend pas), mais il n'est pas qu'un artefact de
fenêtre : sur 110 bascules de Bolt, 101 `why` citent un horodatage, souvent **celui de la fenêtre étroite elle-même**,
et 4 des 9 bascules relues par la revue sont de vraies erreurs de binding excusées (本屆 → 第129屆, 公職 → 兼任助理,
T-PAAS → 新興計劃, 希望 → 應). Le juge élargi est plus indulgent : il ne sert de filtre que lorsque la preuve est
**hors** de la fenêtre citée (§3.4).

Le round vise donc le **taux d'unités contredites**, d'abord là où il est haut : premières phrases et items de liste.
Critère de succès (préenregistré, contre la référence du même lot, §6) : Δ taux ≤ −1,0 pt avec P(Δ < 0) ≥ 0,95, sans
perte de couverture à longueur égale (> −0,02) ni hausse du non-supporté (> +1 pt, **mesuré à l'extrait élargi** si
l'extrait cité le dépasse) ni dérive de longueur (> ±10 %), ni drapeau de garde (§6).
Attente honnête : ~35–45 % de chance. dev+ détecte ≈ 1,5–2 pts : l'effet visé est ≥ 2 pts, un effet de 1 pt réel
passera pour nul. `psent2` ≈ `psent3n` ≈ `r4L` (plus de paires de la même distribution n'a rien rendu) ; OPD round 2
était nul. Si le round est nul, `psent3n` reste le candidat final et on passe à la livraison (§8).

## 2. Ce qui change par rapport aux rounds 1–4 (une seule hypothèse)

Les paires r1–r4 viennent toutes des erreurs de la **base** (pool32, format long `budget_800`). Le round 5 change deux
choses liées, rien d'autre (même outil, même recette) :
1. **On-policy** : les unités rejetées sont les erreurs résiduelles de `psent3n`, les choisies ses propres
   alternatives jugées supportées.
2. **Format déployé** : format compact gelé (`RD_SENT_CHARS=36 RD_LO_FLOOR=2 RD_MEET_TOPICS=3,6 RD_LEN_A=500
   RD_LEN_B=250 RD_PART_FLOOR=300 RD_LEN_CAP=1200`, parties de 32k ; P0e clos). Les scripts fixent ces valeurs et
   n'héritent plus rien de l'appelant.

Littérature (recherche du round ; rounds précédents : `docs/v5_round_next_plan.md` §2) :
- **2605.26840** (EMNLP 2025 Findings, préférence apprise de plusieurs métriques imparfaites) : paires lexicalement
  proches générées par le modèle + **filtre d'accord de plusieurs métriques** (≥ 60 % des paires gardées) →
  AlignScore 86,6 contre 62,0 sans filtre ; paires dissimilaires nettement moins bonnes ; ~1000 paires suffisent ;
  ROUGE-L en baisse (36,4 → 33,9) → nos paires minimales, le filtre d'accord q38 ∧ Haiku et la garde de couverture.
- DPO on-policy contre l'hallucination (2512.00706) : l'on-policy apporte l'essentiel du gain ; pas de mesure de
  rappel. SENTINEL (ICCV 2025) : DPO par phrase avec contexte, intervention à la première phrase hallucinée = notre
  préfixe. REFO (AAAI) : paires auto-générées + évaluateur de fidélité, itératif.
- DPO robuste au bruit (ROPO 2404.04102, DPO-PRO 2509.02709, CompassDPO 2603.07211) : utile surtout à bruit élevé ;
  on garde le lissage 0,1 et on réduit le bruit **à la source** (accord de deux juges) plutôt que de changer la perte.
- Négatifs synthétiques (CPO 2310.19347, BUMP, SYNFAC-EDIT) : les permutations d'entités ne reproduisent pas les
  erreurs réelles du modèle → on-policy, pas de corruption synthétique.
- LD-DPO (2409.06411), exploitation de la longueur (2403.19159) : sans objet pour des paires d'une phrase ; filtre de
  longueur ±30 %. Distillation de séquence (2608.29884) : erreurs en hausse sous 1B → SFT close.

## 3. Données

Source : les 212 réunions du pool (moneyshow 43, aishell4 39, alimeeting 46, ivod 76, ivodL60k 8 ; 296 parties à 32k).
Aucune réunion de dev, de dev+, de `data/v5long` ni du test gelé (`scripts/v5_devplus.py`, sortie 1 en cas de fuite :
0 partout, inventaire `data/v5dp/inventory.json` ; une transcription ivod vide de la réserve est exclue).

1. **Rollouts** (`scripts/v5_op5_gen.sh`) : `g0m-q4km.gguf`, format compact, T 0,5, seeds 1–4 → 1184 sorties de
   partie, ~19k unités. Sortie brute et prompt exact conservés (`runs/v5parts/op5-*`, `*.prompts`).
2. **Jugement** q38 (`scripts/v5_op5_contr.sh` : `--strip-titles`, `reports/v5_contr_lu`, la même unité que toute
   l'évaluation). Attendu ~13 % contredites → ~2500 unités, ~6 % non supportées → ~1100.
3. **Alternatives** (`distill/v5_op5_alts.py --verdict contradicted,unsupported`) : K = 8 suites d'une phrase au même
   préfixe, T 1,0, même politique ; jugement q38 de chacune. **La rejetée est rejugée avec l'extrait élargi** dans la
   partie (= ce que le modèle a lu) : champs `wide`, `wide_why` et `wide_far` (le `why` cite un horodatage hors de la
   fenêtre [−30 s ; +150 s] de la citation). `--prefilter` : seules les alternatives qui passeraient les filtres
   déterministes du point 4 sont jugées (le juge q38 est le goulot) ; G1 est mesuré sur ~200 unités **sans** préfiltre.
4. **Paires** (`distill/v5_op5_pairs.py`) : choisie = alternative supportée la plus proche en distance d'édition
   (paire minimale : même fait, détail corrigé — vise le binding 張冠李戴 et garde la spécificité). Filtres :
   - rejetée « supportée » à l'extrait élargi **avec preuve hors fenêtre** (`wide_far`) → **retirée** (artefact de
     citation, pas une erreur à désapprendre) ; « supportée » sur le même passage = indulgence du juge élargi → gardée
     comme candidate, le filtre Haiku (point 5) arbitre ;
   - rejetée sans verdict élargi → retirée ;
   - longueur choisie ∈ [0,7 ; 1,3] × rejetée, **distance relative ≤ 0,5** (le défaut 1,0 ne filtrait rien : r3 avait
     une médiane de 0,60), au plus 2 choisies par rejetée ;
   - **même fait** : la choisie cite à ±30 s de la rejetée (56 % des paires r3 citaient ailleurs) ; choisie sans
     citation → retirée ;
   - **nombre conservé** : une choisie sans nombre quand la rejetée en porte un est refusée (perdre le nombre est la
     façon gratuite d'être « supportée ») ;
   - **dédoublonnage inter-seeds** : même texte rejeté de la même partie gardé une fois, quasi-doublons compris
     (distance relative ≤ 0,2 ; 16,8 % des rejetées) ; même texte choisi une fois ;
   - **plafond de 40 paires par réunion, tous seeds et parties confondus** (les plus proches d'abord) ;
   - champ `kind` : `first` (première phrase d'un sujet), `sent`, `item` (ligne sous un titre exactement `決定` ou
     `待辦`), `invented`
     (non supportée à l'extrait cité **et** non supportée ou contredite à l'extrait élargi) ; `invented` ≤ 15 % du
     fichier (la pousse vers le générique reste le risque de cette famille) ;
   - **arrêt si < 800 paires** (sortie 2). Rendement mesuré sur l'échantillon r3 (148 unités) : 30 % des unités
     contredites donnent une paire avec ces filtres (63 % sans) → attendu **600–900 paires** avant le filtre Haiku
     pour ~2500 contredites : le seuil se joue au comptage, avant tout entraînement ;
   - tant que le format n'est pas tranché, deux fichiers : avec et sans `item` (`--kinds sent,first,invented`).
5. **Filtre d'accord** (`distill/v5_op5_g2.py --n 0 --filter`) : chaque paire est rejugée par Haiku low (CLI, même
   extrait, même prompt) ; ne restent que les paires où Haiku confirme les deux côtés (rejetée non supportée ou
   contredite ∧ choisie supportée). La rejetée d'une paire `invented` est jugée à l'extrait **élargi** (l'extrait
   étroit ne peut que répéter « non supportée ») et le plafond de 15 % est ré-appliqué après le filtre. ~2 appels par
   paire, ≈ 2–3 $. Si moins de 800 paires restent après le filtre : seeds 5–8 des rollouts avant tout entraînement
   (2605.26840 : ~1000 paires suffisent).
6. Validation interne : 12 **réunions** tenues à l'écart (toutes leurs parties ; `dpo_long.py` corrigé, il écartait
   des parties). Clé du cache des log-probs de référence = prompt + préfixe + les deux suites (elle ignorait le
   préfixe) ; un fichier de cache par modèle de base (`ROWS.ref.<md5 du chemin>.json`).

Non retenu : paires « supportée ≻ alternative contredite » aux préfixes sans erreur (8× le coût de jugement) ;
corruption synthétique.

## 4. Gates avant entraînement (aucun GPU d'entraînement si l'un échoue)

- **G1 marge d'apprentissage** : part des unités contredites ayant ≥ 1 alternative supportée sur 8, mesurée sur ~200
  unités **sans préfiltre** (`--limit 200`). Base : 72–80 %. Seuil ≥ 50 %, global ; par domaine pour information. En
  dessous, les erreurs résiduelles sont persistantes → arrêt. Lecture utile en plus : le **rendement en paires après
  filtres** (ligne `yield` de `v5_op5_pairs.py`).
- **G2 précision des étiquettes, avant filtre** (mesurée sur toutes les paires par le passage 3.5) : rejetée confirmée
  ≥ 80 %, choisie confirmée ≥ 85 %, **les deux sur la même paire ≥ 70 %** (les deux taux marginaux peuvent passer avec
  un tiers de paires fausses d'un côté). Sous le seuil conjoint, le bruit à la source est trop fort : le filtre ne
  garderait qu'une minorité atypique → arrêt et constat.
- **G2b nature des paires, après filtre** : je relis 30 paires filtrées avec l'extrait ; part de « réparations » (même
  fait, détail corrigé) contre « évitements » (autre fait ou phrase plus vague) et de paires fausses malgré l'accord.
  Évitements > 50 % → distance relative ≤ 0,5 avant l'entraînement ; paires fausses > 15 % → arrêt.
- **G4 fuite et identité des prompts** : fuite = 0 (fait) ; tokens du serveur = tokens de `dpo_long.py` (fait sur
  4552 tokens, **refait sur 5 prompts réels des rollouts : identiques**). **Déterminisme de la référence** :
  `g0mc-n32k-msdev-s1` **et `dpivod-s1`** régénérés dans le lot r5 doivent être identiques au texte déjà jugé ; sinon
  la référence est régénérée et rejugée en entier dans le lot.
- **Essai à blanc** de `dpo_long.py` sur la base fusionnée (quelques pas, paires r3) avant le vrai lancement.

## 5. Entraînement

- Base : `/home/luigi/models/v5g0m/hf` (`bolt-bf16` + `psent3n` fusionnés) ; la référence DPO gelée est `psent3n`, le
  nouveau LoRA (rang 16) s'empile. `scripts/v5_r5_train.sh ARM ROWS [GPU] [EXTRA]`.
- Recette inchangée : lr 2e-5, β 0,1, NLL 0,2, lissage 0,1, 2 époques, q/k/v/o, dernier checkpoint (aucune sélection
  de checkpoint sur dev). ~3–4 h par entraînement.
- **Ordre séquentiel** (un entraînement à la fois, l'autre GPU juge) :
  1. `r5A` (toutes les paires filtrées, tous les `kind`).
  2. Lecture intermédiaire sur dev+ seeds 1–2 (§6), **contre les 4 seeds de la référence** (`ALLREF=1` : ses seeds
     1–2 sont 0,4 pt sous sa moyenne ; A/A seeds (3,4) contre (1,2) = +0,84 [−0,20 ; +1,91]). Δ ≥ 0 → **arrêt pour
     futilité**, pas de contrôle, clôture (§8).
  3. Δ ≤ −0,5 à l'intermédiaire → seeds 3–4 + entraînement de `r5A-shuf` (`--shuffle-labels`, mêmes paires).
     Entre les deux (−0,5 < Δ < 0) → seeds 3–4 d'abord, `r5A-shuf` seulement si le critère §1 est atteint.
  4. Critère atteint et contrôle passé → réplication avec une 2e seed d'entraînement (obligatoire avant adoption).
- 5b conditionnel : couverture en baisse (> −0,02) → famille **B** (gain de questionnaire par phrase, validations V1 /
  G3 préalables, cf. version du matin) ; dérive de longueur ou d'arrêt → famille **C** (`data/v5/stop_pairs.jsonl`,
  10–15 %). Si l'utilisateur retient le format sans listes : `--kinds sent,first,invented` pour la réplication.

## 6. Évaluation et sélection

- **dev+** = 148 réunions (dev 43 + `dpivod` 45 + `dpali` 45 + `dpa4` 15), 4 seeds, T 0,2, chaîne
  `scripts/v5_dp_eval.sh` (format gelé dans le script) + `scripts/v5_dp_contr.sh` (`--strip-titles`,
  `reports/v5_contr_lu`). Erreur type ≈ 0,6–0,7 pt.
- **Référence** = `g0mc-n32k`, déjà généré et jugé sur dev+ par cette chaîne (même GGUF, mêmes seeds), sous la
  condition de déterminisme de G4. Les bras r5 sont des LoRA appliqués sur ce GGUF.
- **Statistique** (`eval/dp_boot.py`, défauts `CONTR=reports/v5_contr_lu REF=g0mc-n32k`) : Δ moyen par réunion du taux
  d'unités contredites, bootstrap des réunions dans chaque set. Le script n'imprime « MET » que si **toutes** les
  gardes passent (la ligne du critère liste celles qui échouent) :
  - **Δ standardisé ≤ −1,0 pt, P ≥ 0,95** : sur la référence, une unité avec un nombre est contredite 23,0 % du temps
    contre 11,6 %, et le taux monte avec la longueur (8 % sous 15 car., 27 % à 45–60) ; −10 % de car. par unité et
    −10 % d'unités chiffrées valent ≈ −0,9 pt gratuit. Δ standardisé = Σ sur les strates (longueur aux bornes
    15 / 25 / 35 / 45 / 60 × nombre oui / non) du poids de la strate dans la référence × (taux bras − taux référence),
    poids égal par réunion. A/A : +0,70 contre +0,84 brut ;
  - contredites / 1000 car. par réunion : Δ < 0 ;
  - **Δ à poids égal par domaine** (dev+ = 57 ivod + 65 ali sur 148, le test gelé = 24 / 25 / 46 / 25) : < 0 ;
    **non-infériorité par domaine à +3 pts sur la borne haute de l'IC** pour ivod et ali (n ≥ 20), sur l'estimation
    pour ms (10) et a4 (15) où la borne est hors de portée même en A/A ;
  - **spécificité** : part d'unités avec un nombre, caractères par unité, unités par réunion — échec si l'une baisse de
    plus de 3 % relatif avec P ≥ 0,95 (A/A : jusqu'à ±3,5 % sur la part chiffrée à 2 seeds) ;
  - non-supporté : Δ ≤ +1 pt ; au-delà, les non-supportées des deux bras sont rejugées à l'extrait élargi
    (`eval/unsup_recheck.py`) et c'est ce Δ qui compte.
  Couverture d3 et longueur égale sur dev (questionnaires existants) : > −0,02.
- **Règle d'adoption** : critère §1 sur dev+ (4 seeds), aucune garde en drapeau, `r5A-shuf` sans le même effet
  (Δ(r5A − shuf) < 0, P ≥ 0,9), réplication de seed d'entraînement de même signe (IC des deux seeds réunies excluant
  0). **Circularité du juge** (Haiku filtre les paires *et* arbitre : la règle est durcie) : les seeds 1–2 de dev+ de
  `r5A` et de la référence sont rejugés en entier par Haiku low (~15k unités, ≈ 14 $, même extrait et même prompt) ;
  l'adoption exige **Δ selon Haiku ≤ −0,5 pt**.
- **Lecture secondaire préenregistrée** : taux « contredit confirmé à l'extrait élargi » sur le seed 1 du bras et de
  la référence (`eval/unsup_recheck.py --verdict contradicted --modes wide`) : le Δ doit garder le signe du critère.
- Ensuite seulement : Gate 0-bis (double fusion → imatrix → Q4_K_M, non-infériorité contre le LoRA runtime), jeux
  longs `data/v5long` (évaluation principale), puis le test gelé.
- **Test gelé** (#80) : `data/v5test`, 120 réunions (ms 24, ivod 25, a4 46, ali 25 ; sha256 `0f0f1a46…`), lu une
  seule fois pour le candidat final contre mobile-v2. Rien n'y est généré par Bolt, jugé ni lu avant ; sorties
  mobile-v2 et questionnaires produits sans lecture.

## 7. Coûts

| poste | volume | durée / coût |
|---|---|---|
| rollouts pool (GPU0) | 4 seeds × 296 parties | ~1,5–2 h |
| juge q38 : rollouts | ~19k unités | ~2,5 h |
| alternatives + juge | ~3600 unités × (8 + 1) jugements | ~4–5 h |
| filtre d'accord Haiku | ~6000 appels | 5–6 $ |
| entraînement `r5A` | 1 × 3–4 h | puis +3–4 h par bras conditionnel |
| évaluation dev+ par bras | 4 seeds × 148 réunions | génération ~1–1,5 h, juge ~1,5 h par seed sur un GPU |
| second juge (circularité) | ~7,4k appels | ≈ 7 $ |

Quota Claude au 2026-11-16 15:03 : 5 h 12 %, hebdomadaire 61 % (reset dans 46 h) ; relu avant chaque entraînement
(arrêt à 95 %).

## 8. Critères d'arrêt

- G1 < 50 %, G2 conjoint < 70 %, G2b en échec ou < 800 paires → pas d'entraînement ; `psent3n` est le candidat final.
- Lecture intermédiaire Δ ≥ 0, ou 5a nul (IC contenant 0 avec |Δ| < 1 pt) → clôture des rounds « contradiction » ;
  suite = test gelé (#80), moteur téléphone (#81), livraison. P3 (extraire-puis-écrire) seulement si la couverture
  redevient un critère.
- Un round 6 on-policy n'est envisagé que si 5a est adopté **et** G1 reste ≥ 50 % sur les sorties de `r5A`.

## 9. Seconde revue indépendante (2026-11-16) : constats et suites

Verdict : GO pour l'amont, entraînement suspendu aux corrections 1–6. État au 15:45 :

| # | constat | correction | état |
|---|---|---|---|
| 1 | bloquant : la garde de spécificité à −10 % laisse passer tout le critère (nombre et longueur ⇒ taux) | Δ standardisé dans le critère, tolérance 3 %, choisie qui perd le nombre refusée | codé (`dp_boot.py`, `v5_op5_pairs.py`), A/A fait |
| 2 | « paire minimale » non appliquée (`--max-red 1.0`, 56 % citent ailleurs) | `--max-red 0.5`, citation à ±30 s, compter avant d'entraîner | codé ; rendement r3 30 % |
| 3 | le filtre élargi excuse des erreurs fines | retirer seulement si la preuve est hors fenêtre (`wide_far`) ; lecture secondaire préenregistrée | codé (§3.4, §6) |
| 4 | circularité : Haiku filtre puis arbitre | Δ_Haiku ≤ −0,5 pt sur les seeds 1–2 | au plan (§6) |
| 5 | `dp_boot.py` : « MET » ignorait les gardes, non-infériorité sur l'estimation, défauts périmés | gardes dans le critère, borne haute, défauts corrigés | codé |
| 6 | référence d'un lot antérieur | déterminisme `msdev-s1` + `dpivod-s1`, intermédiaire contre 4 seeds (`ALLREF=1`) | au plan (§4, §5) |
| 7 | format non tranché (listes = 21 % des unités, 30 % des contredites) | décision avant les paires ; à défaut deux fichiers | en attente de l'utilisateur |
| 8 | `invented` : confirmation vide, plafond avant le filtre | extrait élargi, plafond après le filtre | codé (`v5_op5_g2.py`) |
| 9 | mineurs : quasi-doublons, titre commençant par 決定, cache de référence sans la base, `budget_op5.json` concurrent | filtres et clé corrigés ; un fichier de budget par seed après la fin des rollouts | codé sauf le dernier |

Réponse de la revue au point « le round vaut-il son coût » : **sans listes**, dev+ passe de 15,1 à 13,3 % (taux
global ; couverture −0,07 non recalculée) et le gain espéré du round tombe à 0,2–0,3 pt (probabilité de succès
15–25 %) → aller au test gelé sans entraînement. **Avec listes**, le round est le seul levier sur le taux. La décision
de format (A garder / B retirer / C variante) conditionne donc le round et revient à l'utilisateur ; d'ici là, tout
l'amont (comptage des paires compris) est fait pour les deux cas.

## 10. Décision de format du 2026-11-16 15:40 : sans listes

L'utilisateur a tranché (« les retirer ») : le résumé compact n'a plus les sections `## 決定` / `## 待辦`.

- **Livrable** : génération arrêtée à l'en-tête `## 決定` (prompt et grammaire inchangés, donc sujets identiques à ceux mesurés ;
  le téléphone économise le décodage des listes).
- **Évaluation** : chaque bras est coupé par `eval/strip_lists.py ARM ARMNL sets` (exact, sans génération ni nouveau jugement),
  puis lu contre la référence `g0mcNL-n32k` (défaut de `eval/dp_boot.py`).
- **Référence dev+ sans listes** (148 réunions, 4 seeds) : taux 13,08 % contre 14,28 % avec listes, Δ −1,20 [−1,65 ; −0,75] ;
  standardisé −1,65 [−2,10 ; −1,19] ; non supporté 4,39 % (−0,76) ; c/1000 car. 4,24 (−0,58) ; longueur −18 % ; unités par
  réunion −21 %. Par domaine : ivod 19,5 % (−2,5), ali 9,1 % (−0,3), a4 5,5 % (−0,9), ms 13,5 % (inchangé, pas de listes).
- **Paires du round 5** : plus de `kind=item` (`v5_op5_pairs.py --kinds sent,first,invented` par défaut ; `v5_op5_alts.py` ne
  génère plus d'alternatives pour les unités situées après `## 決定`).
- **Portée du round 5** : la revue estimait le gain restant à 0,2–0,3 pt une fois les listes retirées ; la chaîne amont en cours
  est menée jusqu'au comptage des paires et aux gates, l'entraînement n'est lancé que si le rendement le justifie. Le chemin par
  défaut est le test gelé sans entraînement, une fois le candidat final fixé par l'utilisateur.
