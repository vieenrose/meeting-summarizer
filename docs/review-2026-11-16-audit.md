# Audit contradictoire de `docs/review-2026-11-16.md`

2026-11-16. Audit indépendant : CPU seul, lecture seule sur le dépôt, aucun GPU, aucun processus lancé ou arrêté, aucune
donnée envoyée à l'extérieur. Code : `/home/luigi/.claude/jobs/c489e4e2/tmp/audit/` (`common.py`, `a1` à `a12`).

- **[C]** = recalculé par mon propre code sur `reports/v5_contr`, `reports/dev_d3`, `runs/student`, `data/v5`, poids du modèle.
- **[L]** = déduit de la lecture du code ou des documents, non mesuré.
- Δ en points vs mobile-v2 sauf mention ; IC 95 % par bootstrap par réunion, stratifié par set, 4000 tirages ; ordre des
  sets : msdev / q12 / ali20 ; filtre de remplissage de l'auteur sauf mention.

## 0. Verdict

1. Les chiffres du tableau §2 sont exacts **[C]**. Mais « `psent3n` bat mobile-v2, P = 0,98 » ne tient qu'en pondérant
   par phrase : q12 pèse 43–47 % des phrases et porte tout le gain. À poids égal par set : **−1,5 [−3,6 ; +0,5]**, P 0,94 ;
   par réunion : −1,2 [−3,3 ; +0,8], P 0,89. Le signe survit partout, la significativité non.
2. « La base est +3,0 pts au-dessus de mobile-v2 » est surtout un effet d'unité : à longueur de phrase égale
   **−0,7 [−3,0 ; +1,5]** ; par 1000 caractères la base est déjà meilleure (−1,27 [−2,07 ; −0,48]) **[C]**.
3. Le fait robuste est « DPO par phrase vs base » : −5,1 [−6,4 ; −3,9], et −4,1 [−5,4 ; −2,7] à longueur de phrase égale.
   `psent3n` n'est pas distinguable de `psent2` ni de `psent2Lrws` **[C]**.
4. Le premier risque n'est pas la sélection (≈ 0,2–0,4 pt) mais la fusion + quantification : déjà mesurée à
   **+6,9 [+4,0 ; +9,8]** sur un bras analogue **[C]**. Le plan la place en P1 avec une tolérance de 1 pt que la mesure
   prévue ne peut pas résoudre.
5. La barre §4 est proche d'un pile ou face pour un modèle réellement meilleur : probabilité de passer le critère 1
   **0,55** si la vérité est l'estimation dev **[C]**.

## 1. Affirmation centrale : recalcul

Reproduction exacte du tableau : `psent3n` 15,0 / 13,3 / 10,5 ; base 19,9 / 20,0 / 13,8 ; mobile-v2 16,2 / 17,6 / 9,6 **[C]**.

Δ groupé `psent3n` − mobile-v2 selon le filtre et la règle de regroupement **[C]** :

| Filtre | micro (auteur, poids par phrase) | moyenne des 3 sets | macro par réunion |
|---|---|---|---|
| aucune (toutes les lignes jugées) | −2,6 [−4,6 ; −0,7] | −2,0 [−4,1 ; −0,0] | −1,6 [−3,7 ; +0,5] |
| auteur | −2,1 [−4,2 ; −0,2] P 0,986 | −1,5 [−3,6 ; +0,5] P 0,941 | −1,2 [−3,3 ; +0,8] P 0,889 |
| le mien, lâche (aucun contenu lexical) | −2,3 [−4,3 ; −0,3] | −1,7 [−3,8 ; +0,3] | −1,3 [−3,4 ; +0,8] |
| le mien, strict (+ méta-commentaire, < 6 car.) | −2,2 [−4,2 ; −0,2] | −1,5 [−3,6 ; +0,5] | −1,2 [−3,3 ; +0,8] |

- Par set (filtre auteur) : −1,2 [−4,9 ; +2,5] / **−4,3 [−7,6 ; −1,4]** / +0,9 [−2,5 ; +4,6]. Un seul set décide.
- Base − mobile-v2 : toutes lignes +1,6 [−0,3 ; +3,5] ; auteur +3,0 [+1,0 ; +4,8] ; strict +3,1 [+1,1 ; +5,0]. Le « +3,0 »
  dépend du filtre (les lignes vides diluent le taux de la base) ; le « −2,1 » en dépend peu.
- Filtre : symétrique dans le code, retire 0 ligne de mobile-v2 ; retire 8,1 % des lignes de la base, 4,7 % de `psent3n`.
  Il joue contre l'affirmation (sans filtre, `psent3n` paraît meilleur). Échantillon lu à la main : 1 / 40 lignes retirées
  avait un contenu réel (2,5 %) ; 4 / 40 lignes courtes conservées étaient du remplissage (≈ 1 % des lignes conservées).
  Le filtre est acceptable. **[C]** pour les comptes, lecture manuelle par un seul lecteur.

## 2. Équité entre formats

Unité du juge **[C]** : caractères de contenu par ligne jugée — base 28,4 / 36,8 / 29,1 ; `psent3n` 23,7 / 32,1 / 24,6 ;
mobile-v2 20,0 / 23,4 / 19,0. Lignes ≥ 35 caractères : base 32 %, `psent3n` 19 %, mobile-v2 1 %. Lignes avec un nombre :
45 / 47 / 26 %, 42 / 46 / 22 %, 41 / 41 / 27 % (comparable ; une ligne avec nombre est 1,5–2× plus souvent contredite
dans les trois systèmes). Le taux monte avec la longueur dans les trois systèmes (base, groupé : 9 / 15 / 16 / 23 / 31 %
pour < 15, 15–25, 25–35, 35–50, ≥ 50 car.).

Deux artefacts d'unité propres à Bolt **[C]** :
- **Titre collé.** `sentences()` (`eval/judge_prose_tx.py`) supprime les sauts de ligne avant de découper : le titre
  `## …` est fusionné avec la première phrase du sujet. 13,5–19,7 % des lignes Bolt, 0 % pour mobile-v2. Ces lignes sont
  plus contredites (base 28 / 25 / 17 % contre 18 / 19 / 13 %). Sans elles : base +3,0 → **+1,9 [−0,1 ; +3,7]** ;
  `psent3n` −2,1 → −2,7 [−4,8 ; −0,7] (moyenne des sets −2,1 [−4,3 ; −0,1]) ; non-supporté ali20 de `psent3n` 7,2 → 5,2 %.
  Artefact du juge ou première phrase réellement plus faible : non séparable sans rejuger ces lignes titre retiré.
- **Longueur de phrase.** Standardisé sur le mélange de longueurs de mobile-v2 : base **−0,7 [−3,0 ; +1,5]** (brut +3,0) ;
  `psent3n` **−3,4 [−5,5 ; −1,5]** (brut −2,1), par set −3,5 / −5,0 / −0,6.

Le DPO a raccourci les phrases : `psent3n` vs base, phrases/session 32,1 → 38,2, 54,9 → 58,8, 28,1 → 30,7, caractères en
baisse. Taux −25 / −34 / −24 % mais contredites/session −10 / −29 / −17 %. Sur msdev, Δ taux vs base −4,8 brut → **−1,2**
à longueur de phrase égale : l'essentiel du gain msdev est un effet de dénominateur **[C]**.

Les trois métriques **[C]** (IC sur la moyenne des sets) :

| | taux par phrase % | contredites / session | contredites / 1000 car. |
|---|---|---|---|
| mobile-v2 | 16,2 / 17,6 / 9,6 | 12,3 / 21,5 / 4,95 | 7,23 / 6,76 / 4,55 |
| base `pbq-n32k` | 19,9 / 20,0 / 13,8 (+3,4 [+1,4 ; +5,4]) | 6,38 / 11,0 / 3,89 (−40 %) | 5,95 / 4,76 / 4,01 (−1,27 [−2,07 ; −0,48]) |
| `psent3n-n32k` | 15,0 / 13,3 / 10,5 (−1,5 [−3,6 ; +0,5]) | 5,75 / 7,81 / 3,23 (−51 % [−59 ; −38]) | 5,51 / 3,73 / 3,80 (−1,84 [−2,70 ; −1,03]) |

`psent3n` par 1000 car., par set : −1,72 [−3,22 ; −0,12] / −3,04 [−4,31 ; −1,96] / −0,76 [−2,38 ; +0,89].

Métrique défendable :
- Taux par phrase : dépend de l'unité, se gagne en coupant les phrases. À garder, pas comme critère principal.
- Contredites / session : récompense la brièveté (la base « gagne » déjà de 40 % en étant 0,6–0,9× plus courte) ; le
  critère « cs ≤ mobile-v2 » de §4 est non contraignant.
- **Contredites / 1000 caractères** : insensible au découpage, comparable entre liste et prose. À prendre comme métrique
  principale, les deux autres rapportées à côté. Elle reste favorable aux textes dilués : la lire avec la densité de
  bonnes réponses.

Conséquence : le signe « base vs mobile-v2 » change avec la métrique. La phrase de la revue « Bolt de base est 3 pts
moins fidèle » n'est pas établie ; « `psent3n` ≤ mobile-v2 » l'est sur 1000 car. et à longueur de phrase égale, pas sur le
taux à poids égal par set.

## 3. Risque de sélection

- Fuite : 0 identifiant de partie ou de réunion commun entre `data/v5/sent_dpo_r3.jsonl` et `data/v5/n32k/{msdev,q12,ali20}` ;
  recouvrement de contenu (12-grammes de caractères) ≤ 1,2 %. **Confirmé [C].**
- Nombre de bras : 7 variantes DPO par phrase (pas ~6) + 7 bras DPO au niveau résumé jugés sur les mêmes sets = 14 **[C]**.

| Bras | Δ micro | Δ moyenne des sets | Δ par seed de génération | écart-type |
|---|---|---|---|---|
| `psent` | −0,4 | −0,2 | | 0,43 |
| `psent2` | −2,1 | −1,5 | −2,0 −1,4 −3,0 −2,0 | 0,57 |
| `psent2L` | −0,4 | −0,0 | | 0,43 |
| `psent2L08` | −1,1 | −0,7 | | 1,07 |
| **`psent2Lrws`** (absent du tableau de la revue) | **−2,7** | **−2,4** | −3,3 −2,7 −2,7 −2,2 | **0,39** |
| `psent3` | −1,3 | −1,2 | (3 seeds) | 0,45 |
| **`psent3n`** | −2,1 | −1,5 | −2,9 **−0,0** −2,9 −2,9 | **1,24** |
| base `pbq` | +3,0 | +3,4 | +4,2 +2,8 +1,6 +3,3 | 0,92 |

- Différences appariées `psent3n` − X (micro) : `psent2` −0,04 [−1,1 ; +1,1] ; `psent2Lrws` +0,6 [−0,5 ; +1,8] ;
  `psent3` −0,9 [−2,3 ; +0,6] ; base −5,1 [−6,4 ; −3,9]. Le choix de `psent3n` parmi ses frères n'est pas étayé **[C]**.
- Malédiction du vainqueur **[C]** : optimisme bootstrap du meilleur de 7 = 0,22 pt (0,27 en moyenne des sets) ; sélection
  sur une moitié des réunions, mesure sur l'autre : −2,76 → −2,38 (rétrécissement 0,38), P(Δ < 0) hors sélection 0,97.
  **La sélection explique 0,2–0,4 pt des −2,1, pas plus.**
- Incertitudes plus grosses que la sélection : règle de regroupement (0,6 pt), seed de génération (σ 1,24, un seed sur
  quatre sans gain), variance du seed d'entraînement jamais mesurée (une seule exécution par bras, seed 0) **[L]**, rounds
  successifs conçus sur ces mêmes sets, et même juge q38 pour étiqueter les paires et pour évaluer **[L]**.
- Paires DPO (4515) **[C]** : la phrase choisie est plus courte dans 60 % des cas (32,8 contre 36,1 car.), contient un
  nombre dans 33 % contre 40 %. Le DPO apprend aussi « plus court, moins de chiffres », cohérent avec la perte de
  couverture `psent3n` − base : **−0,033 [−0,063 ; −0,004]**.

## 4. Grammaire

Confirmé **[C]** :
- Code (`eval/onepass_summary.py`, `rd_grammar`) : `lo = max(2, min(RD_LO_MAX, round(L/36/5)))`, `hi = lo + 2`,
  `sent{lo,hi}` par sujet. Budgets réels : msdev 32k → 7–9 ; q12 32k → 6–8 pour 18 parties sur 24 (aussi 4–6, 5–7, 7–9) ;
  ali20 → 6–8 ; 16k → 3–5 (q12 parfois 4–6).
- Remplissage par réunion (base 32k) : 3,8 / 3,5 / 2,6 lignes jugées, plus 1,1 / 1,1 / 0,5 lignes vides jamais jugées et
  0,5 / 0,7 / 0,2 quasi-doublons ; 16k : 0,0 / 0,6 / 0,4. `psent3n` : 1,3 / 3,3 / 1,4.
- Par position (base msdev) : 0 % en 1–2, 2 %, 1 %, 12 % en 5e, 22 % en 6e, 22 % en 7e, 37 % en 8e, 53 % en 9e. Même
  profil sur q12 (60 % en 8e) et ali20 (54 % en 8e). La revue donne 15 % et 26 % en 5e et 7e : même ordre de grandeur.
- Contradiction des vraies phrases par position (base msdev) : 27,7 / 14,8 / 20,1 / 25,3 / 16,0 / 17,8 / 19,2 / 12,1 / 7,7 %.
  Elle ne monte pas : confirmé.

Affaibli **[C]** :
- « Les phrases forcées ne sont pas plus fausses, elles sont vides » : le **non-supporté des phrases conservées** monte
  avec la position — msdev 3–5 % en positions 1–4, 11,5 % en 7e, 31 % en 9e ; q12 3–8 % → 22 % en 7e, 44 % en 8e. Le
  filtre ne retire pas tout le dommage.
- La position 1 (titre collé) est la plus contredite dans tous les bras : 27,7 contre 14,8 % en position 2 (base msdev),
  19,5 contre 12,8 % (`psent3n` msdev). Non signalé dans la revue.

Cause, non dite dans la revue **[C/L]** : le prompt `PROMPT_PROSE_RD` demande « 2 至 5 句 » par sujet, la grammaire en
impose 6 à 9. Les lignes de remplissage citent littéralement la consigne (« 依要求，每主題 2-5 句 »). Les prompts
d'entraînement DPO portent la même consigne.

Effets de bord de la correction P0a (`RD_LO_MAX=2`, `RD_HI_EXTRA=7`) :
- Le modèle s'arrête **au minimum** quel qu'il soit : base 32k 68 / 63 / 82 % des sujets exactement au minimum (7 ou 6),
  `psent3n` 56 / 55 / 71 %, 16k msdev **89 % à 3** **[C]**. Le minimum × nombre de sujets est donc le vrai contrôle de
  longueur.
- Avec lo = 2 et 3–6 sujets par partie : attendre 10–20 phrases au lieu de 32–38 sur msdev (−40 à −60 %) **[L]**. La revue
  elle-même note « plus court = pire partout ». L'attendu « couverture ≥ » est improbable ; « longueur ≤ » sera vrai, trop.
- Le script en file (`scripts/p0_format.sh`) utilise `RD_LO_FLOOR=2` et `4`, pas les paramètres écrits dans la revue :
  `hi` reste `lo_initial + 2`. Le texte et l'expérience ne décrivent pas la même grammaire **[L]**.
- Alternative moins risquée **[L, appuyé par le 16k]** : aligner prompt et grammaire et déplacer le budget vers les
  sujets (`RD_TOPIC_DIV=10` → 3–5 phrases, `RD_TOPICS` ≈ 6–12 à 32k, prompt mis à jour). À 16k, 3 phrases × ~10 sujets
  donnent la même longueur avec ≈ 0 remplissage. À inclure comme bras de P0a, et vérifier le nombre de sujets et la
  longueur par bras avant de lire la contradiction.

## 5. Plan (§5) et barre (§4)

### (a) Étiquette de saillance P2-B : circulaire

- `data/qa_s40_cal` est la même famille de questionnaires pour les domaines d'entraînement (aishell4, alimeeting, ivod,
  moneyshow) et pour msdev / q12 / ali20 ; d3 est calculé dessus **[C, lecture des fichiers]**.
- Sur les sorties dev existantes **[C]** : P(bonne réponse | une ancre à ±10 s de l'horodatage de la question) = 0,87–0,89
  contre 0,33–0,40 sinon. L'étiquette est quasiment la métrique. 19 % seulement des phrases sont « saillantes » (31 % à
  ±30 s) ; 25–30 % des bonnes réponses arrivent sans ancre proche (9–12 % à ±30 s) : le « non saillant » contient beaucoup
  de faux négatifs. Contradiction des phrases saillantes ≈ non saillantes (12,3 contre 12,8 % pour `psent3n`).
- Conséquences **[L]** : entraîner sur cette étiquette revient à optimiser la politique du constructeur de questions, qui
  définit aussi d3 sur dev — gain en partie par construction, sans fuite de données. L'étiquette porte sur la position
  de l'ancre, pas sur le contenu (jouable en plaçant des ancres). Le prérequis de validation de la revue utilise d3 :
  tautologique.
- Requis : valider et sélectionner sur une famille de questionnaires indépendante (`data/qa_sal*` existe) ou un second
  constructeur, et vérifier que le gain apparaît aussi sur cette famille.

### (b) Fusion LoRA + int4 : risque réel, déjà mesuré

- Bras existants, seed 1, Δ contradiction groupé vs base Q4 livrée **[C]** : LoRA à l'exécution (`prwA1`) −0,4 [−2,7 ; +1,9] ;
  fusion bf16 (`mA1f`) +0,7 [−2,1 ; +3,6] ; **fusion → Q4_K_M sans imatrix (`mA1q`) +6,9 [+4,0 ; +9,8], non-supporté
  15–16 %** ; base bf16 → Q4_K_M sans imatrix (`b0q`) +2,5 [−0,9 ; +6,0], non-supporté 14–20 %. La recette de
  quantification déplace la contradiction de 2,5 à 7 pts : 1 à 3 fois le gain de −2,1.
- Taille de la mise à jour (`v5-dpo-sent3n/step1026`, 16 matrices q/k/v/o échantillonnées) **[C]** : ‖ΔW‖/‖W‖ = 0,20 %
  (0,13–0,39 %). Erreur d'arrondi 4 bits simulée (blocs de 32, 16 niveaux) = 8,1 % de ‖W‖, soit 40× la mise à jour ; la
  fusion ne change que 0,6 % des codes ; projection conservée 0,94 mais bruit ≈ 10× sa norme. Quantificateur simulé, pas
  l'int4 du moteur téléphone.
- `psent3n` a été entraîné sur `bolt-bf16` et évalué en LoRA f16 à l'exécution sur le Q4 imatrix livré : l'artefact
  fusionné puis requantifié n'a jamais existé **[L]**.
- La tolérance « 1 pt » de P1 n'est pas mesurable avec un seed (IC ±3 pts) **[C]**.
- À faire : contrôle « base requantifiée par la même recette » dans le même lot, 4 seeds, même imatrix ; et bras de repli
  **LoRA à l'exécution sur la base quantifiée livrée** (`lora.gguf` 18 Mo, surcoût ≈ 1 % sur les projections d'attention)
  si le moteur fusé peut porter un chemin de rang 16 **[L]**.

### (c) Puissance du test tenu à l'écart

- σ par réunion du Δ apparié (4 seeds) ≈ 6,6 pts (6,0 / 5,7 / 8,1) ; écart-type du Δ groupé sur 43 réunions 1,01 **[C]**.
- Réunions nécessaires, puissance 80 % **[C]** : Δ = 2 pts → **50** (unilatéral 0,10, c'est-à-dire « P ≥ 0,9 ») ou 86
  (bilatéral 0,05) ; Δ = 1,5 → 88 / 153 ; Δ = 1 → 197 / 343. L'effet à poids égal est de 1,5 : viser ≥ 90 réunions.
- Critère 1 de §4 sur un test de la taille de dev, vérité = estimation dev **[C]** : clause groupée 0,81 ; « aucun set
  au-delà de +1,5 pt » 0,58 ; les deux **0,55**. Avec un effet réel rétréci de 0,3 / 0,6 / 1,0 pt : 0,46 / 0,37 / 0,26.
  L'écart-type par set (1,6–1,9 pt) dépasse la limite par set (1,5 pt).
- La revue ne fixe ni la taille du test ni la règle de regroupement. h38 étant de l'IVOD (domaine de q12, où le gain est
  le plus fort), un regroupement par phrase favoriserait `psent3n` : fixer « moyenne des domaines » avant de générer **[L]**.
- Couverture **[C]** : écart-type du Δ groupé 0,015, par set 0,018–0,037 ; seed à seed jusqu'à 0,046. La règle d'arrêt
  de P2 « ≥ 2 pts de couverture » vaut 1,3 écart-type : non décidable sur dev avec 4 seeds. Le critère 2 « ≥ sur 2 sets
  sur 3 » en estimation ponctuelle est un tirage au sort si l'écart réel est < 3 pts.

### (d) Autres manques et alternatives moins chères

- **Critère 2 de §4** : la densité est non contraignante (Bolt déjà +1,6 /k [+1,1 ; +2,2]) et favorise le plus court. Le
  contrôle à longueur égale est correctement construit (rapport de longueur médian 0,98–0,99 ; 61 / 70 / 77 % des items
  mobile-v2 conservés) **[C]**, mais non encore scoré, et le sous-échantillonnage uniforme est une borne basse de ce que
  ferait mobile-v2 réglé nativement plus court **[L]**. Préciser lequel des trois tirages compte.
- **Critère 3** : `psent3n` échoue aujourd'hui sur ali20 (non-supporté +5,1 pts ; +3,1 sans les lignes à titre collé) **[C]**.
- **Second juge** : placé en « Risques », il doit précéder P2, puisque q38 étiquette les paires et note le résultat **[L]**.
- **Leviers sans entraînement non listés** **[L, appuyés par §2]** : retirer le titre de l'unité jugée ; plafonner la
  longueur des phrases dans la grammaire (`{8,120}` → ~`{8,50}` : le taux passe de 9 % à 31 % avec la longueur) ;
  prompt « un fait par phrase » (bras 3 de `docs/v5_round_next_plan.md`, jamais exécuté).
- **Candidats** : porter `psent2Lrws` et `psent2` avec `psent3n` jusqu'au test ; ou fixer le candidat par une règle
  écrite avant (σ de seed la plus faible : `psent2Lrws`).
- **Ordre** : P0c (16k) et P2 changent le candidat après P1 ; le test gelé ne doit être ouvert qu'une fois, sur l'artefact
  quantifié final. Tel qu'écrit, P1 le constitue avant que le candidat soit figé — correct seulement s'il reste fermé
  jusqu'à P4.
- `boot2.py` plante (division par zéro) quand un set n'a pas de fichier (`svd5-n32k`) : à corriger avant d'en faire le
  rapport standard de P0b **[C]**.

## 6. Cinq changements au plan, par ordre d'importance

1. **Avancer fusion + quantification en première porte**, avant tout nouvel entraînement : `psent3n` fusionné et
   requantifié par la recette livrée (imatrix), contrôle base requantifiée dans le même lot, 4 seeds, moteur téléphone ;
   repli LoRA à l'exécution. Motif : +6,9 [+4,0 ; +9,8] déjà observé, mise à jour 40× sous l'erreur d'arrondi.
2. **Corriger la mesure avant de conclure** : titre retiré de l'unité jugée ; métrique principale contredites / 1000
   car., taux et comptes à côté ; regroupement à poids égal par set annoncé d'avance ; second juge avant P2. Motif :
   −2,1 P 0,98 devient −1,5 P 0,94 ; le +3,0 de la base devient −0,7 à longueur de phrase égale.
3. **Dimensionner le test et réparer la barre** : ≥ 90 réunions, règle de regroupement fixée, clause par set remplacée
   par une marge de non-infériorité compatible avec le bruit (≈ +3 pts par set) ou supprimée. Motif : probabilité de
   passer 0,55 pour un modèle réellement meilleur.
4. **P0a : ne pas seulement lever le minimum.** Aligner prompt (2–5 phrases) et grammaire, déplacer le budget vers
   davantage de sujets, ajouter ce bras ; contrôler longueur et nombre de sujets. Motif : arrêt au minimum dans 56–89 %
   des sujets, donc raccourcissement fort attendu avec lo = 2.
5. **P2 : étiquette de saillance validée sur un questionnaire indépendant**, réplication du seed d'entraînement,
   `psent2Lrws` / `psent2` gardés en lice, règle d'arrêt en couverture exprimée avec un IC. Motif : étiquette ≈ métrique
   (0,88 contre 0,37), σ de seed 1,24, frères non distinguables.

## 7. Limites de cet audit

- Aucun rejugement : l'effet « titre collé » et l'accord q38 / second juge restent à mesurer.
- Les sorties de P0 (bras `f2`, `f4`, d3 de `mv2eq*`) n'existaient pas à 06:30 UTC : les effets de bord de §4 sont des
  prédictions, pas des mesures.
- Quantificateur 4 bits simulé ; les bras `mA1q` / `b0q` sont en Q4_K_M sans imatrix, un seed, sur une autre LoRA.
- Variance du seed d'entraînement non mesurable avec les données existantes.
- Échantillon manuel de 80 lignes lu par un seul lecteur.
