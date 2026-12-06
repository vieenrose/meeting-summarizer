# DAY4I — Garde numérique côté appelant (Exp-2a) — rapport final

## Décision: TUER le garde (version actuelle)
Critères de Carbon atteints sur les deux seuils: p95 +5000 ms (> 400 ms) et fausses re-requêtes 9,7 % (> 2 %). Le garde ne corrige aucun cas numérique et dégrade 2 réponses.

## Méthode
- Moteur inchangé: `lt_server_v8.py` (entrée day4e), `model_split_lm_v8_d4e.tflite`, port :8875, 4 threads CPU, seed fixe 1234 (les deux bras partent de la même première génération; 31/31 identiques).
- Module: `~/.cache/v8_exp2a/numguard.py` (stdlib seule). Tests: `~/.cache/v8_exp2a/tests/test_numguard.py` — 9 tests OK, dont 3200 MW contre 3000 MW et 2,5 trillion contre 2 trillion.
- Jeu: dev20 (20) + B-11 (11) = 31 items. Résultats: `results/numguard_summary.json`, `results/numguard_rows.json`, journal `results/numguard_run.log`.
- Charge: machine partagée avec d'autres serveurs, latences bruitées.

## (a) Cas numériques: corrections
Aucune correction. Aucun cas numérique n'est corrigé (`corrected: []`).
- Point de départ: avec seed fixe, les cas `dev20_zh_s_02` (6301) et `dev20_zh_s_06` ne sont pas en échec numérique. Le `6301` passe en OFF. L'échec day4e ne se reproduit pas à seed fixe (day4e était sans seed) — la liste « 3 cas tflite-only » ne tient pas en seed fixe.
- Les échecs restants (`2h_02`, `2h_03`, `s_06`, `s_07`, `2h_01`, `en_ans_01`) ne sont pas des erreurs de valeur détectées par le garde; `2h_02` (3200兆 = 三千兩百兆, 40 GW) échoue sur les faits/unités, pas sur la valeur.
- Regressions (`off_pass` vrai → `on_pass` faux):
  - `dev20_zh_s_05`: OFF `30.211億 [[5]]` (gold accepte 30.211億元). Le garde signale `30.211億` car le chunk écrit « 30.211 » sans unité: échelle différente (3,02e9 ≠ 30,211). Faux positif. La re-requête donne `14家銀行 [[4]]` (faux).
  - `Q10_en_crosslingual`: OFF `250 billion US$ [[2]]` est FAUX (le chunk dit 250億 = 25 billion). Le garde a bien détecté l'erreur, mais la re-requête a basculé en chinois (`兩百五十億美元`, correct) et le harnais EN compte la sortie chinoise comme échec. Détection juste, correction pénalisée par la langue.
- Cause de la bascule de langue (vérifiée à la lecture du code): `_lang_hint` regarde tout le message, dont les extraits chinois. Un item EN aux extraits chinois reçoit donc la consigne en chinois. Corrigé: `dev20_en_ans_02` produit du texte brouillé (`五千三五千四 [[2]]`).

## (b) Texte propre
- Fuite de consigne: 0 / 31. Doublon de lignes: 0 / 31.
- Mais la re-requête dégrade le texte: `2h_03` → `2. 1 [[5]]`; `en_ans_02` → `五千三五千四`; `Q10` → langue changée.

## (c) Latence, 31 cas (p95, s)
- OFF: 4,82 s. ON: 9,82 s. Delta: +5000 ms (critère: > 400 ms).
- Surcoût d'extraction + vérification: max 0,34 ms (négligeable). Le coût vient de la seconde génération (4 re-requêtes sur 31).

## (d) Fausses re-requêtes
- 4 re-requêtes sur 31 (12,9 %). Dont 3 déclenchées sur une réponse déjà correcte à l'arrivée (`s_05`, `en_ans_02`, `Q10`) → 9,7 % (critère: > 2 %). `2h_03` est une vraie violation non réparée.

## (e) Check A (3 réunions: ivod_17156, moneyshow_20260616, alimeeting_R0014_M0093)
- Titres de msdev et ali20: identiques OFF / chemin garde (TITLE = passthrough, 1 appel).
- ivod_17156: fenêtre 1 diffère entre deux appels identiques (« 交通委員會：衛星廣播法與元旦春假維安 » vs « 交通委員會審議修正案與元旦春假維安 »). Le garde n'intervient pas sur TITLE (test unitaire: 1 appel, aucune modification). Cause probable: non-déterminisme moteur (réutilisation KV, « reused » dans le log serveur). Non vérifié par un second run OFF.
- Single-line: 3/3 sur une seule ligne. Bleed: 0/3 (`format_bleed` faux). Identique à day4e pour ces 3 réunions.

## (f) RSS serveur :8875
- 4,88 GB (VmRSS 4 878 488 kB) en fin de mesure.

## Branche optionnelle (fausse abstention, réussie en < 60 min)
- Déclencheur: phrase « ne mentionne pas / 沒有提到 » sur une question à réponse. Re-requête unique avec « si une valeur apparaît dans les extraits, cite-la avec son [[k]] ».
- 21 cas à réponse: 2 déclenchés (`dev20_en_ans_01`, `dev20_zh_2h_01`). Rétablis: 0. Faux déclenchements: 0. Régressions: 0.
- Donc: `dev20_en_ans_01` reste en échec (« The meetings do not mention it. » même après re-requête).

## Ce que l'app devrait implémenter si le garde est rouvert (non recommandé en l'état)
1. Normalisation identique: chiffres arabes avec virgules de milliers et virgule décimale (2,5); caractères chinois (零一二兩三…十百千萬億兆點) avec parse par sections (六千三百一 = 6301; 二點五 = 2,5); échelles collées (2兆, 3000萬) et anglaises (trillion, billion, million, thousand, hundred).
2. Quantités « vérifiables » = unité présente OU ≥ 2 chiffres (chinois: valeur ≥ 10).
3. Correction de la langue de consigne: utiliser la langue de la question/du system prompt, pas celle des extraits.
4. Comparaison d'échelle: gérer le cas « nombre nu dans le chunk, unité ajoutée par le modèle » (faux positif `s_05`).
5. Ne pas re-requêter quand la violation est sur un nombre dont l'unité seule diffère (sinon régression).
6. Budget: une re-requête double la latence du tour concerné; sur appareil ce coût est le vrai critère.

## Hygiène
- Aucun fichier écrit dans `~/.cache/v8_day4e`, `~/.cache/v8_exp1a`, `~/.cache/v8_day4f|4g`, `~/.claude/jobs/**` ni `/media/big-disk-2/**` (le serveur lit les poids via `/media/big-disk-2/bolt/tmp/ltwork_sft5cC1`, lecture seule).
- Disque `/`: 82 Go libres (garde ≥ 70 respecté). Aucun GPU, aucun poids modifié, aucun merge.
- Serveur :8875 arrêté après mesure pour libérer ~4,9 GB RAM. Les ports :8871, :8851, :8872 n'ont pas été touchés.
- Note: les tâches Orca `task-update` refusent sans run lié (« No Run is bound »), donc aucune étape intermédiaire n'a pu être publiée.
