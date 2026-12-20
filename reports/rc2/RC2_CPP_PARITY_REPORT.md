# RC2 (Prime6 v2 Option C) — parité du `mfa::Engine` C++ app Android/iOS (item 164)

Date : 2026-12-19/20. Candidat : `optC_phaseB_opd80.litertlm` (sha256 `34f4607e…c2c1`, main tflite `e2e6ae62…`, `.ids` `e8c6a799…`, identiques aux copies poussées sur les téléphones — `.ids` vérifié sur le Mac).
Référence : sorties LiteRT Python T=0 `decode_v2_1/arms/rc2_v2_1/` (54 parties), serveur `lt_server_v2_1.py` (même moteur C++ `libmfa_main.so` appelé en ctypes + chaîne d'échantillonnage Python) + client `onepass_v2_1.py` + `postproc_v2.py`.

## Verdict

**FAIL au critère tel qu'écrit** (« identique au token près, ou chaque écart expliqué sans effet sur le texte final ») :
0 partie sur 10 est identique au token près, et le texte final diffère. **Mais la cause est établie et ce n'est pas un défaut du port** :

- Les tables v2.1, les masques, les gardes, le post-traitement et les sondes sont identiques à la référence (tests de vecteurs + tables sur appareil + sondes 3/3 sur les deux téléphones).
- L'écart vient du bruit numérique du moteur (graphe int8 3 bpw, KV int8) : le **moteur de référence lui-même** ne se reproduit pas quand on change seulement la taille du bloc de préremplissage (512 → 128, calcul mathématiquement identique) : écart de logits brut médian 0,103 / p90 0,345 / max 1,02 — identique à l'écart app/référence (0,108 / 0,348 / 1,08), et les mêmes pas de quasi-égalité basculent.
- Le texte final de la référence est lui-même instable à ce bruit (bras de contrôle ci-dessous), donc « token-identique » n'est pas un critère atteignable pour ce modèle sur un autre matériel/chemin de calcul ; seule une équivalence statistique de qualité peut l'être (non mesurée ici).
- **iOS : l'iPhone 13 (4 Go) tient le modèle sans être tué par jetsam jusqu'à 29,3k tokens, mais décode à 0,24 tok/s (25× moins vite que le Note10+) : inutilisable.** iPhone 17e indisponible, non testé.

Points ouverts : (1) textes finaux de l'app plus longs que la référence (+27 % en moyenne, 9/10 parties plus longues ; le bras de contrôle n'a pas ce décalage) — non expliqué, la sonde de fin de réponse (EOS) ne montre pas de défaut (voir §6) ; (2) mode « online » (garde en flux de la voie lane) non exécuté sur appareil ; (3) iOS : 1 seule partie sur 6 demandées (vitesse de décodage).

## 1. Écarts trouvés entre la référence v2.1 et l'app (avant PR)

| Écart | Où il est maintenant |
|---|---|
| Exemption de la pénalité de répétition limitée aux tokens numériques/ancres `[m:ss]` + ids d'arrêt (276 ids) ; DRY jamais exempté | `cpp/mfa/decode_ctl.*`, `sampler.cc` |
| Briseurs DRY : tokens contenant `\n : " *` + sous-chaîne `##` (+22) | `decode_ctl.cc` |
| Interdiction d'écritures (Hangul/Cyrillique/Arabe/Thaï/Devanagari ; Kana si < 3 kana dans le prompt) | `decode_ctl.cc`, `MfaSession` |
| 68 ids de séparateurs interdits + garde de début de ligne (runs `-*_`) | `decode_ctl.cc`, `sampler_profile/divider_ids.csv` |
| Masque `<eos>` dynamique jusqu'à MINP caractères de corps (MINP = max(850, min(1480, int(0,74·TARGET_MIN)))) + libérations ctx/max_tokens/loop/rep_stall/anchor_stall | `decode_ctl.cc`, `OptionCDecoder` |
| Garde v2.1 (post_conclusion, title_overlap, sent_replay, divider) post-hoc | `RestartGuard.guardV21` / `cutV21` |
| Flux de continuation : ≤ 2 tours (`##` interdit si 待辦/決定 ou max_ts ≥ 0,82·T_end), garde méta MULTILINE, fin naturelle 300 tokens | `OptionCDecoder` |
| Post-traitement v2nocap (merge6 + K=1 bypass ≤ 2400 + flatten_lists) | `PostProcV2` |

Tout est opt-in et piloté par la carte (`model_cards/prime6-v2-rc2.json`, non enregistrée dans `LlmRegistry` : pas de révision HF épinglée) ; les cartes Prime6-2GB/3.5GB et mobile-v2 sont inchangées (tests). Aucune suppression.

## 2. PR

- Android : https://github.com/vieenrose/PrimeMinutes/pull/60 (base `android`) — CI `test` verte ; 806 tests JVM, tests hôte C++ (`tools/mfa-host-tests/run.sh` : decode_ctl 8 cas / 5 700 pas, 0 écart), vecteurs de référence : 624 gardes v2.1 + 300 réunions post-traitement.
- iOS : https://github.com/vieenrose/PrimeMinutes/pull/61 (base `ios`, brouillon) — `ios/tests/run.sh` complet vert sur le Mac (RC2V21Tests : mêmes 624 + 300 vecteurs), pas de CI configurée sur la branche.
- Pas de fusion, pas d'envoi HF. Contenu de test/diagnostic uniquement en `androidTest` (`Rc2ParityTest`) et `#if VOX_DEV` côté iOS (`Rc2Parity.swift`).

## 3. Tables v2.1 sur appareil (Android Note10+, x86, iOS iPhone 13)

Identiques à la ligne de log de la référence : `exempt=276 script_ban=42304 kana=4886 divider_ids=68 brk2_added=22` (lead_runs vérifiés par les tests hôte).

## 4. Sondes (titre + RAG) — 3/3 sur les deux téléphones

| Sonde | Attendu = obtenu (Note10+ et iPhone 13) |
|---|---|
| rag_answerable | `新台幣三億元 [[1]]。` |
| rag_abstention | `會議記錄中沒有提到。` |
| title | `公司法修正草案重點討論盈餘分配與新股發行規定` |

## 5. Parité sur parties (T=0, ids de prompt HF = ceux de la référence, tailles de prompt égales)

Aucune partie du jeu msdev n'atteint 32k : la plus longue est `alimeeting_R0014_M0093__p0` (29 351 tokens) ; moneyshow max ≈ 19,7k.

### 5.1 Android Note10+ (SD855, 4 threads), 10 parties, 1 seul tirage chacune

« TF » = relecture forcée (teacher forcing) des tokens de la référence (réencodés à partir du texte) à travers toute la pile (pénalités, DRY, masques v2.1) : où l'app n'aurait pas tiré le token de la référence. La colonne « ref-stack » est la même relecture faite par la pile de référence elle-même sur l'AIW : ses échecs sont des artefacts de réencodage (tokens fusionnés, ex. « 三個 » vs « 三 »+« 個 ») ; les échecs de l'app en plus sont de vrais basculements de quasi-égalités.

| partie | prompt | pass-1 tok app/réf | 1er token différent | TF échecs app / ref-stack | |Δ logit brut| méd/p90/max | argmax brut égal | caractères finaux app / réf / contrôle128 | coupe app / réf / contrôle128 | arrêt | décodage (s) | préremplissage tok/s | VmHWM Mo |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ivod_17061__p0 | 9986 | 1590/1069 | 44 | 18 / 10 | 0,10/0,35/1,54 | 98,2 % | 1287 / 1400 / 1055 | pass1:title_overlap / - / - | stop | 440 | 38 | 2934 |
| ivod_11483__p0 | 17518 | 2614/1398 | 179 | 37 / 13 | 0,10/0,35/1,41 | 98,3 % | 2465 / 2185 / 1607 | ext:replay_8gram / - / sent_replay | stop | 966 | 35 | 3002 |
| alimeeting_R0014_M0092__p0 | 25277 | 1760/1915 | 4 | 40 / 2 | 0,10/0,36/1,15 | 98,3 % | 2260 / 1420 / 883 | - / sent_replay / - | stop | 569 | 30 | 3123 |
| alimeeting_R0014_M0093__p0 | 29351 | 2902/1661 | 41 | 45 / 39 | 0,10/0,38/1,71 | 96,9 % | 2412 / 2149 / 2180 | ext:sent_replay / - / - | stop | 1234 | 28 | 3124 |
| ivod_14888__p0 | 18531 | 1637/1550 | 69 | 33 / 0 | 0,09/0,31/1,63 | 98,0 % | 2070 / 1587 / 1870 | - / sent_replay / sent_replay | stop | 456 | 33 | 3124 |
| alimeeting_R8006_M8012__p0 | 18276 | 1432/2199 | 30 | 32 / 22 | 0,09/0,33/1,66 | 98,6 % | 1801 / 1558 / 1742 | - / title_overlap / - | stop | 396 | 34 | 3124 |
| ivod_16741__p0 | 4107 | 1624/837 | 41 | 13 / 0 | 0,10/0,33/1,28 | 98,7 % | 2076 / 1200 / 1791 | - / - / sent_replay | stop | 278 | 42 | 3124 |
| ivod_17156__p0 | 24943 | 1992/2998 | 31 | 36 / 15 | 0,09/0,30/3,05 | 99,1 % | 2516 / 2185 / 2654 | - / title_overlap / - | stop | 639 | 30 | 3166 |
| alimeeting_R0008_M0060__p0 | 23511 | 1619/1873 | 116 | 17 / 9 | 0,11/0,36/1,46 | 98,7 % | 1446 / 854 / 1256 | ext:sent_replay / replan / title_overlap | stop | 880 | 31 | 3166 |
| moneyshow_20260616__p0 | 16809 | 1551/1793 | 12 | 59 / 30 | 0,10/0,36/2,50 | 98,0 % | 2290 / 1657 / 582 | - / sent_replay / - | stop | 496 | 35 | 3166 |

Agrégat (17 293 pas) : écart de logit brut médian 0,097, p90 0,341. L'argmax brut est égal à la référence sur ≈ 98 % des pas ; les 2 % restants sont des quasi-égalités. Longueur finale moyenne : app 2062 / référence 1620 / contrôle 1562 caractères. Tous les arrêts sont `stop` (aucun `length`). Compteurs de garde : pas de libération `ctx/max_tokens/loop` (ctl.released = None partout) ; coupes listées ci-dessus.
Déterministe : deux exécutions de la même partie sur le Note10+ donnent exactement les mêmes 1590 tokens et la même coupe.

### 5.2 Cause de l'écart : bruit numérique du moteur, pas le port

Expériences sur `ivod_17061__p0` (relecture forcée, 1069 pas, tous avec la même pile) :

| Comparaison | |Δ logit brut| médian / p90 / max | argmax brut égal |
|---|---|---|
| référence (bloc 512, 4 threads) vs référence (8 threads) | 0 / 0 / 0 | 1069/1069 |
| **référence (bloc 512) vs référence (bloc de préremplissage 128)** | **0,103 / 0,345 / 1,02** | 1049/1069 |
| référence vs app x86_64 (émulateur, même ids, mêmes tables) | 0,108 / 0,348 / 1,08 | 1055/1069 |
| référence vs app ARM (Note10+) | 0,099 / 0,347 / 1,54 | 1050/1069 |
| app ARM vs app x86 | 0,102 / 0,360 / 1,55 | — |

- Les logits traités ≈ bruts (pénalités négligeables à ces pas) : la chaîne d'échantillonnage est hors de cause ; la divergence naît dans les logits du moteur (déjà 0,015 au pas 0, 0,25 au pas 1).
- Pas de défaut propre à ARM : l'x86 (émulateur) diverge de la référence au même token 44 ; ARM et x86 divergent entre eux au token 98.
- Échecs à la relecture forcée : référence avec bloc 128 → 20 échecs, en grande partie aux mêmes pas (44, 98, 262, 275, 589, 695, 699…) que l'app (14 sur l'émulateur x86, 18 sur le Note10+) ; la référence nominale a 10 échecs (artefacts de réencodage, tous après le pas 761).
- **Bras de contrôle sur les 10 parties** (pipeline de référence complet serveur + client, T=0, garde v2.1, un seul changement : `MFA_PREFILL=128`) : première divergence de texte au caractère 5–83 sur 10/10 parties ; cause de coupe différente sur 7/10 ; longueur finale de 582 à 2654 caractères (ex. moneyshow 582 vs 1657, ivod_17061 1055 vs 1400). L'écart de l'app est dans l'enveloppe de bruit propre à la référence.

### 5.3 iPhone 13 (4 Go, A15) — une partie

Entitlement `increased-memory-limit` + `extended-virtual-addressing` présents (build de dev avec bundle id `tw.com.pesi.primeminutes.rc2parity`, l'app de production non touchée ; son processus d'arrière-plan a été arrêté une fois pendant un test de mémoire).

| | iPhone 13 | Note10+ |
|---|---|---|
| tables v2.1 | identiques à la référence | idem |
| sondes | 3/3 | 3/3 |
| préremplissage 4 107 tok | 29–75 tok/s (selon la chaleur) | 42,3 tok/s |
| préremplissage 29 351 tok | 25,7 tok/s | 28,1 tok/s |
| **décodage 4k / 29k** | **0,24 / 0,24 tok/s** | **6,09 / 2,92 tok/s** |
| empreinte de pointe (phys_footprint) | 914 Mo (4k) / 924 Mo (29k) | VmHWM 2792 / 2810 Mo |
| `os_proc_available_memory` pendant le décodage | 1426–1429 Mo | — |
| tué par jetsam | non, jusqu'à 29,3k | non |

`ivod_16741__p0` en roue libre sur l'iPhone 13 : 1597 tokens pass 1, coupe `pass1:title_overlap`, arrêt `stop`, 6 197 s de décodage. Premier token différent de la référence : 41 (même que le Note10+ ; iPhone vs Note10+ : 163). Relecture forcée : 8 échecs (pas 41, 64, 98, 117, 218, 248, 520, 807), Note10+ : 13 (41, 48, 98, 117, 185, 248…), pile de référence : 0 — mêmes pas, même famille de bruit.

**Contrainte mémoire 4 Go.** Le modèle tient (aucun jetsam, pointe d'empreinte < 1 Go car les poids mappés ne comptent pas), y compris à 29 k de contexte. Mais les poids (≈ 1,9 Go principal + 1,6 Go de cache XNNPACK + 1,7 Go d'embeddings) dépassent le cache de pages d'un appareil de 4 Go : le décodage tourne à 0,24 tok/s, indépendamment du nombre de threads (2 ou 4) et de la présence de l'app de production en arrière-plan ; le préremplissage (par blocs, poids lus une fois par bloc) reste normal. L'hypothèse (relecture des poids depuis la flash à chaque token, ≈ 0,56 Go/s ≈ 1,9 Go / 3,4 s) colle à tous les chiffres, mais je n'ai pas mesuré les défauts de page directement. Conclusion : RC2 n'est pas utilisable sur 4 Go ; il faut garder la même règle de RAM que Prime6-3.5GB (≥ 7 Gio de RAM sur Android, et un appareil iOS de 6 Go ou plus).

Parité sur ≥ 6 parties côté iOS : non tenue (1 partie ; une partie coûte 1,7 h en roue libre + 1 h de relecture forcée). Écarts iOS par rapport à la référence = ceux d'Android (premier token 41 sur la même partie).

### 5.4 Émulateur x86_64 (Android 16, 8 threads) — `ivod_17061__p0`

Roue libre : pass 1 = 1119 tokens, aucune coupe, 0 tour ; premier token différent de la référence : 44 (le même que l'ARM), de l'ARM : 98. Préremplissage 122,6 s (81 tok/s), décodage 223 s, VmHWM 2884 Mo.

## 6. Contrôle de l'arrêt (EOS) — `ivod_16741__p0`

Après le dernier token de la référence, la pile de référence a EOS (106) comme meilleur token traité (28,339 contre 28,457 pour le meilleur brut : quasi-égalité de 0,118) ; la pile de l'app a aussi EOS en tête (28,511). Pas de défaut systématique sur l'arrêt ; l'écart de longueur des textes finaux vient des trajectoires.

## 7. RAM et vitesse (Note10+, 4 threads)

| | mesuré | référence de la tâche (baseline RC2) |
|---|---|---|
| préremplissage @4k | 42,3 tok/s | 56,6 tok/s |
| préremplissage @29k | 28,1 tok/s | 26,9 tok/s @32k |
| décodage @4k / @29k | 6,09 / 2,92 tok/s | — |
| VmHWM | 2,79–3,17 Go (inclut les poids mappés) | 2,112 Gio |

La mesure de la baseline utilise probablement une autre définition (RSS anonyme/PSS) : à comparer avec précaution. Le préremplissage 4k du Note10+ est plus bas que la baseline après plusieurs heures de charge (téléphone sans coque, température) ; non refait à froid.

## 8. Écarts d'implémentation connus (documentés dans le code)

- La garde « online » (voie lane) s'arrête au premier redémarrage de ligne ; l'ordre exact post-hoc de la référence est le mode `postHoc` (utilisé dans les tests de parité). Mode online non exécuté sur appareil.
- Continuation à partir des ids générés sauf si le texte est modifié ; décalages UTF-16 vs points de code ; `\d` approximé ; la réparation d'horodatage n'est pas appliquée sous v2nocap ; `meta_cut` non MULTILINE dans le chemin de la carte livrée (MULTILINE dans le flux v2.1).
- Parties re-tokenisées en réencodant le texte de la référence (les ids générés ne sont pas dans les sorties) : la relecture forcée a donc des artefacts de fusion de tokens, mesurés par la pile de référence (colonne « ref-stack »).
- Diagnostic seulement : `MfaEngine.setForced/forcedTrace/forcedMisses/tableStats` (jamais actifs en production).

## 9. Ce qu'il faut changer pour retirer Prime6-2GB / 3.5GB (rien n'est retiré dans cette PR)

(Détail dans `docs/design/prime6-v2-option-c.md`.)
1. `LlmRegistry` : supprimer `PRIME6_ID` / `PRIME6_2GB_ID` et le choix par RAM ; enregistrer `prime6-v2-rc2` (dépôt HF, révision, SHA-256 ; disposition `mfa/` : embeddings + main tflite RC2).
2. `ModelManager` : épingles et liste de téléchargement du nouveau jeu de fichiers ; retirer les anciennes.
3. Cartes : supprimer `prime6-2gb-v6.json` / `prime6-35gb-v6.json` (et leurs tests) ; `prime6-v2-rc2.json` devient la carte unique (prompt identique à Prime6).
4. Migration : l'ancien modèle reste utilisable jusqu'au téléchargement du nouveau, puis nettoyage des anciens dossiers de modèle et des caches de poids au démarrage ; proposer le téléchargement au lancement suivant. Résumés enregistrés lisibles.
5. Chaînes/docs : textes des réglages, tailles README/guide ; miroirs iOS (registre, gestionnaire de modèles, cartes). **Garder la règle de RAM** : pas de RC2 sur un iPhone de 4 Go.

## 10. Reproduction / artefacts

- Résultats bruts : `harvest/rc2_parity/results/` (`android_note10plus/`, `ios_iphone13/`, `android_x86_emulator/`, `ref_stack_forced/`, `ctl_chunk128_gen/`, `table.md`, scripts `compare.py`, `analyze.py`, `table.py`), scripts AIW `ref_forced.py`, `run_ref_forced.sh`, `run_ctl.sh`.
- Harnais Android : `app/src/androidTest/java/studio/primeminutes/Rc2ParityTest.kt` (`parts`, `forced`, `probes`, `speed`) ; iOS : `ios/App/Reader/Rc2Parity.swift` (`VOX_RC2PARITY=parts|probes|speed`).
- Aucun fichier supprimé sur l'AIW hors de mes propres copies de cache de poids (nettoyées ; `/` à 62 Go libres) ; aucun GPU ; pas d'envoi HF ; pas de fusion.

## 11. État des appareils après les tests

- iPhone 13 : le build de dev `tw.com.pesi.primeminutes.rc2parity` (et ses ~5,4 Go de données) a été désinstallé ; l'app de production `tw.com.pesi.primeminutes` (0.58.1, 42) est intacte. Données de travail sur le Mac : `/Volumes/DevSSD/rc2-ios/` (11 Go, scratch).
- Note10+ : APK de test isolé `studio.primeminutes.androidtest` + 3,6 Go de fichiers de modèle sous `files/rc2/` encore présents (l'app de production n'est pas touchée) ; l'émulateur `pm-rc2` (AVD créé, `~/.android/avd/pm-rc2.avd`) tourne sur training-machine.
