# RC2 (Prime6 v2 Option C) — qualité téléphone : Gate A, Gate B, d3, iPhone 13 4 Go (item 164)

Date : 2026-12-20. Candidat : `optC_phaseB_opd80.litertlm`, sampler v2.1. Référence : `decode_v2_1/arms/rc2_v2_1` (serveur `lt_server_v2_1.py` + `onepass_v2_1.py` + `postproc_v2.py`, LiteRT Python T=0), ref512 pour d3. Suite de `RC2_CPP_PARITY_REPORT.md` (même dossier).

## Verdict

| Porte | Résultat |
|---|---|
| **Gate A** — rejeu des logits (logique app = référence à logits égaux) | **PASS** : 0 écart de token, 0 écart de caractère, 7/7 parties, astral comprise, sur Android x86_64 (émulateur), Android arm64 (**A53**), iOS arm64 simulateur et **iPhone 13 physique**. En mode online (voie de production) : raw/plan/prose 0-diff 7/7 sur A53 et iPhone 13 après le correctif n° 2. |
| **Gate B** — `mfa::Engine` app = moteur de référence à même ISA | **PASS** : logits bit-identiques (hash FNV-1a des V floats à chaque pas, 2 parties × 128 pas) sur x86_64 (émulateur), arm64 (**A53**, mini-CLI sur le téléphone), iOS arm64 simulateur. Entre ISA différentes (AVX-512 PC / AVX2 hôte / AVX émulateur / ARM) : non identique, bruit numérique attendu. |
| **d3** | Aucune différence de qualité mesurable : les 3 IC à 95 % du Δ apparié contiennent 0. |
| **iPhone 13 4 Go** | RC2 inutilisable (0,29–0,38 tok/s, paging) ; aucun des 4 correctifs mémoire testés ne l'améliore. Prime6-2GB : 9 tok/s. |

Conclusion : le port est fidèle. Une fois la logique (Gate A) et le moteur (Gate B) prouvés identiques, l'écart restant entre une sortie téléphone et la référence PC est le seul bruit flottant du changement d'ISA. Ce bruit ne déplace pas d3.

## 1. Gate A — rejeu des logits

Méthode : le serveur de référence enregistre, pour chaque requête et chaque pas, les logits bruts top-K (K = 4096, format `RPL1`, `tools/rc2-parity/lt_server_v2_1_rec.py`). L'app remplace le modèle par ces logits (`replay.h`). Tout l'aval s'exécute réellement : sampler C++ (pénalités, DRY, masques, bans), `OptionCDecoder`, gardes, rounds de continuation, garde méta, post-traitement `merge6`. Le rejeu vérifie aussi, à chaque requête, que le prompt de l'app est identique token pour token à celui de la référence et que chaque token choisi est celui de la référence (STEP MISMATCH sinon). Comparaison : `tools/rc2-parity/compare_replay.py`, qui compare raw, plan, prose `merge6`, raw de la passe 1 et les tokens. Pour l'astral, le Mac a reçu une copie top-512 (`shrink_k.py`), auto-vérifiante : un K insuffisant apparaît comme STEP MISMATCH, et il y en a 0.

7 parties : ivod_16741_p0, ivod_17061_p0, ivod_16741 astral (non-BMP), alimeeting R2108 / R8006, moneyshow 0616 / 0709. Chemins exercés :
- coupes `title_overlap` et `sent_replay` (passe 1 et extension) ;
- `meta_cut` ;
- rounds de continuation (6/7) ;
- texte non-BMP.

`natural_finish` n'est pas exercé, aucune des 7 parties n'y arrive.

**Écarts trouvés et corrigés :**
1. **Prompt de continuation** (`8b33679f` Android, `447e238f` iOS). Chaque round repartait des tokens générés au lieu du TEXTE ré-encodé, alors que le serveur de référence tokenise le prompt rendu. Exemple, ivod_17061 : `237589 237629` généré, contre `177502` après ré-encodage. Les logits changent à partir de là : 61 écarts de token sur 17061 et astral, et 2 fusions sur astral. Avant correctif, l'émulateur avait 0 écart de caractère mais ces écarts de token.
2. **Ordre des gardes dans les rounds en mode online** (`63d99cc1` Android, `22179615` iOS). La garde de redémarrage en ligne arrêtait le round 0 de moneyshow_20260616 sur une phrase rejouée (195 tokens, `ext:sent_replay`). La référence génère le round entier (493 tokens), applique la garde méta d'abord (lignes « (注：…) ») et garde les 636 caractères qui précèdent. Résultat avant correctif : prose finale plus courte de 258 caractères. Correctif : les rounds ne sont plus gardés en ligne. La passe 1 et la fin naturelle gardent l'arrêt en ligne : sans garde méta, leur texte est celui de la coupe post-hoc. Avis Carbon (bridge Gemini) : parité stricte, pas de raison ML de garder l'arrêt en ligne dans les rounds. Un éventuel « supprimer les faits rejoués » doit faire l'objet d'une expérience évaluée séparée. Vecteur doré : `app/src/test/resources/restart_guard/moneyshow_20260616_p0_online.json`, copie identique dans `ios/tests/golden/restart_guard/`. Les modes online et post-hoc doivent tous deux donner la réponse de la référence.
   - Surcoût en tokens : au plus le budget du round, max(96, 1,6·manquant + 96). Sur les 7 parties : +227, +299 et +370 tokens sur 3 parties, 0 sur les 4 autres.
   - Parties concernées : sur les runs téléphone réels, 14 parties sur 95 (≈ 15 %) avaient un round coupé en ligne.
   - Temps : à 2,7 tok/s (médiane A53, Prime6 RC2), environ +85 à +140 s pour une partie concernée ; à 7,4 tok/s (émulateur), +30 à +50 s.

Résultats sur l'APK et la build corrigés :

| Cible | Mode | Tokens | Caractères (raw / plan / prose / pass1) |
|---|---|---|---|
| Android x86_64 émulateur | post-hoc | 0 | 0 |
| Android arm64 **A53** | post-hoc | 0 | 0 |
| iOS arm64 simulateur | post-hoc | 0 | 0 |
| iOS arm64 **iPhone 13** | post-hoc | 0 | 0 |
| Android arm64 **A53** | online | 0 mismatch de pas | raw/plan/prose 0 ; pass1 plus court sur 3 parties (par conception, voir ci-dessous) |
| iOS arm64 **iPhone 13** | online | 0 mismatch de pas | identique à l'A53 |

En online, la passe 1 s'arrête au premier redémarrage. La référence, elle, génère jusqu'au bout puis coupe au même endroit. Le `pass1_raw` de l'app est donc plus court, et les pas enregistrés après l'arrêt restent inutilisés, mais le texte retenu est le même.

## 2. Gate B — moteur à même ISA

Méthode : le moteur de l'app (`mfa::Engine`, `cpp/mfa/`) et la source HF du moteur de référence (Prime6-mfa-engine, compilée telle quelle : `gateb_cli.cc`, NDK / clang iOS, stub OpenMP sous iOS) chargent le même modèle. Ils reçoivent le même prompt, sont forcés sur la même suite de 128 tokens, et enregistrent par pas le hash FNV-1a 64 bits des V floats ainsi que le top-64 (`logit_rec.h`, format `RPH1`). Les deux moteurs utilisent le même runtime LiteRT que l'app.

| Cible | ivod_16741_p0 (prompt 4107) | ivod_17061_p0 (prompt 9986) |
|---|---|---|
| x86_64 émulateur (même AAR LiteRT) | bit-identique (`30ad35f00a6c`) | bit-identique (`4b8659e19258`) |
| arm64 **A53** (CLI sur le téléphone) | bit-identique (`02500448b5e6`) | bit-identique (`ed35ec420888`) |
| iOS arm64 simulateur (CLiteRTLM de l'app) | bit-identique (`f988ef89aebb`) | bit-identique (`8957473850de`) |

Entre ISA différentes, les logits ne sont pas identiques ; c'est du bruit, attendu :
- Hôte TM AVX2 (LiteRT hôte, référence recompilée en x86-64-v3, car le `libmfa_main.so` de l'AIW est en `-march=native` AVX-512) contre l'émulateur (AVX seulement, sans FMA) : 0/128 pas identiques, top-1 identique sur 124 et 126 pas sur 128, max|Δ| 3,5–4,2.
- Chaque cible contre l'enregistrement PC AIW (AVX-512) : 0/8192 valeurs top-64 exactes, top-1 identique sur 122 à 127 pas sur 128, max|Δ| 4,7–6,4.

## 3. d3 (juge d3-turbo, pe 0,3, 43 réunions / 577 questions)

ref = ref512, d3_43 = 0,6627. Sorties téléphone notées en v2nocap (v2 donne le même résultat) ; une seule unité GPU (`optC-d3score-rc2app`, GPU 1).

| Bras | d3_43 poolé app | Apparié | Δ moyen par réunion [IC 95 %] | V/É/D |
|---|---|---|---|---|
| Émulateur (54 parties) | 0,6542 | 43 réunions, Δ poolé −0,0085 | −0,0080 [−0,0443 ; +0,0295] | 14/10/19 |
| Hybride ARM 34 (A53 + Note10+) | 0,6620 | 24 réunions / 321 q : 0,6352 contre 0,6364 | +0,0094 [−0,0418 ; +0,0611] | 9/4/11 |
| Hybride simulateur iOS 7 | 0,6657 | 7 réunions / 90 q : 0,6789 contre 0,6600 | +0,0600 [−0,026 ; +0,155] | 3/2/2 |

Par domaine (msdev / q12 / ali20) :
- ref : 0,63 / 0,65 / 0,69 ;
- émulateur : 0,65 / 0,62 / 0,68 ;
- ARM : 0,62 / 0,65 / 0,69 ;
- simulateur : 0,65 / 0,64 / 0,69.

Réserve : ces sorties téléphone viennent des runs online du 2026-12-20 au matin, antérieurs aux deux correctifs de la Gate A. Le correctif n° 1 change des tokens sans changer le texte, sauf 2 fusions sur astral. Le correctif n° 2 touche ≈ 15 % des parties, celles dont un round était coupé en ligne, et y rallonge la prose. Pour ces parties, d3 n'a pas été re-noté ; il faudrait relancer les téléphones.

## 4. iPhone 13 (4 Go) — avant / après

Décodage à 4107 tokens, 4 threads, 64 tokens mesurés.

| Configuration | Décodage | Défauts majeurs pendant le décodage | Lu sur disque | Pic |
|---|---|---|---|---|
| RC2 rapport précédent (« avant ») | 0,24 tok/s | — | — | — |
| RC2 baseline, ctx 32k / 8k | 0,32 tok/s | ~6,3 M | ~98 Go | 918 Mo |
| RC2 ctx 4608 | 0,38 tok/s | 5,3 M | — | 918 Mo |
| RC2 fixA (madvise) | 0,30 tok/s | 6,29 M | 98 Go | 918 Mo |
| RC2 fixB (`PROT_READ`) | 0,29 tok/s | 6,26 M | 98 Go | 918 Mo |
| RC2 fixC (éviction des tables) | 0,31 tok/s | 5,97 M | 93 Go | 918 Mo |
| RC2 loadreg | 0,29 tok/s | 6,23 M | 97 Go | 918 Mo |
| RC2 meilleurs runs (cache disque chaud) | 0,55–1,35 tok/s | 1,2–3,3 M | 34–51 Go | 918 Mo |
| **Prime6-2GB** ctx 8k–32k | **9,0–9,4 tok/s** (8,0 dans un run) | ~30–49 k | 0,7 Go | 911 Mo |
| Prime6-2GB, prompt 29 351 tokens | 5,0 tok/s (prefill 39) | 52 k | — | 924 Mo |
| Prime6-2GB, premier run à froid | 1,09 tok/s | 1,5 M | — | 911 Mo |

Le prefill RC2 tourne à 64–85 tok/s. Le décodage s'effondre parce que les poids, mappés en fichier, sont expulsés puis relus à chaque token : ~1,5 Go de lecture par token. Le précédent worker avait mesuré `per_layer_embedder` à ~484 Mo dirty / 270 Mo compressés, contre 1553 Mo de cache XNNPACK. Aucun des correctifs mémoire testés ne change l'ordre de grandeur. Sur un iPhone 4 Go, RC2 n'est pas livrable : Prime6-2GB doit y rester.

## 5. PR (non fusionnées) et nettoyage

- Android #60 (`luigi/pm-rc2-v21-parity`, HEAD `63d99cc1`) : `8b33679f` (correctif du prompt de continuation), `5a9bb08c` (rejeu et enregistreur dans le moteur et le harnais), `86ee0fc2` (outils), `63d99cc1` (rounds post-hoc + vecteur doré). Check `test` passé (4 min 2 s) sur `63d99cc1`. Tests JVM `reader.*` passés sur TM.
- iOS #61 (`luigi/pm-rc2-v21-parity-ios`, HEAD `22179615`) : `447e238f`, `6b0f6902`, `01dba274`, `22179615`. Pas de CI configurée ; `ios/tests/run.sh` passe entièrement sur le Mac (one-pass, avec le vecteur doré, et RC2V21Tests).
- Nettoyage : app de dev `tw.com.pesi.primeminutes.rc2parity` désinstallée de l'iPhone 13 ; l'app de prod `tw.com.pesi.primeminutes` 0.58.1 (42) n'a pas été touchée. `/dev/shm/rc2rec` (373 Mo) supprimé sur l'AIW ; `/` à 62 Go libres. Rien publié sur HF. `bmgr` réactivé sur l'A53.
