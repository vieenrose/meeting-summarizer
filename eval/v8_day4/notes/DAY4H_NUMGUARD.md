# DAY4H — Garde numérique C++ (Exp-1b), RAG_QA seulement

Statut : **ARRÊT au point 2 du arbre de décision (blocage structurel). Aucun code de garde écrit, aucune mesure faite, aucun serveur lancé sur :8875.**

## Ce qui a été fait
- Source clonée (HTTPS; SSH refusé) : `~/.cache/v8_exp1b/mfa5`.
  - Branche `master` = `4484239` (conforme au brief).
  - Branche `v8/day1-suffix-hotkv-guards` : le brief cite `6032c62`, la tête distante est `0686a9a` (fix SWA-512 ring-buffer + `MFA_SWA_SNAPS`, postérieur à `6032c62`). Travail local sur `exp1b_numguard` à partir de `0686a9a`.
- Toolchain présente : `/usr/bin/c++` (g++), `cmake` (`~/.local/bin/cmake`). Build non lancé (inutile tant que le blocage n'est pas levé).
- Lecture seule de `~/.claude/jobs/c489e4e2/tmp/mfa5/build/CMakeCache.txt` : compilateur `/usr/bin/c++`, flags vides.

## Blocage structurel (point 2 du brief)
Le moteur ne reçoit ni les chunks récupérés, ni leurs numéros, ni les bornes de span par chunk :
- `mfa_engine.h` : `generate(const std::vector<int>& ids, const GenerateConfig& cfg, ...)`, `generate_suffix(...)`, `prefill_prefix(...)`, `step(...)` n'acceptent que des ids de tokens. Aucun paramètre de chunk/citation.
- `mfa_guards.h:135-160` (`GenerateConfig`) : aucun champ chunk ; seul `mode` (`TaskMode::RAG_QA = 2`, ligne 19) différencie RAG_QA.
- `mfa_guards.cc:26-27` : RAG_QA n'ajoute que `mode_tag = "RAG_QA"` (framing).
- `mfa_guards.cc:419` : RAG_QA n'impose que les breakers DRY `[` et `|`.
- Le découpage en chunks et le format `[[k]]` vivent dans le prompt construit côté Python (`eval_askengine_tflite`, appelé par `~/.cache/v8_day4g/run_check_4g.py`), pas dans le moteur.

Déduire les numéros par chunk à partir des ids reviendrait à reconstruire un parseur de template Python dans le moteur : c'est l'approximation interdite par le brief. Le garde ne peut donc pas être implémenté fidèlement sans un changement d'interface (ex. passer à `generate` un tableau `chunk_spans` (début, fin, numéros attestés) construit côté Python).

## Chiffres (a)–(e)
Non mesurés (pas de serveur :8875, pas de garde implémenté).

## Décision vivre / mourir
Non prise : le garde n'est pas construit. Avant toute mesure, il faut trancher l'interface (voir ci-dessus).

## Ce que le Mainteneur doit relire
1. Accepter d'étendre l'API `mfa::Engine` avec des spans de chunks fournis par l'appelant RAG_QA (ou refuser et garder le garde côté Python).
2. Confirmer la branche de référence : `0686a9a` (tête actuelle) plutôt que `6032c62`.
3. Aucune écriture sur /media/big-disk-2, aucun processus touché, aucun poids modifié.
