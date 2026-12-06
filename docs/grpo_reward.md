# GRPO E4B : conception de la récompense

Objectif : réduire les notes contredites sans perdre de couverture. Le DPO et les soupes échangeaient l'une contre l'autre.

Pour une réponse à une fenêtre, la récompense vaut :

R = couverture − 0,5·contredites − 0,2·non étayées + 0,05·étayées distinctes

- **Contredites, non étayées, étayées** : verdict du juge Gemma-4-31B sur chaque note, avec le prompt et l'extrait d'eval/judge_prose_tx.py, comme à l'évaluation. Une note qui cite un horodatage absent de la fenêtre compte comme contredite.
- **Couverture** : part des notes « supported » du professeur v5 pour la fenêtre que la réponse couvre. Un seul appel au juge ; le fait peut être réparti sur plusieurs notes. Ce terme empêche la dérive vers la prudence observée avec le DPO.
- **Bonus d'étayées** : petit et plafonné par la règle des 5 notes. Il favorise les fenêtres sans référence (653 sur 4464).
- **R = −1 si la réponse est mal formée** : ligne qui n'est ni NOTE ni NEXT, ou plus de 5 notes. Un NEXT manquant est toléré.
- **Avantage** : R moins la moyenne du groupe (G = 8). On ne divise pas par l'écart-type, pour ne pas amplifier le bruit du juge. Les groupes sans variance sont ignorés.
- **Optimisation** : PPO-clip 0,2, KL k3 vers v1 (β 0,02), lr 5e-6, LoRA QAT sur le graphe mobile.
- **Critère d'acceptation** : sur les 13 sessions de quick12 (4k), contredites < 11 %, couverture ≥ 0,92 et rappel des décisions non dégradé.
