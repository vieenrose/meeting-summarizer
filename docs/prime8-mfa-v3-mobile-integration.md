# Prime8 — intégration mobile du garde v3 (`mfa::Engine`)

Blueprint Android (`mfa_jni.cpp` + `OnePassLane` / `AskEngine`) et iOS (`MfaSession` + `OnePass`) pour
embarquer le moteur `tools/litert_fused/mfa5_v8` (PR #10) avec le garde **BRIEF_500 v3**, sans effet sur
TITLE ni RAG. Le harnais de parité hôte qui valide ce contrat est dans `eval/v8_litert_parity/`.

> Périmètre : les sources applicatives (`mfa_jni.cpp`, `OnePassLane`, `AskEngine`, `MfaSession`, `OnePass`)
> vivent dans les dépôts d'app, pas ici. Ce document fixe le contrat d'appel côté moteur ; les noms de
> classes mobiles sont ceux de la demande d'intégration, à ajuster si l'app les renomme.

## 1. Contrat en une page

| Mode (`mfa::TaskMode`) | Config à passer à `Engine::generate` | Garde v3 | Vocab requis |
|---|---|---|---|
| `SUMMARY_BRIEF_500` (OnePassLane / OnePass) | `make_brief500_v3_config(eos)` | **ON** (heading cap, ramp [446,488], +18, stop dur 496, bloc dup 5-CJK, DRY 0,8/1,75/2/128 + briseurs légaux) | `set_vocab_pieces` **puis** `set_vocab_text_pieces` |
| `TITLE` | `GenerateConfig{mode=TITLE}` (35 tokens, stop `\n`) | OFF | `set_vocab_pieces` (+ text pieces pour le stop propre) |
| `RAG_QA` (AskEngine) | `GenerateConfig{mode=RAG_QA, max_new=256}` | OFF | aucun spécifique |

Règle : **`make_brief500_v3_config()` ne s'appelle que pour BRIEF_500**. Jamais pour TITLE, RAG, ni pour un
mode inconnu (défaut = RAG non gardé, pas BRIEF).

## 2. Vocab : `set_vocab_pieces()` + `set_vocab_text_pieces()`

Le garde v3 reconstruit `tokenizer.decode(ids, skip_special_tokens=True)` token par token. Il lui faut,
pour chaque id `[0, vocab)` du vocabulaire SentencePiece **embarqué dans le modèle** (pas un fichier
tiers — c'est ce qui garantit que les ids correspondent au graphe) :

- `pieces[i]` = `decode([i], skip_special_tokens=False)` (UTF-8) — classification (briseurs, FSM) ;
- `text[i]` = texte contributif : `convert_ids_to_tokens(i)` avec `▁` → espace ;
  pour un token **byte-fallback** `<0xHH>` non spécial, `text[i]` = l'octet brut (1 octet) ;
- `flags[i]` : bit0 = spécial (token ajouté `special=True`, ignoré dans le texte), bit1 = byte-fallback
  (`<0xHH>` non spécial). Un token spécial qui ressemble à `<0x41>` reste **spécial seulement**.

Pour Gemma-4 (`/dev/shm/g0m_rco`) : 262 144 ids, 24 tokens ajoutés (tous spéciaux), 256 byte-fallback.
Référence de dérivation : `parity/guard_v3_parity.py::export_vocab` (PR #10) ; équivalent hôte et testé :
`eval/v8_litert_parity/mfa_vocab.py::export_vocab` (+ `fingerprint`).

Ordre obligatoire, **une fois** à l'init de la session (pas par requête) :

```cpp
// pieces/text : std::vector<std::string> de taille == engine.vocab() (complétée par "" si le modèle a un
// vocab réduit/paddé) ; flags : std::vector<uint8_t> même taille.
engine.set_vocab_pieces(pieces);              // 1) toujours en premier
engine.set_vocab_text_pieces(text, flags);    // 2) requis par BRIEF v3 (et TITLE '\n' propre)
```

Garde-fou : BRIEF v3 / TITLE sans l'étape 2 est une erreur de contrat. Le shim hôte renvoie `-2`
(`ContractError`, HTTP 409) **avant** le prefill ; côté mobile, faites échouer `OnePass` tôt de la même façon
(`require(vocabTextSet)`) plutôt que de produire un résumé non gardé.

Les blobs vocab (`pieces`, `text`, `flags`) sont ~262 144 entrées : les générer **hors-ligne** au build du
modèle (un seul fichier `vocab_v3.bin`, layout **entrelacé par token aligné sur `guard_v3_cli.cc` (PR #10)** :
`u32 V`, puis `V × {u8 flags, u32 plen, piece, u32 tlen, text}`) et le charger via `mmap` ; ne pas recalculer à chaud depuis le tokenizer sur le
téléphone. Empreinte de contrôle : `fingerprint(pieces, text, flags)` loguée par l'hôte (`_meta.vocab_fp`)
— à comparer au log mobile.

## 3. Android — `mfa_jni.cpp`

```cpp
struct Session {
    std::unique_ptr<mfa::Engine> eng;
    bool vocab_text_set = false;
    int  eos = 1;                               // <eos> ; stops = {106 (<turn|>), 1, 50}
};

extern "C" JNIEXPORT jlong JNICALL Java_..._nativeOpen(JNIEnv* e, jobject, jstring dir, jstring main,
                                                        jint ctx, jint threads, jstring wcache) {
    auto* s = new Session;
    s->eng = std::make_unique<mfa::Engine>(cstr(e, dir), cstr(e, main), ctx, threads, cstr(e, wcache));
    return reinterpret_cast<jlong>(s);
}

extern "C" JNIEXPORT void JNICALL Java_..._nativeSetVocab(JNIEnv* e, jobject, jlong h,
        jobjectArray pieces, jobjectArray text, jbyteArray flags) {
    auto* s = reinterpret_cast<Session*>(h);
    s->eng->set_vocab_pieces(to_vec(e, pieces));                       // 1)
    s->eng->set_vocab_text_pieces(to_vec(e, text), to_u8(e, flags));   // 2)
    s->vocab_text_set = true;
}

// mode: 0 BRIEF_500, 1 TITLE, 2 RAG_QA  (valeurs de mfa::TaskMode)
extern "C" JNIEXPORT jintArray JNICALL Java_..._nativeGenerate(JNIEnv* e, jobject, jlong h, jint mode,
        jintArray ids, jint maxNew, jobject cb /* token sink */) {
    auto* s = reinterpret_cast<Session*>(h);
    mfa::GenerateConfig cfg;                         // défaut = non gardé
    switch (mode) {
        case 0:  if (!s->vocab_text_set) throw_contract(e);
                 cfg = mfa::make_brief500_v3_config(s->eos);           // SEUL appel de make_brief500_v3_config
                 if (maxNew > 0) cfg.max_new = maxNew; break;
        case 1:  cfg.mode = mfa::TaskMode::TITLE;   cfg.title_max_tokens = 35; break;
        case 2:  cfg.mode = mfa::TaskMode::RAG_QA;  cfg.max_new = maxNew > 0 ? maxNew : 256; break;
        default: throw_illegal(e, "mode inconnu");   // jamais BRIEF par défaut
    }
    cfg.eos_token_id = s->eos;
    cfg.final_logit_softcap = 30.0f;  // requis pour les exports Prime8 .tflite NON softcappés (gate certifié softcap=30)
    // …appeler s->eng->generate(ids, cfg, on_token, &stats) et renvoyer les ids.
}
```

Points d'attention Android :

- **Un `Engine` par process, une requête à la fois** (le cache KV est partagé). Sérialiser `OnePassLane` et
  `AskEngine` sur un même exécuteur mono-thread ; `Engine::cancel()` est le seul appel thread-safe.
- **Reprise de préfixe KV** : `Engine` réutilise le plus long préfixe déjà en cache. Passer BRIEF → RAG sur
  un préfixe différent est sûr (le préfixe commun seul est réutilisé). Si vous voulez une garantie
  « zéro état partagé » entre modes (tests de non-régression), posez `MFA_NO_REUSE=1` (lu au prefill) —
  coût : prefill complet à chaque requête, donc à réserver aux tests, pas à la prod.
- **Softcap logits** : l'export `.tflite` Prime8 n'applique **pas** `30·tanh(x/30)`. Côté mobile, poser
  `cfg.final_logit_softcap = 30.0f` sur `mfa::GenerateConfig` (PR #10) pour les exports non softcappés —
  `Engine::generate`/`generate_suffix` appliquent alors `30·tanh(x/30)` AVANT `guard.apply_logits`, exactement
  comme le shim hôte (`softcap=30`, vérifié par `SOFTCAP30_PARITY`). Laisser `0.0f` seulement si le graphe
  embarque déjà le softcap.
- **Tokens d'arrêt (`stops`) — contrat ABI `mfap-2`** : `mfap_generate` utilise la liste du demandeur, sinon
  l'ensemble par défaut du moteur `{106, 1, 50}` (`mfap_get_stops` / `mfap_set_stops` ; `nstops == 0` ne veut
  jamais dire « aucun token d'arrêt », et `mfap_set_stops(h, NULL, 0)` restaure ce défaut). Comme
  `Engine::generate`, il **écrit le token d'arrêt dans `out`** avant de sortir de la boucle : la liste renvoyée
  est identique token par token à celle du moteur livré. Côté mobile, décoder avec `skip_special_tokens` (ou
  retirer la dernière id si elle appartient à `stops`). Un harnais qui omet le token d'arrêt ne certifie rien :
  c'est précisément ce que le gate `STOPTOKEN_PARITY` refuse depuis cet arbitrage
  (`eval/v8_litert_parity/softcap0_parity_fixture.cc`, sans GPU ni poids).
- Threads : 2–4 selon le SoC ; `MFA_PREFILL=512`. NE PAS poser `MFA_NO_PIN=1` en prod Android : sur SoC
  big.LITTLE, le pinning par défaut (`pin_upper_cores()`) garde XNNPACK/OpenMP sur les gros cœurs ; `MFA_NO_PIN=1`
  est réservé aux benchmarks hôte multi-workers partagés.
- **SWA > 512** : pour réutiliser un préfixe > 512 tokens entre TITLE ↔ BRIEF sans re-prefill complet, utiliser
  `fork_kv_pos()` (snapshot SWA à la demande si `pos > C_swa`, PR #10 P1-2) / `rewind_kv_pos()` ; sans snapshot
  correspondant, le rewind masqué est refusé sur moteur split — re-prefiller alors.

### `OnePassLane` (BRIEF) et `AskEngine` (RAG/TITLE)

```kotlin
class OnePassLane(private val s: MfaSession) {
    // prompt = build_brief_prompt(transcript) → ids (chat template, enable_thinking=False)
    fun brief(ids: IntArray): String = s.generate(MODE_BRIEF, ids, maxNew = 512)   // garde v3 ON
    fun title(ids: IntArray): String = s.generate(MODE_TITLE, ids, maxNew = 35)    // garde v3 OFF
}
class AskEngine(private val s: MfaSession) {
    fun ask(ids: IntArray): String = s.generate(MODE_RAG, ids, maxNew = 256)       // garde v3 OFF
}
```

`MfaSession.generate` ne déduit jamais le mode du texte du prompt : le **mode est un paramètre explicite**
de l'appelant (comme `task_mode` dans le serveur hôte). Pas de défaut BRIEF.

## 4. iOS — `MfaSession` + `OnePass`

Même contrat via **Objective-C++** (`mfa_ios.mm`, sans JNI) : `libmfa` n'exporte pas de symboles
`mfa_set_vocab_*` (seuls `mfa_open/mfa_prefill/mfa_step/mfa_close/…`) ; appeler directement le C++ `mfa::Engine` :

```objc++
final class MfaSession {
    // backing: std::unique_ptr<mfa::Engine> eng; (dans le .mm)
    func loadVocab(_ v: VocabV3) {                       // v = vocab_v3.bin mmap (layout entrelacé §2)
        eng->set_vocab_pieces(v.pieces);                 // 1) mfa::Engine C++
        eng->set_vocab_text_pieces(v.text, v.flags);           // 2) eng->set_vocab_text_pieces(text, flags) en C++
        vocabTextSet = true
    }
    func generate(_ mode: TaskMode, ids: [Int32], maxNew: Int) throws -> String {
        if mode == .brief500 && !vocabTextSet { throw MfaError.contract }
        return try native.generate(mode.rawValue, ids, maxNew)   // même switch que le JNI
    }
}
struct OnePass { let s: MfaSession
    func brief(_ ids: [Int32]) throws -> String { try s.generate(.brief500, ids: ids, maxNew: 512) }
    func title(_ ids: [Int32]) throws -> String { try s.generate(.title, ids: ids, maxNew: 35) }
}
```

Spécifiques iOS : `vocab_v3.bin` dans le bundle (lecture `mmap`, `.alwaysMapped`) ; le mode « Low Power »
réduit les threads → ne pas changer `threads` entre deux requêtes d'une même session ; pas d'API privée.

## 5. Garanties d'isolation TITLE / RAG

1. `make_brief500_v3_config()` est le **seul** constructeur qui active `brief_guard.v3.enabled` et
   `dry.brief_v3_breakers`. `GenerateConfig{}` par défaut les laisse à `false` (DRY multiplier 0).
2. Dans le moteur, le garde v3 et les briseurs sont conditionnés par `cfg.mode == SUMMARY_BRIEF_500`
   (tests `test_brief_v3_guards` section 6 du PR #10).
3. Vérifié par le harnais hôte (mêmes constantes que ci-dessus) :
   `mfap_describe_config` — BRIEF : `v3_enabled=1`, `max_h2=3`, ramp 446/488/496, `dup_ngram=5`, DRY 800/128,
   `max_new=512` ; TITLE : `v3=0`, `dry=0`, `max_new=35` ; RAG : `v3=0`, `max_new=256` — même quand l'appelant
   demande `use_v3=true` pour TITLE/RAG (test `test_config_isolation_per_mode`).
4. Comportemental : après un historique répété, DRY modifie des logits en BRIEF et **0** logit en TITLE/RAG
   (`test_dry_only_in_brief_mode`) ; une séquence BRIEF → RAG → TITLE → BRIEF sur le même moteur redonne un
   BRIEF **identique** (smoke live, `smoke_live_2threads.log`).
5. Côté serveur hôte, `_meta.guard_v3` est `true` ⇔ BRIEF, et la parité (`eval_prime8_litert_parity.py`)
   échoue si ce n'est pas le cas (gate `isolation`).

## 6. Valider avant livraison (hôte, CPU, 2 threads)

```bash
cd eval/v8_litert_parity
./build_shim.sh                                           # -j2, hors-arbre, ~4 s
/home/luigi/.venvs/vllm/bin/python -m unittest -v test_litert_parity           # unitaires + smoke 2 threads
/home/luigi/.venvs/vllm/bin/python eval_prime8_litert_parity.py --dry-run     # inputs + auto-vérif des scorers
/home/luigi/.venvs/vllm/bin/python eval_prime8_litert_parity.py --pids ivod_11483__p0 --rag-ids dev20_zh_s_01 dev20_zh_abs_01 dev20_en_ans_01   # gate borné
```

Le gate complet (16 docs BRIEF/TITLE + 20 RAG sur .tflite) est long à 2 threads sur 32k tokens ; le
lancer avec `--pids` / `--rag-ids` ou sur la machine de build dédiée. Ne jamais cibler les ports de
production 8831..8834 / 8851 / 8871 ; le port de test est 8865.

### Écarts de parité connus

| Écart | Effet | Traitement |
|---|---|---|
| Softcap absent de l'export | logits non bornés | le shim applique `30·tanh(x/30)` avant les gardes |
| DRY calculé en `double` puis converti en `float` (identique à `scores -= py_float`) | aucun mesuré | trace de parité du PR #10 bit-exacte |
| Référence PyTorch = `eval_v3s40_guardv3.json` sauvegardé (checkpoint v3s40) vs `.tflite` day4e | delta de longueur non nul attendu | tolérance `--tol-delta` (80 car. de moyenne absolue) |
| Vocab réduit moteur (31 735 / 262 144) | tokens hors sous-ensemble à `-inf` | `set_vocab_*` complète à la taille du moteur |
