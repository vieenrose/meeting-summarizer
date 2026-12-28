# Integrating the meeting reader into an app

This note was written for the [VoxSumDroid](https://github.com/vieenrose/VoxSumDroid) / [Prime Minutes](https://github.com/vieenrose/PrimeMinutes) developers. Read the shipped state first: most of the sections below are history.

## Shipped state (2026-12-26)

- **Summary & Ask model:** [Prime6 v2](../README.md) (`optC_phaseB_opd80`, about 3.0 bpw, one pass over the whole transcript) is the only on-device LLM in the Prime Minutes apps, Android and iOS. Package index: §13.
- **Phones:** offered with at least 6 GB of RAM on iOS (the code tests `physicalMemory` ≥ 5 GiB) and 7 GiB on Android (`totalMem`, in practice 8 GB phones). There is no Prime6-2GB fallback: a smaller phone transcribes only.
- **Ask:** runs directly on **Prime6 v2** at `ctx = 4096`, sharing the summarizer's weight cache with no separate Ask LLM download (only the ~164 MB semantic search embedding model is fetched on demand). **Prime4** (`E4B mobile-v2`) and **E2B** (`mobile-v1`) are completely retired and deleted on upgrade.
- **Prime8:** in development, not shipped.

| sections | status |
|---|---|
| §1–§10 | history: the **mobile-v2** note reader (live notes, then minutes, title and prose from the notes). The apps no longer summarise this way, and both Prime4 (`E4B mobile-v2`) and E2B (`mobile-v1`) are retired and deleted on upgrade. |
| §11 | history: per-token int8 KV shipped in the split attention op; `voxsum.i8_attention` itself was not changed. |
| §12 | history: Prime6-3.5GB, retired. |
| §13 | current: the Prime6 v2 package (summaries and Ask). |

Earlier releases (mobile-v1, llama.cpp GGUFs): [integration-previous-versions.md](integration-previous-versions.md).

## 1. Choose a model

| | Prime4 (E4B mobile-v2) | E2B mobile-v2 |
|---|---|---|
| notes contradicted by the transcript (§9) | **8–12 %** | 14–19 % |
| peak RAM, Reno7, 4k context | 2.65 GB | **1.08 GB** |
| prefill / decode, Reno7 CPU | 43 / ~4 tok/s | **118 / ~9 tok/s** |
| time per window (prefill + decode) | ~70 s + 40–100 s | ~25 s + 15–40 s |
| choose it when | faithfulness matters most and ASR fits next to it | ASR and diarization need the memory |

Both use the same engine, protocol and prompts. Both keep up with a live meeting: a window covers 3–4 min of speech.

**Run them on the CPU, with the forked engine (§4).** Stock LiteRT-LM (§5) works with the same weights, but needs twice the memory. The GPU is not supported: on the Reno7's Mali-G68 it needs fp32 activations and is then slower than the CPU.

## 2. Files

| | E2B | E4B |
|---|---|---|
| repo | [`Luigi/gemma-4-E2B-meeting-agent-zh`](https://huggingface.co/Luigi/gemma-4-E2B-meeting-agent-zh) | [`Luigi/gemma-4-E4B-meeting-agent-zh-LiteRT`](https://huggingface.co/Luigi/gemma-4-E4B-meeting-agent-zh-LiteRT) |
| revision | `885cdffc87aaf1d8095266b506edbb8e8f07598b` | `389bc2f944f1c5a4d74bc30348e32e13e931d987` |
| engine files | `mobile-v2/mfa/` | `mobile-v2/mfa/` |
| system prompt | `mobile-v2/system_prompt.txt` | `mobile-v2/system_prompt.txt` (same file) |

Pin every file by revision, size and sha256:

| file | E2B bytes, sha256 | E4B bytes, sha256 |
|---|---|---|
| `mfa/prefill_decode_fused.tflite` | 818,394,320, `df54bbbb1f96047268fa28f182d00da48f22a4a3d649e34addc0633cfaf97d36` | 2,260,210,576, `2d346d0e5f4c1a91ae3ab9df7cea2e29992f4d60a7c661ccbc886e964fe618d0` |
| `mfa/Section2_TFLiteModel_tf_lite_embedder.tflite` | 103,811,720, `280327ee5720663acd2268c2e5d42caad33f70ba7931eef8c8b3018b4e2a4980` | 170,920,584, `94cf45ffd3d0dd7040d27b22e70845cf1054db90613bf31d8ffc1623d23d4a40` |
| `mfa/Section3_TFLiteModel_tf_lite_per_layer_embedder.tflite` | 1,284,518,392, `dca1e5553b4159558b17073c94fcc7ff16646e99a56a0614728435ac4b571720` | 836,778,512, `d35fe41db89fa0128f5da9530886a12581cee715369e1b9ed9a3644e43d16a6a` |
| `mfa/Section1_SP_Tokenizer.spiece` | 4,689,013, `e594c8a90eb08d8bda498ff4747977dc827ae0c3c56b5c0d41a605a22d02ef03` | same |
| `system_prompt.txt` | 1,686, `044150e8e18c05f807c88ca88358953f81fcc74fe85959184d66c65d81fd4843` | same |
| `gemma-4-E?B-meeting-agent-zh-mobile-v2.litertlm` (stock LiteRT-LM only, §5) | 2,588,138,320, `2c2dc0ba618d51966b2bb57f55d8ae0cc75a12759ef5552af8c4b620f48b7aed` | 3,659,518,480, `d8c3a9d4832b13a45467b4435fc4e982c2b2ce705b65cb7c75a141e936ad43db` |

Download sizes: 2.2 GB (E2B) and 3.3 GB (E4B) for the engine files. The `.litertlm` is not needed with the forked engine. The folders `lora/` and `safetensors/` hold the training checkpoints; the app does not need them.

**Licence.** Apache-2.0, like the Gemma-4 base, and compatible with VoxSumDroid's GPL-3.0. No training data ships with the model.

## 3. How the reader runs in the app

```mermaid
flowchart LR
    MIC[mic] --> ASR[ASR + diarization]
    ASR -->|transcript UI| UI[transcript]
    ASR -->|stable utterances only| FEED[feed: prefill as people talk]
    FEED -->|window full, 1,500 tokens| TURN[reading turn<br/>≤ 8 cited notes]
    TURN --> J[(journal)]
    J --> LIVE[live notes panel]
    J -->|on stop| MIN[minutes = notes by type]
    J -->|on stop| TP[title, then prose summary]
```

Three lanes share the CPU:
1. **ASR and diarization** keep priority: they are the only lane that cannot fall behind without losing audio.
2. **Feed.** Stable transcript lines are prefilled into the reader while people talk. This is most of the model's work.
3. **Reading turn.** When a window holds 1,500 tokens of transcript (3–4 min of speech), the model writes up to 8 notes and stops.

Rules:
- **Feed only stable utterances.** A line fed while its speaker label is still provisional stays wrong in the cache.
- **One LLM thread, at lower priority than ASR.** Serialize every engine call. Queue lines; never drop them. If the reader falls behind, it catches up during pauses, and the tail is processed right after stop.
- **At stop:** run the last partial window, assemble the minutes (§6.4), then write the title (§6.5) and the prose summary (§6.6).
- **Gate the live mode on RAM** (for example ≥ 8 GB). Below that, run the same protocol after transcription.

## 4. The forked engine (recommended)

**Code:** [vieenrose/LiteRT-LM, branch `mobile-fused-attention`](https://github.com/vieenrose/LiteRT-LM/tree/mobile-fused-attention), directory `contrib/mobile_fused_attention/`. It runs Google's mobile graph with each attention block fused into one int8 op, on the stock `libLiteRt.so` (`com.google.ai.edge.litert:litert:2.1.6`). Greedy output is token for token that of stock LiteRT-LM, at half the memory.

### 4.1 Build

NDK r26d, arm64, against the AAR's `libLiteRt.so` (full command in the fork's README):

```bash
cmake .. -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-26 -DMFA_MARCH=armv8.2-a+dotprod \
  -DLITERT_INCLUDE=<litert/c headers> -DLITERT_LIB=<arm64 libLiteRt.so from the 2.1.6 AAR> \
  -DOpenMP_CXX_FLAGS=-fopenmp -DOpenMP_CXX_LIB_NAMES=omp \
  -DOpenMP_omp_LIBRARY=$NDK/toolchains/llvm/prebuilt/linux-x86_64/lib/clang/17/lib/linux/aarch64/libomp.a
```

- **CPU requirement:** the ARMv8.2 dot-product extension (`asimddp` in `/proc/cpuinfo`), present on most arm64 phones since 2018. Without it, use stock LiteRT-LM (§5).
- **Threads:** 8 on the Dimensity 900. The engine sets `KMP_BLOCKTIME=0` and `OMP_WAIT_POLICY=PASSIVE` itself.

### 4.2 Start it

Ship the engine as an executable and drive it over stdin/stdout:
1. Package it as `jniLibs/arm64-v8a/libmfa_engine.so`, with `packaging { jniLibs.useLegacyPackaging = true }`, so it is extracted to `applicationInfo.nativeLibraryDir`, where the app may execute it.
2. Start it with `ProcessBuilder(nativeLibraryDir + "/libmfa_engine.so", "--serve", "--dir", modelDir, "--main", modelDir + "/prefill_decode_fused.tflite", "--fused", "--ctx", "4096", "--threads", "8", "--weight-cache", filesDir + "/mfa.wcache")`, with `LD_LIBRARY_PATH` set to `nativeLibraryDir`.
3. Wait for `READY <ctx>`, then keep it resident for the whole meeting.

**Weight cache.** On the first run the engine builds the XNNPACK weight cache (0.79 GB for E2B, 2.2 GB for E4B), without exceeding its warm memory peak. Build it once after the download, before any recording. **Delete it whenever the main graph changes** (a model update): it is built from the old graph.

The Android app no longer does this: it builds the engine as a shared library (`app/src/main/cpp/mfa`, `primeminutes-mfa`) and calls it in process through JNI, with `libLiteRt.so` from the `com.google.ai.edge.litert:litert:2.4.2` AAR. The `litert:2.1.6` version and the commands in §4.1–§4.2 describe the fork as it was for this reader.

### 4.3 Line protocol

One request at a time:

```
→ R <max_new> <temperature> <top_k> <top_p> <seed> <n> <id_1> … <id_n>
← T <id>                       one line per generated token
← D <reason> <prefilled> <reused> <prefill_s> <decode_s>      reason: stop | length | cancel | ctx
← E <message>                  bad request (e.g. prompt longer than the context)
→ C                            cancel while tokens stream
```

- **Prefix reuse.** The engine reuses the longest prefix of the new prompt already in its cache and prefills only the rest. Send the whole prompt every time; there are no sessions to manage.
- **Feeding.** `R 0 …` prefills without generating. After each ASR segment of at least ~500 characters, send the growing prompt with `max_new = 0`. When the window closes, send the complete prompt with `max_new = 400`: only the tail is computed then.
- **Stop.** Generation stops at `<eos>` (1), `<turn|>` (106) and 50. Cancel with `C` once the decoded text holds `\nNEXT`, or at 400 tokens.
- **Sampling.** `temperature 0.2`, `top_k 40`, `top_p 0.95`, a fixed seed.

### 4.4 Tokenizer

The engine takes token ids. Load `Section1_SP_Tokenizer.spiece` with [SentencePiece](https://github.com/google/sentencepiece) (C++, builds with the NDK).
- It parses the template's special tokens by itself (`<|turn>` = 105, `<turn|>` = 106) and matches the Hugging Face Gemma-4 tokenizer exactly.
- Prepend `<bos>` (id 2) yourself.
- Decode the reply incrementally with `DecodeIds()` over the ids so far.
- Use exact token counts for the window (1,500) and journal (1,200) limits.

## 5. Stock LiteRT-LM (fallback)

For devices without `dotprod`, or before the forked engine is integrated. Same weights and protocol; peak RAM about twice the forked engine's (E4B 4.58 GB on the Reno7, so E2B only in practice).

```kotlin
val engine = Engine(EngineConfig(
    modelPath = file.absolutePath,                 // the mobile-v2 .litertlm
    backend = Backend.CPU(threadCount = 8),
    visionBackend = null, audioBackend = null,
    maxNumTokens = 4096,
    cacheDir = context.cacheDir.path))             // XNNPACK weight cache, built on the first run
engine.initialize()
val sessionConfig = SessionConfig(SamplerConfig(topK = 40, topP = 0.95, temperature = 0.2, seed = 0))

fun readWindow(k: Int, journal: String, lines: Flow<String>): String {
    engine.createSession(sessionConfig).use { s ->           // one fresh session per window
        s.runPrefill(text("<|turn>system\n$SYSTEM<turn|>\n<|turn>user\n$journal<turn|>\n" +
                          "<|turn>model\nNEXT<turn|>\n<|turn>user\n## 逐字稿片段 $k\n"))
        lines.collect { s.runPrefill(text(it)) }              // feed stable lines, >= ~500 characters each
        s.runPrefill(text("<turn|>\n<|turn>model\n"))
        return s.runDecode()                                  // notes, ending with NEXT
    }
}
private fun text(t: String) = listOf(InputData.Text(t))
```

- Runtime: `com.google.ai.edge.litertlm:litertlm-android:0.17.1`. Keep one session open at a time.
- `runPrefill` parses the template's special tokens. Do not write `<bos>`: the engine adds it.
- The Kotlin API has no tokenizer: count **1.63 characters per token** for zh-TW.
- Version 0.17.1 has no output cap in Kotlin. Decode with `generateContentStream` and call `session.cancelProcess()` once the reply holds `\nNEXT` or about 650 characters.

## 6. The protocol

The model was trained on exactly this protocol. Another prompt, template or line format silently costs quality.

### 6.1 A reading prompt

Each window is one fresh prompt, built as text and then tokenized:

```
<bos><|turn>system\n{SYSTEM}<turn|>\n
<|turn>user\n{JOURNAL}<turn|>\n<|turn>model\nNEXT<turn|>\n
<|turn>user\n## 逐字稿片段 {k}\n{lines…}<turn|>\n<|turn>model\n
```

- `{SYSTEM}`: `mobile-v2/system_prompt.txt`, verbatim.
- `{JOURNAL}`: `## 筆記本（至今）\n` and the journal compacted to **≤ 1,200 tokens** (§6.3), or `（尚無筆記）` at the start.
- `{lines}`: one line per stable utterance, `[{ts}] S{speaker+1}: {text}`. `{ts}` is `m:ss` under an hour and `h:mm:ss` from an hour on. Close the window at **1,500 tokens** of lines; split a longer line.

The whole prompt stays under ~3.7k tokens, leaving room for a 400-token reply in the 4k context.

### 6.2 Parsing the notes

Generate at most 400 tokens; stop at `\nNEXT`. Keep only the lines matching:

```
^\s*NOTE\s*\[?(\d+:\d{2}(?::\d{2})?)\]?\s*(?:\((\w[\w-]*)\)\s*)?(.+)$
```

Guards:
- keep at most 8 notes per turn (the number mobile-v2 was trained and evaluated with);
- drop a note whose time does not resolve to a transcript line;
- drop a note that repeats one of the last 30 (character-bigram Jaccard > 0.6).

Append kept notes to the journal as `#{id} [{ts}] ({TYPE}) {text}`.

| type | meaning | minutes section |
|---|---|---|
| `DECISION` | a decision announced in the meeting (通過, 決定, 定案, 同意照辦); a proposal is not one | 決議事項 |
| `ACTION` | an assigned task: someone is to do it, or a deadline is set | 待辦與負責人 |
| `PROPOSAL` | a suggestion or option still under discussion | 討論要點 |
| `OPEN-ISSUE` | held, disputed, or to be confirmed | 保留與未決 |
| `NUMBER` | a key figure | 重要數字 |

**Proposal guard** (`reclassify_proposals` in `eval/realtime_agent.py`): a `DECISION` or `ACTION` that matches `建議|提議|可考慮` (or starts with 建議, 提議, 可以, 可考慮, 考慮, 希望, 應該, 應, 或許, 是否, 討論, 研議) and contains none of 通過, 決定, 決議, 同意, 定案 is filed as `PROPOSAL`.

### 6.3 Compacting the journal

The journal outgrows the context within a meeting. Before each window, keep notes in this order until the budget is reached: `DECISION`, then `OPEN-ISSUE`, then `ACTION`, newest first within each, then the most recent other notes. Keep ids and chronological order, and add `（另有 N 則較早的筆記未列出）` for the rest. Reference: `compact_notes()` in [`eval/conversion_prompts.py`](../eval/conversion_prompts.py).

### 6.4 Minutes

The model does not write the minutes; they are assembled from the journal:

```
【決議事項】 DECISION · 【待辦與負責人】 ACTION · 【保留與未決】 OPEN-ISSUE · 【討論要點】 PROPOSAL · 【重要數字】 NUMBER
- {text} [{ts}]        (or "- 無" for an empty section)
```

Every item keeps its `[ts]`, so tap-to-play works on it directly.

### 6.5 Title

At stop, a fresh prompt (no system turn), on the journal compacted to **3,900 characters** (§6.3):

```
以下是一場會議的筆記：

{notes, one per line}

為這場會議寫一個標題，不超過 20 個字。只輸出標題。
```

Generate at most 48 tokens; it stops at `<turn|>`. Keep the first non-blank line, strip `「」"*#` and spaces, cut at 40 characters (`clean_title()`). If the title is empty or over 20 characters, fall back to the app's own title step.

### 6.6 Prose summary

After the title, a fresh prompt on the same compacted notes:

```
以下是一場會議的筆記：

{notes, one per line}

根據這些筆記，用連貫的段落寫一份會議摘要（不要條列、不要標題），說明討論了什麼、決定了什麼、誰要做什麼、還有什麼沒解決。只寫筆記裡有的內容；提到某件事時在句尾附上筆記的時間，例如 [1:23]。
```

Generate at most 600 tokens. Remove every `[ts]` that is not a time in the journal, drop bullet and header lines, join paragraphs with a blank line (`clean_prose()`). Show each `[ts]` as a tap-to-play link, and label the paragraph as a machine summary of the notes.

Keep both prompts byte for byte: reference copies are `title_prompt()` and `prose_prompt()` in [`eval/conversion_prompts.py`](../eval/conversion_prompts.py).

## 7. Memory and speed

Reno7 (Dimensity 900, 8 GB), forked engine, CPU, 8 threads, 4k context, a 2,881-token reading prompt, nothing else running:

| | E2B | E4B |
|---|---|---|
| peak RSS, warm | 1.08 GB | 2.65 GB |
| peak RSS, first run (builds the weight cache) | 1.48 GB | ≈ 2.7 GB |
| prefill | 114–130 tok/s | 43 tok/s |
| decode | ~9 tok/s | ~4 tok/s |

- **Why 4k.** XNNPACK's attention workspaces grow with the square of the context. 8k stays under 3 GB with the forked engine, but costs 10–20 % of the speed and only improves decision recall.
- **Still to measure in the app:** memory and speed with ASR and diarization resident, and heat over a full meeting.

## 8. What the UI should say

About one note in ten (E4B) to one in six (E2B) is contradicted by the transcript. The errors are mostly relational: the right figure attached to the wrong year, article or body.
- Show every note with its timestamp, tap-to-play: that is how a user checks a note in two seconds.
- Label the live panel as notes, not as authoritative minutes.
- Key figures and decisions are the most error-prone sections; consider a "verify" affordance on them.

## 9. Quality

43 held-out meetings that were never trained on: 10 Taiwanese financial TV programs, 13 Legislative Yuan committee meetings, 20 AliMeeting business meetings. Forked engine, CPU, 4k. Gemma-4-31B judges each cited note against the transcript; coverage is the share of reference points recovered from the notes.

| | financial TV | Legislative Yuan | AliMeeting |
|---|---|---|---|
| E4B: notes contradicted | 11.7 % | 9.6 % | 8.0 % |
| E4B: coverage | 0.76 | 0.97 | 0.91 |
| E2B: notes contradicted | 19.1 % | 14.5 % | 13.7 % |
| E2B: coverage | 0.74 | 0.98 | 0.88 |

The title and prose calls (§6.5, §6.6) were not re-measured for mobile-v2.

## 10. Upgrading from mobile-v1

*History: the apps have since moved to Prime6 v2 for both summaries and Ask (§13), and the snippet below is not the current `ModelStore.swift`. Both E2B `mobile-v1` and Prime4 (`E4B mobile-v2`) are retired and deleted on upgrade.*

The engine, file layout, template, protocol and budgets are unchanged; the embedders and tokenizer are byte-identical. Three things change:

1. **Main graph:** a new `prefill_decode_fused.tflite`. Delete the weight cache (§4.2).
2. **System prompt:** `每段最多 5 則` becomes `每段最多 8 則` (same size, new sha256). Pair each prompt with its own weights. Set the per-turn note cap to 8 to match the evaluation.
3. **No GPU graph:** `mobile-v1/mfa-gpu/` holds mobile-v1 weights. Do not pair it with mobile-v2: switching backend would switch models.

Against mobile-v1, E4B contradicts the transcript significantly less (−1.5 points, 95 % CI −2.9 to −0.2), and E2B's gain is within noise. Both cover financial programs better (+0.12) and AliMeeting worse (about −0.05 to −0.08), and write more notes per window.

**Prime Minutes, iOS (`ios/App/ModelStore.swift`):**

```swift
private static let promptSha = "044150e8e18c05f807c88ca88358953f81fcc74fe85959184d66c65d81fd4843"   // mobile-v2/system_prompt.txt
static let e2b: ReaderModel = {
    var m = make("E2B", "Luigi/gemma-4-E2B-meeting-agent-zh", "885cdffc87aaf1d8095266b506edbb8e8f07598b",
        dir: "mobile-v2/mfa", prompt: "mobile-v2/system_prompt.txt", [
        (103_811_720, "280327ee5720663acd2268c2e5d42caad33f70ba7931eef8c8b3018b4e2a4980"),
        (1_284_518_392, "dca1e5553b4159558b17073c94fcc7ff16646e99a56a0614728435ac4b571720"),
        (818_394_320, "df54bbbb1f96047268fa28f182d00da48f22a4a3d649e34addc0633cfaf97d36")])
    m.gpu = nil   // no mobile-v2 GPU graph
    return m
}()
static let e4b = make("E4B", "Luigi/gemma-4-E4B-meeting-agent-zh-LiteRT", "389bc2f944f1c5a4d74bc30348e32e13e931d987",
    dir: "mobile-v2/mfa", prompt: "mobile-v2/system_prompt.txt", [
    (170_920_584, "94cf45ffd3d0dd7040d27b22e70845cf1054db90613bf31d8ffc1623d23d4a40"),
    (836_778_512, "d35fe41db89fa0128f5da9530886a12581cee715369e1b9ed9a3644e43d16a6a"),
    (2_260_210_576, "2d346d0e5f4c1a91ae3ab9df7cea2e29992f4d60a7c661ccbc886e964fe618d0")])
```

The E2B repo was renamed from `Luigi/gemma-4-E2B-meeting-agent-zh-GGUF`; old URLs redirect. The new revision makes the store re-download every file once, including the unchanged embedders; keep the old files when their sha256 matches to avoid it.

## 11. Planned engine change: per-token int8 KV cache (Bolt summariser)

Status (2026-12-25): **partly done, the rest dropped.** The text below is the original request (2026-11-19).
- **Done:** per-token, per-head int8 KV with its scale buffers, in the split-cache attention op `voxsum.split_attn` (`split_attn.cc`; §13). The engine writes the int8 rows and their scales.
- **Not done:** the change to `voxsum.i8_attention` itself (`i8_attn.cc`, mobile fused layout). It still reads one scale and zero point per tensor.
- No Bolt 4GB model is in either app's registry; the shipped summary model is Prime6 v2.

**Why.** Today `voxsum.i8_attention` reads K and V as int8 with **one scale and zero point per tensor** (`meta_f = [beta, k_scale, k_zero, v_scale, v_zero]`), fixed in the graph. On Bolt this is the largest quantisation loss we measured: KL to the float model 0.395, against 0.167 with a float KV. With **one scale per token and per KV head** the int8 cache is lossless (KL 0.168). Judged summaries agree: the arm with the per-tensor int8 KV contradicts the transcript 4.6 points more than Q4_K_M; the per-token variant removes most of that gap.

**What to change.**

1. **Cache writes.** Where the graph quantizes the new K/V rows into `kv_cache_k_*` / `kv_cache_v_*` with the constant scale, compute per row instead: for each KV head h and position t, `s = max|x[h,t,:]| / 127` (floor 1e-12), `q = clamp(round(x / s), -128, 127)`, symmetric, no zero point. In practice a small custom op (or an extension of `rewrite_mobile_attention.py`) that writes the int8 rows and their scales in place, next to the existing cache update.
2. **Scale buffers.** Two float32 buffers per cache-owning layer, `k_scale (1,KV,C)` and `v_scale (1,KV,C)`, handled like the caches: inputs and outputs of both signatures, one buffer each, in place, and the cache length C patched from the magic 32003 like the caches. Zero them at session reset.
3. **Attention.** In `i8_attn.cc`, replace the per-tensor dequantisation by the per-column scale: `score[t] = beta · k_scale[h,t] · dot(q, K_int8[h,t,:])` and `ctx = Σ_t p[t] · v_scale[h,t] · V_int8[h,:,t]` (V stays transposed). The scale factors out of the dot product, so the inner loops are unchanged; the cost is one multiply per live column.
4. **Compatibility.** Keep the per-tensor path for mobile-v2 graphs: select the mode by the presence of the scale inputs (or a flag in `meta_i`).

**Cost (Bolt: 42 layers, 24 own a cache, 2 KV heads, head_dim 256).** Scales add 16 bytes per position per layer, 1.6 % of the int8 cache: about 12.6 MB at 32k. No measurable speed cost expected.

**Validation we will provide.** A reference dump (same prompts, greedy tokens, per-layer K/V scales) from our simulator `eval/sim_int8_server.py --kv-tok`, so the engine's output can be checked token by token on the A53 at 32k, along with RAM and tok/s against the 2.83 GB / 12.4 / 1.33 tok/s baseline.

## 12. Prime6-3.5GB in Prime Minutes — answers to the app team (2026-12-04)

*History: Prime6-3.5GB is retired. The apps neither offer nor run it (nor Prime6-2GB), and remove their files once Prime6 v2 is installed and has loaded once. Prime6 v2 keeps the same embedders, `auxiliary.tflite`, `tokenizer.spiece`, template and prompts, with its own main graph and `.ids`, decodes with SamplerProfile v2.1 (which changes the sampler and length rules below), and still uses `merge6`, now inside its `v2nocap` post-processing (§13).*

Prime6-3.5GB = checkpoint `ltD2S12K8ML07Gm6NL`: split-cache graph D2_S12 (12 `down_proj` int8, 30 GPTQ int4, per-token int8 KV), decoded with the ML07G minimum-length rule, `merge6`, no lists. Reference code: `eval/lt_server.py` (sampler + min-length), `eval/onepass_summary.py` (prompt), `distill/v5_budget_merge.py` (merge6, fusion), `distill/v5_title.py` (title).

### Q1. Artifacts

Prime6 is published on Hugging Face (repos, revisions and sizes in §13). Pin by revision and by SHA-256 (reports/v6_release_manifest.md).

| File | Bytes | SHA-256 |
|---|---|---|
| `model_split_lm_D2_S12.tflite` (main graph) | 2 661 100 416 | `8f3576ea4683a767769feb666bef322e1754b13b2a2ac2dec2f2b07e4f186b51` |
| `model_split_lm_D2_S12.ids` (reduced vocab) | 126 944 | `44e862a85803c46681396f9646f4aa0a6a6602347eb178f5407522a429ac281e` |
| `embedder_quantized.tflite` | 348 137 600 | `ea2311b93a48e405e1fc1f130bfb48f86cc86af11816339da7e7d0271dc33f64` |
| `per_layer_embedder_quantized.tflite` | 1 421 880 640 | `22d61d92b9f8dd2e7a2340130bdf06390bc6d477d79205b284fa1d4cee521ccd` |
| `auxiliary.tflite` (rope, mask) | 2 792 660 | `a38e79f2ccf8ce4bea6488192e83ac51ef03f3b30c7d7d8b3ad1346bb26f20c2` |
| `tokenizer.json` | 32 169 626 | `cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f` |
| `chat_template.jinja` | 20 161 | `35b7d0641b6fb4ee41c3bc623e85bdb7d583c40f6ae9f24514ae58a9d57119f3` |

Layout: one flat folder. `.ids` format: int32 V, then the V kept token ids (31 735 of 262 144); the engine scatters the graph logits to these ids and sets every other id to −inf. Do **not** ship our `split8lm_D2_S12.wcache`: it is the XNNPACK weight cache (2.64 GB), built per device on first load.

### Q2. Tokenizer

The `.spiece` is byte-identical to Gemma-4's (SHA-256 `e594c8a9…`). BOS = 2. Stop ids used in evaluation: **1 (`<eos>`) and 106 (`<turn|>`) only**; 50 is `<|tool_response>` and never appears in this task (keeping it as a stop is harmless). No other special tokens are used.

### Q3. Main graph contract

- Embedders are separate tflites (signatures `decode_*`, `prefill_*_{128,512,1024}`), as before.
- Main graph signatures: `prefill_128`, `prefill_512`, `prefill_1024`, `decode`. 104 inputs = embeddings, per-layer embeddings, 4 RoPE tensors (from `aux` `prefill_rope_N` / `decode_rope`, input `input_pos`), `mask_global`, `mask_local` (from `aux` `prefill_mask_N` / `decode_mask`), then for each of the 24 cache-owning layers `kv_cache_k_L`, `kv_cache_v_L`, `kv_scale_k_L`, `kv_scale_v_L`. Bind by **name**, not by position.
- Shapes: K cache (1, KV, C, d) int8; V cache (1, KV, d, C) int8 (transposed); scales (1, KV, C) f32. KV = 2, d = 256.
- Outputs: prefill 48 `kv_slice_{k,v}_L` (float), decode the same 48 + `logits`. The graph does **not** write the cache: the engine quantises each new row per token and per head, `s = max|x|/127` (floor 1e-12), `q = round(x/s)` clamped to ±127, and stores q and s at the position. `aux` `cache_update` is not used.
- The 32003 magic is still there; replace it by C = 32768.
- Prefill feeds all prompt tokens except the last; the last one is the first `decode` step.
- Softcap is **not** baked in: apply `30·tanh(x/30)` to logits in the engine.
- Evaluation setting: prefill chunk 512, 5 threads on the A53 (4 on the host evaluation).

### Q4. SWA layers

Ring buffer of C_swa = 512 slots; position p is written at slot p mod 512, and `mask_local` covers the last 512 positions. Global layers keep a full C-length cache.

### Q5. Prompt

Built by `eval/onepass_summary.py --prose-rd --rd-plan --max-tokens 3000 --temperature 0.7 --seed 1` with:

```
RD_SENT_CHARS=36 RD_LO_FLOOR=8 RD_MEET_TOPICS=3,6 RD_LEN_A=2000 RD_LEN_B=0 RD_PART_FLOOR=300
RD_LEN_CAP=2000 RD_SFT_NL=1 RD_MIN_CHARS=1500 RD_NOEX=1 RD_MIN_FRAC=0.07 RD_MIN_META=1
```

- Text: `PROMPT_PROSE_RD` in `eval/onepass_summary.py`, without the lists line (`RD_SFT_NL`) and without the example (`RD_NOEX`), with 「全文約 1500 至 1900 字」. `RD_PLAN_LINE` is inserted just before 「逐字稿：」; the transcript comes last, after 「逐字稿：\n」, one line per turn: `[m:ss] S1: text`.
- One user message through the chat template, `enable_thinking=false`.
- Parts: ≤ 32k tokens, cut at a speaker change (`distill/v5_parts.py`). Max output 3000 tokens per part.
- The model first writes the plan line `# 計畫：A；B；…`. `split_plan` removes it from the minutes (it is kept apart and used only for the min-length rule and the title).

### Q6. Title

`distill/v5_title.py`, `PROMPT` in the file. Input: the plan of the summary as `- 標題：首句` lines (決定/待辦 sections ignored). Grammar `root ::= [^\n#\[\]「」"]{4,36}`, `max_tokens 64`, `temperature 0`. One call per meeting.

### Q7. Sampler (`eval/lt_server.py`, `chain`)

Order: `logit_bias` (False ⇒ −inf) → repeat penalty → DRY → top-k 40 → top-p 0.95 → min-p 0.05 → temperature **0.7** → sample (seed 1).

- History = last 1024 prompt tokens + all generated tokens: penalties **do** see the end of the prompt.
- Repeat penalty 1.05 over the set of tokens in `hist[-256:]`: positive logits divided, negative multiplied.
- DRY: multiplier 0.8, base 1.75, allowed length 2, last 512. Sequence breakers = every token whose text contains `\n`, `:`, `"` or `*`.

### Q8. Minimum length and meta guard

`minc = min(1500, 0.07 × transcript chars)`; `nch` = output chars without anchors `\s*\[[\d:, ]+\]` and without the plan line. If generation stops with `nch < minc`, up to 3 rounds of:

1. continue (`prompt = template + output so far`) with `logit_bias [[106,false],[1,false]]`, `n_predict = max(48, 1.1·(minc − nch))`; once the number of `##` sections reaches the number of plan items (`；` + 1, or 6 without plan), also ban 1408 (`##`) and 11722 (`▁##`);
2. continue without ban, 300 tokens.

Meta guard on the appended text: regex `備註|字數|句數|符合要求|依要求|根據要求|格式與內容|已嚴格遵守|時間錨點均|\*\*[（(]|^\s*[（(]|^\s*\[[\d:–\-, ]+\][；。]?\s*$` (multiline). On a match: cut at the last `\n` before the match (nothing kept if there is none), drop trailing markdown separators, and stop.

### Q9. merge6

Per part, while it has more than 6 `## ` sections: merge the adjacent pair with the smallest combined length (chars, whitespace excluded); title `A；B`; paragraphs kept in order, no sentence changed. Then parts are joined with `\n\n` (`v5_budget_merge merge`) and lists stripped. Lengths are always in **characters**, anchors excluded; ≤ 2000 per part.

### Q10. Ask

Superseded (updated 2026-12-26): **Ask now runs directly on Prime6 v2 at `ctx = 4096`**, sharing the summarizer's weight cache with no separate Ask LLM download (only the ~164 MB semantic search embedding model is fetched on demand). **Prime4** (`E4B mobile-v2`) and **E2B** (`mobile-v1`) are completely retired and deleted on upgrade. Ask uses `prime6-v2-rc2.json`'s `ask` section (`answer_tokens = 320`, `stop_ids = [1, 106]`) with `SamplerProfile v2.1` + `"["` in DRY sequence breakers and **without** the summary-only `<eos>` min-length ban or `# 計畫：` continuation; verified on `CheckB_20` **14/14** strict `[[k]]` citations, **6/6** abstentions (**18/20** audited factual+cite vs E2B 11/20), `zh-Hans` **8/8** citations + **2/2** abstentions, and **6/6** multi-turn KV reuse (0 summary-format contamination). (Earlier note from 2026-12-05: Prime6-3.5GB had not yet been evaluated on RAG and kept Ask on Gemma until validated.)

### RAM

Measured on the A53 in the split layout (our host `mfa5` ported): VmHWM 3 326 720 kB at 32k (prefill 14.8 tok/s, decode 1.69 tok/s), 3 311 544 kB at 4k. The **mobile layout** (`prefill_decode_fused` + `voxsum.i8_attention`) is not viable for Prime6: KL 3.53 vs the split graph. The app must load the split graph (port of `mfa5`, #93). Reader ≈ 3.3 GB, plus live ASR. (These are Prime6-3.5GB figures; for the current RAM gates, see the shipped state at the top.)

## 13. Prime Minutes — current package index: Prime6 v2

Both apps ship **Prime6 v2** (`optC_phaseB_opd80`) as their single on-device LLM for both summaries (`ctx = 32768`) and Ask (`ctx = 4096`, sharing the summarizer's weight cache; only the ~164 MB semantic search embedding model is fetched on demand). It replaces Prime6-3.5GB, Prime6-2GB, Prime4 (`E4B mobile-v2`), and E2B (`mobile-v1`), all of which are retired and deleted on upgrade. Prime8 is in development and not shipped.

**Model.** [`Luigi/Prime6-v2-meeting-summarizer-zh-LiteRT`](https://huggingface.co/Luigi/Prime6-v2-meeting-summarizer-zh-LiteRT), files at the root. Prime6 v2 was published as RC2 on 20 December 2026 (same files), first in the `v2-rc2/` folder of [`Luigi/Prime6-2GB-meeting-summarizer-zh-LiteRT`](https://huggingface.co/Luigi/Prime6-2GB-meeting-summarizer-zh-LiteRT/tree/69436ad573f2ac386afe648ab8ee1032c179c588/v2-rc2) at revision `69436ad573f2ac386afe648ab8ee1032c179c588`. That copy stays, because installed apps download from it, and the app ids keep `rc2`. The apps pin each file by size and SHA-256:

| file | bytes | SHA-256 |
|---|---|---|
| `optC_phaseB_opd80_main.tflite` | 1,896,874,508 | `e2e6ae621017bc0e452fbbd1468087eeeb2b681de213f758e230d5c810b9d739` |
| `optC_phaseB_opd80_main.tflite.ids` | 126,944 | `e8c6a7998b85b5224a38760459ef9cb23edab64297df9fdbb0803c28e0c5b340` |
| `embedder_quantized.tflite` | 348,137,600 | `ea2311b93a48e405e1fc1f130bfb48f86cc86af11816339da7e7d0271dc33f64` |
| `per_layer_embedder_quantized.tflite` | 1,421,880,640 | `22d61d92b9f8dd2e7a2340130bdf06390bc6d477d79205b284fa1d4cee521ccd` |
| `auxiliary.tflite` (RoPE and masks) | 2,792,660 | `a38e79f2ccf8ce4bea6488192e83ac51ef03f3b30c7d7d8b3ad1346bb26f20c2` |
| `tokenizer.spiece` | 4,689,013 | `e594c8a90eb08d8bda498ff4747977dc827ae0c3c56b5c0d41a605a22d02ef03` |

The apps run these split files, not the `.litertlm` package. Do not ship a `.wcache`: the XNNPACK weight cache is built on the device.

**Model card.** `prime6-v2-rc2.json` in each app's `model_cards`: one-pass mode, template, prompts and the whole `sampler` section.

**Engine.** Android `app/src/main/cpp/mfa`, iOS `ios/native/mfa` (see `PROVENANCE.md` in each). It started from [`Luigi/Prime6-mfa-engine`](https://huggingface.co/Luigi/Prime6-mfa-engine) and carries the Prime Minutes additions. CPU only.
- Split graph: detected from `auxiliary.tflite` and the `kv_scale_k_0` input of the decode signature. Attention is the custom op `voxsum.split_attn` with a per-token, per-head int8 KV cache (`s = max|x|/127`, `q = round(x/s)` clamped to ±127).
- Context 32,768; the sliding-window layers use a ring whose size is read from the graph.
- The `.ids` file lists the kept token ids; every other id stays at −inf.

**Decoding.** SamplerProfile v2.1, the card's `sampler` section: temperature 0, logit softcap `30·tanh(x/30)`, repeat penalty with its exemption, DRY, top-k, top-p, min-p, script and divider bans, the minimum-length `<eos>` ban and `restart_guard` v2.1. The app engine does the softcap and the sampling itself (`sampler.cc`, `decode_ctl.cc`). Reference copy of the profile: [`reports/rc2/sampler_profile_v2_1.json`](../reports/rc2/sampler_profile_v2_1.json).

**Ask (`ctx = 4096`).** Runs directly on `Prime6 v2` with `prime6-v2-rc2.json`'s `ask` section (`answer_tokens = 320`, `stop_ids = [1, 106]`), reusing the same `SamplerProfile v2.1` plus `"["` in DRY sequence breakers, and **without** the summary-only `<eos>` min-length ban or `# 計畫：` continuation. Verified on `CheckB_20` **14/14** strict `[[k]]` citations, **6/6** abstentions (**18/20** audited factual+cite vs E2B 11/20), `zh-Hans` **8/8** citations + **2/2** abstentions, and **6/6** multi-turn KV reuse (0 summary-format contamination).

**Post-processing: `v2nocap`** (the profile's `postproc`; `PostProcV2.kt` and `PostProcV2.swift`):
- `merge6` on each part: at most 6 `##` sections (§12 Q9).
- A meeting of one part with at most 2,400 body characters is kept as is.
- Otherwise the parts' bodies are joined, followed by one `## 決定` and one `## 待辦` section gathered from all parts.
- In both cases lists are then flattened into prose. There is no length ceiling.
