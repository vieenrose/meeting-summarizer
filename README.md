# Meeting Summarizer — Prime Minutes 裝置端會議摘要模型

> **Overview (English).** On-device meeting summarizer for the **Prime Minutes** Android/iOS app (LiteRT + a forked `mfa::Engine`, per-token INT8 KV). This README covers two models only; retired models and older experiment logs are in [docs/archive/legacy-models-and-experiments.md](docs/archive/legacy-models-and-experiments.md).
> - **Shipped: `Prime6 v2 RC2`** (`optC_phaseB_opd80`, sampler profile v2.1) — **Option C, ~3.0 bpw** (2-bit/channel + 4-bit/channel QAT + Phase B OPD, native XNNPACK kernels), shipped from Prime Minutes **`0.59.0`** on. It is the single on-device LLM with no fallback—handling both one-pass summarization (32k) and **Ask** (at `ctx = 4096`, sharing the summarizer's weight cache, with no separate Ask LLM download; only the ~164 MB semantic search embedding model is fetched on demand)—and needs **iOS ≥ 6 GB / Android ≥ 7 GiB** of total memory. Legacy Ask models **`Prime4`** (`E4B mobile-v2`) and **`E2B`** (`mobile-v1`) are completely retired and reclaimed on update. Model on Hugging Face: [`v2-rc2/` @ `69436ad`](https://huggingface.co/Luigi/Prime6-2GB-meeting-summarizer-zh-LiteRT/tree/69436ad573f2ac386afe648ab8ee1032c179c588/v2-rc2).
> - **In progress: `Prime8` / v8** — one model, three modes (`TITLE`, `SUMMARY_BRIEF_500`, `RAG_QA`). **In development; it has not passed its release gates.** No release date or quality level is promised. It will be added to the radar comparison once it enters RC stage.
> - **Languages:** the weights were trained and evaluated on **Traditional Chinese (zh-TW) targets only** (the `-zh-` in the Hugging Face repo names); English / Simplified Chinese quality is not claimed as measured or passing.
> - **Known limitation:** some summary sentences may differ from what was actually said; tap the timestamp citations to verify ([PrimeMinutes #100](https://github.com/vieenrose/PrimeMinutes/issues/100), open).

## 現況一覽（2026-12-26）

| 項目 | 狀態 | 說明 |
|---|---|---|
| **Prime6 v2 RC2** | **現行出貨模型（Prime Minutes 0.59.0 起）** | 取代 Prime6-3.5GB 與 Prime6-2GB，為唯一裝置端 LLM（同時負責摘要與問答），無降級備援。需 **iOS ≥ 6 GB／Android ≥ 7 GiB** 總記憶體；更小的手機（如 iPhone 13 4 GB）只轉錄、不產生摘要 |
| **Prime8（v8）** | **研發中，尚未通過出貨門檻** | 單一模型、三模式（標題、摘要、問答）。不承諾出貨日期或品質。進入 RC 階段後才加入雷達圖比較 |
| **Ask（問答）** | **直接由 Prime6 v2 RC2 處理（免另下載問答 LLM）** | Ask 直接在 `Prime6 v2 RC2`（`ctx = 4096`）上執行並共用摘要模型的權重快取，無需另外下載問答 LLM，僅按需下載約 164 MB 的語意檢索嵌入模型；`Prime4`（E4B mobile-v2）與 `E2B`（mobile-v1）已全面退役並在更新時自動回收。`ctx = 4096` `AskEngine` 基準實測：`CheckB_20` 嚴格 `[[k]]` 引用 **14/14**、棄答 **6/6**（人工逐條事實＋引用核對 **18/20**，對照 `E2B` 11/20），`zh-Hans` **8/8** 引用＋**2/2** 棄答，多輪 KV 複用追問 **6/6**（0 摘要格式污染）。**Prime8** 仍持續研發以統一 `TITLE`＋`SUMMARY_BRIEF_500`＋專用跨會議 `RAG_QA` |
| **語言** | **權重僅以繁體中文訓練／評估** | 英文／簡體中文產出品質不宣稱已量測或通過。Prime Minutes 0.58.2 起已出貨語言／繁簡路由（簡中用簡體、繁中用繁體、英文會議的摘要與標題以中文撰寫，[PrimeMinutes #38](https://github.com/vieenrose/PrimeMinutes/pull/38)／[#39](https://github.com/vieenrose/PrimeMinutes/pull/39)）；英文產出仍未交付（[PrimeMinutes #11](https://github.com/vieenrose/PrimeMinutes/issues/11)）。EN／zh-CN／zh-TW 配對 gate harness 見 `eval/v6_multilingual/lang_router.py` |
| **已知限制** | **摘要可能與原話有出入** | 部分句子可能與實際發言不完全一致，請點時間引用核對（[PrimeMinutes #100](https://github.com/vieenrose/PrimeMinutes/issues/100)，未結案） |
| **Android** | **以 GitHub Release 發佈** | [最新版下載](https://github.com/vieenrose/PrimeMinutes/releases/latest)。RC2 自 [`v0.59.0 (218)`](https://github.com/vieenrose/PrimeMinutes/releases/tag/v0.59.0)（[PR #60](https://github.com/vieenrose/PrimeMinutes/pull/60)）起出貨 |
| **iOS** | **以 TestFlight 發佈，未上架 App Store** | [TestFlight 公開測試連結](https://testflight.apple.com/join/saH9YxEA)：可取得的版本以 TestFlight 顯示者為準。RC2 自 `0.59.0 (44)`（[PR #61](https://github.com/vieenrose/PrimeMinutes/pull/61)）起納入 iOS 版本。使用說明見 PrimeMinutes `ios` 分支的 [USER_GUIDE](https://github.com/vieenrose/PrimeMinutes/blob/ios/docs/USER_GUIDE.md) |

## Prime6 v2（現行出貨模型）

### 模型與下載

- **權重：** `optC_phaseB_opd80.litertlm`（3,675,331,796 B；主圖 1.90 GB），SHA-256 `34f4607e85c5c5efbe3758ce9ab0c666bbb50857fc21559a57eba205c6ca2c10`
- **Hugging Face：** [Prime6 v2 RC2（`v2-rc2/` @ `69436ad`）](https://huggingface.co/Luigi/Prime6-2GB-meeting-summarizer-zh-LiteRT/tree/69436ad573f2ac386afe648ab8ee1032c179c588/v2-rc2)。倉庫名稱沿用舊網址以相容既有連結；根目錄仍封存已退役的 Prime6-2GB v1 檔案
- **引擎：** [mfa 引擎](https://huggingface.co/Luigi/Prime6-mfa-engine)（fork 版 `mfa::Engine`＋`libLiteRt.so`）
- **校驗與整合：** [RC2_SHA256SUMS](reports/rc2/RC2_SHA256SUMS)、[App 整合指南](docs/voxsumdroid-integration.md)（§11–§13）

### 模型配方與解碼鏈

- **量化／訓練：** Option C 約 3.0 bpw：`2-bit/channel + 4-bit/channel` QAT＋Phase B OPD，使用原生 XNNPACK 核心。
- **取樣設定 v2.1：** [sampler_profile_v2_1.json](reports/rc2/sampler_profile_v2_1.json)；App 端後處理為 `v2nocap`。下列品質分數即以這條出貨解碼鏈產生。

### C++ 手機端 0-diff 對齊

- **Gate A（logits 重播）：** 7/7 段 0 token、0 字元差異。
- **Gate B（同 ISA）：** logits bit-identical（Android `x86_64`／`arm64`、iOS `arm64`）。
- 報告：[打包與門檻](reports/rc2/RC2_PACK_AND_GATE_REPORT.md)、[C++ 對齊](reports/rc2/RC2_CPP_PARITY_REPORT.md)、[手機品質與 Gate A／B](reports/rc2/RC2_PHONE_QUALITY_REPORT.md)（PrimeMinutes [#60](https://github.com/vieenrose/PrimeMinutes/pull/60)／[#61](https://github.com/vieenrose/PrimeMinutes/pull/61)）

### 品質（Radar 2：三模型）

![Radar 2：Prime6 v2 RC2、Google Gemma 4 E4B Mobile、Nvidia Nemotron 3.5 Bolt 4GB](docs/img/radar2.svg)

**Prime8 進入 RC 階段後，才會加入本雷達圖比較。**

| 軸（皆越高越好） | Prime6 v2 RC2 | Google Gemma 4 E4B Mobile | Nvidia Nemotron 3.5 Bolt 4GB |
|---|---|---|---|
| 1 · 每次矛盾的字數 | **488** | 358 | 310 |
| 2 · 摘要 ≤ 2,000 字/段 % | **100.0** | 38.5 | 97.4 |
| 3 · 記憶體餘裕 GB（3.5 − `VmHWM`，A53 4k） | **1.35** | OOM | 0.90 |
| 4 · 非無依據單元 %（100 − 無依據 %，含矛盾） | 99.68 | **99.71** | 98.79 |
| 5 · 覆蓋率 d3 | **0.661** | 0.620 | 0.593 |
| 6 · 預填速度 tok/s（A53 4k 冷） | 30.2 | OOM | **32.4** |

同一批評審結果的細項：

| 模型 | 單元數 | 矛盾率 % | 每千字矛盾 | 無依據 % |
|---|---|---|---|---|
| Prime6 v2 RC2 | 2206 | 8.12 | 2.05 | 0.32 |
| Google Gemma 4 E4B Mobile（原版，未微調） | 4246 | 9.17 | 2.79 | 0.29 |
| Nvidia Nemotron 3.5 Bolt 4GB（官方基底，未微調，Q4） | 1409 | 14.49 | 3.22 | 1.21 |

- **同一套規則：** 三個模型用同一批 msdev／q12／ali20（43 場、54 段）、同一個評審（Gemini Web Hydrogen，`minor` 計為有依據）、同一個 d3 腳本；軸 1、2、4、5 皆為**三資料集等權平均**。因此 RC2 的 d3（`d3_correct`）在此為 0.661（三集等權平均；同批 43 場、577 題合併計算為 0.669），與發佈門檻的 0.662（`d3_net`，43 場、577 題合併計算；其三集平均為 0.655）指標與算法皆不同。
- **差異須留意：** 各模型以自己的產品解碼鏈產出；RC2 於 2026-12-19 評審，另兩者約於 2026-12-04 評審。RC2 另有乾淨收尾 42/43、rep4 0.0659。
- **尺度：** 各軸以三個模型中的最小值→最大值正規化（最差→最佳），只反映相對位置；差距大小請看表中數值。`OOM` 畫在圓心（✕），不是量測值。
- 完整說明與來源：[reports/radar2_report.md](reports/radar2_report.md)；繪圖腳本：`scripts/radar2.py`。

### 速度與記憶體

**Galaxy Note 10+（SM-N9750、Snapdragon 855、12 GB、Android 12、4 執行緒、`MFA_PREFILL=128`）— Prime6 v2 RC2：**

| 情境 | 預填 | 解碼 | 處理程序記憶體峰值（`VmHWM`） |
|---|---|---|---|
| 4k（3,600 tokens） | 56.6 tok/s（約 64 秒） | 7.35 tok/s | ≤ 2.11 GiB（5 次門檻執行之最大值） |
| 32k（31,900 tokens） | 26.9 tok/s（冷預填約 20 分鐘） | 3.13 tok/s | 2.11 GiB |

32k 冷預填約需 20 分鐘，長會議必須靠增量預填與前綴 KV 複用，不能整段重算。

**Galaxy A53（SM_A5360、8 GB、4 執行緒，4k 冷預填）— 雷達圖軸 3、6 的同機比較：**

| 模型 | 執行器 | 峰值 RAM（`VmHWM`） | 4k 冷預填 | 緊接的第二次執行 | 生成（64 tokens） |
|---|---|---|---|---|---|
| Prime6 v2 RC2 | `mfa_host` | 2,147 MB | 30.2 tok/s（約 119 秒） | 30.3 tok/s | 4.50 tok/s |
| Nvidia Nemotron 3.5 Bolt 4GB | `mfa_engine`（ctx 4096） | 2,597 MB | 32.4 tok/s（約 111 秒） | 35.0 tok/s | 2.45 tok/s |
| Google Gemma 4 E4B Mobile | stock LiteRT-LM | OOM | OOM | — | — |

RC2 與 Bolt 為同機同日實測（2026-12-22）；Gemma 4 E4B Mobile 沿用先前 A53 4k 測試的 OOM 重開機結果，當日未重跑。**Bolt 4GB 的 4k 預填略快；Prime6 v2 RC2 峰值 RAM 少約 450 MB，生成較快。** Bolt 以 `ctx 32768` 設定跑 4k 冷預填時為 2,634 MB、34.4 tok/s。較早發佈的 Bolt 預填值 27.2 tok/s 本次未重現（記憶體 2,598 MB 則吻合）。

Note 10+ 與 A53 的數字不可直接比較。原始紀錄：[reports/rc2/radar2_a53_rc2_bolt.json](reports/rc2/radar2_a53_rc2_bolt.json)。

## Prime8（v8）：研發中，尚未出貨

下一代模型：以**單一模型**統一訓練標題（`TITLE`）、500 字精簡摘要（`SUMMARY_BRIEF_500`）與專用跨會議問答（`RAG_QA`），進一步取代目前以 `Prime6 v2 RC2` 執行長摘要與零樣本 Ask 的架構。**研發中，尚未通過出貨門檻；不承諾出貨日期或品質。進入 RC 階段後才加入上方雷達圖。**

### 產品合約（三模式，單一模型，後綴熱 KV）

`[共用逐字稿 0..N]` 只預填一次，再依後綴範圍順序解碼，不重複佔用逐字稿 KV 記憶體。目前以 split-graph `.tflite`（與 Prime6 相同的 mfa 引擎）評估；最終封裝格式待定。

| # | 模式 | 輸入 | 輸出合約 |
|---|---|---|---|
| 1 | `TITLE`（先行解碼，目標 ≤35 toks、< 5 秒） | 逐字稿 ≤ 32k：`[逐字稿]`＋標題後綴；> 32k：去除標題與時間碼的 `[L_final＋Briefs]` 彙整＋標題後綴 | 單行；≤ 20 中文字或 ≤ 10 英文詞（程式已實作，但英文尚未訓練、尚未驗證，見 [#11](https://github.com/vieenrose/PrimeMinutes/issues/11)）；0 個 `##`、0 個時間碼；隨後 `kv_pos → N` 回捲 |
| 2 | `SUMMARY_BRIEF_500` | `[逐字稿]`（超過 32k 加滾動備忘 `L_k`，≤ 220 tok）＋摘要後綴 | 1–2 個 `##`、每句 30–37 字、去引用後 ≤ 500 字、≤ 6 個 `[mm:ss]`（相鄰間隔 ≥ 60 秒） |
| 3 | `RAG_QA`（跨會議問答） | `[Query]`＋倒 U 形片段 `[R1,R3,…,R4,R2]`（K ≤ 8、≤ 14k toks、片段標記 `[M1 \| YYYY-MM-DD \| mm:ss]`）＋`[Query＋棄答後綴]` | 每項陳述附來源引用 `[M編號 \| YYYY-MM-DD \| mm:ss]`；片段未提及、資訊不足、無法確認或矛盾時校準棄答；0 個 `##` 污染 |

- 推論守衛按模式隔離：`[446, 488]` 句號 EOS 加成與 ≤ 6 個 `[mm:ss]` 狀態機**只在 `SUMMARY_BRIEF_500` 啟用**；`[`、`]`、`|` 列為 `DRY` 斷詞符以保住引用；Python 與 C++ 兩端鎖定 `enable_thinking=false`。
- 超過 32k 時以滾動備忘 `L_0 → L_1 → L_2`（≤ 220 tok）延續上下文。

### 程式碼與 harness（已在 `main`）

- **引擎守衛：** `tools/litert_fused/mfa5_v8/`（#10）
- **Stage-4 訓練／門檻腳本：** [eval/v8_stage4/](eval/v8_stage4/)（#11）
- **LiteRT parity harness：** [eval/v8_litert_parity/](eval/v8_litert_parity/)；整合藍圖 [docs/prime8-mfa-v3-mobile-integration.md](docs/prime8-mfa-v3-mobile-integration.md)（#13）
- **Day 4 harness 與凍結紀錄：** [eval/v8_day4/](eval/v8_day4/)

最近一次寫入本儲存庫的凍結候選是 `day4e`（2026-12-06，**owner 仲裁凍結，不是通過出貨門檻**；`dev20` 可答題引用精確 12/14；手機 RAM 與速度未量測；權重未發佈）。Day 4d／4e 的完整紀錄與訓練配方見[歷史檔](docs/archive/legacy-models-and-experiments.md)。

### 出貨門檻（全數達標才出貨，目前尚未通過）

- **摘要：** 封測盲測 Ŵ ≥ 72% 且 LCB₉₅ ≥ 62%（對 v6／Prime4）、E_sev／段 ≤ 0.25、crit2 ≥ 95.4%。
- **`TITLE`：** 100% 單行且 ≤ 20 字（英文 ≤ 10 詞）、相關度 ≥ 4.3／5.0、0% 無中生有。
- **`RAG_QA`：** 引用 ≥ 85%、幻覺 ≤ 基礎 Bolt＋1 pt、棄答 F1 ≥ 0.85、0% `##` 污染。
- **實機穩定度與效能（soak）：** 摘要 ≤ 28 秒、標題 < 5 秒、RSS ≤ 3.418 GB。**這組數字原以 Galaxy A53 訂定，改用 Note 10+ 後須重新標定**（Note 10+ 與 A53 的數字不可直接比較）。

### 即時化路徑（Prime Minutes）

目標：後綴熱 KV（標題先解、回捲、再解摘要）＋增量預填與 KV 複用＋`Partial(reset)` 串流，對接 Prime Minutes 的串流合約（`Utterance` 增量附加、`UtteranceSnapshot` 穩定區分、`Partial`、`SummaryComplete`）與增量串流 ASR。前綴複用先前實測為 `reused 0`（預填 141–342 秒）；Prime6 的 mfa 引擎已含前綴複用修正，Prime8 路徑尚未重新量測。

## 歷史與已退役模型

- **已退役：** `Prime6-3.5GB`、`Prime6-2GB` v1（原用於 Prime Minutes `0.58.x`），以及原供 Ask 使用的 **`Prime4`（E4B mobile-v2）與 `E2B`（mobile-v1）**——以上模型皆已全面退役，不再提供下載並在 App 更新時自動回收。下載點：[Prime6-3.5GB](https://huggingface.co/Luigi/Prime6-3.5GB-meeting-summarizer-zh-LiteRT)、[Prime6-2GB](https://huggingface.co/Luigi/Prime6-2GB-meeting-summarizer-zh-LiteRT)。
- **完整紀錄：** [docs/archive/legacy-models-and-experiments.md](docs/archive/legacy-models-and-experiments.md) — 舊現況表與下載清單、五模型 Radar 2、`MiniCPM5`／`Olala` llama.cpp 外參基準、舊速度／記憶體表（含 2026-12-01 的 A53 數據）、並排輸出範例、Prime8 Day 4d／4e 紀錄與訓練配方。
- **更早的 v6 實驗：** [docs/v6-legacy-2026-12-04.md](docs/v6-legacy-2026-12-04.md)；其他評估報告見 [reports/](reports/)。

## 文件與授權

- **App 整合指南：** [docs/voxsumdroid-integration.md](docs/voxsumdroid-integration.md)（Prime6 見 §11–§13；Prime8 部分待補）
- **RC2 報告：** [reports/rc2/](reports/rc2/)
- **雷達圖報告：** [reports/radar2_report.md](reports/radar2_report.md)
- **Prime6（`0.58.x`）檔案校驗：** [reports/v6_release_manifest.md](reports/v6_release_manifest.md)
- **授權：** [Prime Open-Source License (POSL) 1.0](LICENSE)（商業使用有營收門檻，詳見條款）。
