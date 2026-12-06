# Meeting Summarizer — Prime Minutes 端側會議摘要模型

> **Overview (English).** On-device meeting summarizer for the **Prime Minutes** Android/iOS app (LiteRT + a forked `mfa::Engine`, per-token INT8 KV).
> - **Ships in the next Prime Minutes version:** `Prime6-3.5GB` and `Prime6-2GB`, an *interim* model. It replaces all older summary models, AI notes are removed, and Prime6 is also meant to answer **Ask** (not yet trained or evaluated on RAG). Coverage and readability are better than before, but summary quality is **not fully fixed** ([PrimeMinutes #10](https://github.com/vieenrose/PrimeMinutes/issues/10), [#1](https://github.com/vieenrose/meeting-summarizer/issues/1) stay open).
> - **In progress, one app version later:** `Prime8` / v8, the actual fix (modes `TITLE`, `SUMMARY_BRIEF_500`, `RAG_QA`). **No release gate is fully green yet.** Its code currently lives on branch `v8/day1-eval-scrubber`. Candidate `day4e` was **frozen on 2026-12-06 by owner decision (an arbitrage, not a passed gate)**: 12/14 exact citations on `dev20` answerable items; see the Day 4e section.
> - **Languages:** trained and evaluated on **Traditional Chinese (zh-TW) only**. English and Simplified Chinese are **untrained and unmeasured** ([PrimeMinutes #11](https://github.com/vieenrose/PrimeMinutes/issues/11)); the `-zh-` in the Hugging Face repo names means exactly that.
> - **Speed/RAM reference device:** Galaxy Note 10+ (Snapdragon 855, 12 GB) since 2026-12-05. The Galaxy A53 is no longer accessible, so A53 figures are historical.
> - **Where to click:** [Prime6-3.5GB](https://huggingface.co/Luigi/Prime6-3.5GB-meeting-summarizer-zh-LiteRT) · [Prime6-2GB](https://huggingface.co/Luigi/Prime6-2GB-meeting-summarizer-zh-LiteRT) · [mfa engine](https://huggingface.co/Luigi/Prime6-mfa-engine) · [integration guide](docs/voxsumdroid-integration.md) (§11–§13).

## 現況一覽（2026-12-05）

| 項目 | 狀態 | 說明 |
|---|---|---|
| **Prime6-3.5GB / Prime6-2GB** | **下一版 App 出貨（過渡模型）** | 取代所有舊摘要模型、移除 AI 筆記，並規劃同時負責 **Ask**（尚未針對 RAG 訓練或評估，待驗證）。覆蓋率較高、摘要比舊模型更易讀，但**尚未根治摘要品質問題**（[Prime Minutes #10](https://github.com/vieenrose/PrimeMinutes/issues/10)、[本倉 #1](https://github.com/vieenrose/meeting-summarizer/issues/1) 仍開啟） |
| **Prime8（v8）** | **研發中，再下一版 App 出貨** | 單一模型、三模式（標題、摘要、問答）。**目前沒有任何出貨門檻全綠**；`day4e` 已於 2026-12-06 由 owner 裁定凍結（見下方 Day 4e）。評估與服務端程式碼在分支 `v8/day1-eval-scrubber`，尚未合併到 `main` |
| **語言** | **僅繁體中文（zh-TW）** | **英文與簡體中文尚未訓練、尚未量測**（[PrimeMinutes #11](https://github.com/vieenrose/PrimeMinutes/issues/11)） |
| **速度／記憶體基準** | **Galaxy Note 10+** | 2026-12-05 起取代 Galaxy A53（A53 目前無法存取）。Prime6-2GB、Prime6-3.5GB 與 Prime8（d4d）在 Note 10+ 均已有量測（見下） |
| **iOS** | 引擎尚未建置 | 需要 macOS；步驟見[引擎卡片](https://huggingface.co/Luigi/Prime6-mfa-engine) |

## 下載與整合（Prime6）

- **模型與引擎（Hugging Face）：**
  - [Prime6-3.5GB（`33c5483`）](https://huggingface.co/Luigi/Prime6-3.5GB-meeting-summarizer-zh-LiteRT)：品質優先版
  - [Prime6-2GB（`c740721`）](https://huggingface.co/Luigi/Prime6-2GB-meeting-summarizer-zh-LiteRT)：輕量版（主圖 1.65 GB）
  - [mfa 引擎（`0218b13`）](https://huggingface.co/Luigi/Prime6-mfa-engine)：Android arm64-v8a；執行於手機 `libLiteRt.so`＋分叉 `mfa::Engine`
- **檔案大小與 SHA-256：** [reports/v6_release_manifest.md](reports/v6_release_manifest.md)
- **App 整合規格與檢查表：** [docs/voxsumdroid-integration.md](docs/voxsumdroid-integration.md)（§11–§13）

## Prime6 的品質與效能

### 品質（Radar 2）

![Radar 2：Prime6-3.5GB、Prime6-2GB、e4b mobile ft v2](docs/img/radar2.svg)

| 模型 | 單元數 | 矛盾率 % | 每矛盾字數（↑佳） | 每千字矛盾 | 無依據 % | d3（3 集均值） |
|---|---|---|---|---|---|---|
| Prime6-3.5GB | 3016 | 7.64 | 449 | 2.23 | 0.14 | 0.6980 |
| Prime6-2GB | 3268 | 14.37 | 225 | 4.44 | 0.56 | 0.6145（LiteRT；crit2 53/54、crit7 54/54） |
| e4b mobile ft v2 | 3572 | 9.04 | 345 | 2.90 | 0.12 | 0.6940 |
| e4b mobile（Gemma-4 E4B 官方，未微調；參照） | 4246 | 9.17 | 358 | 2.79 | 0.29 | 0.6197 |
| Bolt 4GB（v5 架構，Q4；參照） | 1409 | 14.49 | 310 | 3.22 | 1.21 | 0.5930 |

- **定義：** 每矛盾字數 = 1000 ÷（被評審句子每千字的矛盾數，含引用字元）；以 251 則 Gemini Web Hydrogen 回覆、msdev／q12／ali20 三集均值計。
- **參照模型：** e4b mobile 與 Bolt 4GB 取自同一批 251 則 Hydrogen 回覆；雷達圖只畫 Prime6-3.5GB、Prime6-2GB 與 e4b mobile ft v2，記憶體與預填速度（crit 3/6）已改用 Galaxy Note 10+ 數據，六軸皆有量測值。
- **Prime6-2GB** 的 Hydrogen 評審已完成（67 批、3,268 單元、0 問題；`minor` 併入 `supported`，與其他臂同規則）：矛盾 4.44／千字（msdev 5.38、q12 4.26、ali20 3.67）、無依據 0.56 %。矛盾率明顯高於 Prime6-3.5GB（2.23／千字），這是體積換品質的代價；它的 RAM 約 1.98 GB。
- 完整報告：[reports/radar2_report.md](reports/radar2_report.md)；指標 JSON：`reports/v5_contr_hydroW/radar2_metrics.json`；繪圖腳本：`scripts/radar2*.py`。

### 速度與記憶體（Galaxy Note 10+，Prime6-2GB）

Samsung SM-N9750（Snapdragon 855、12 GB、Android 12）、4 執行緒、`MFA_PREFILL=128`、2026-12-05 乾淨量測：

| 情境 | 預填 | 解碼 | 處理程序記憶體峰值（`VmHWM`） |
|---|---|---|---|
| 4k（3,600 tokens） | 約 36 tok/s（約 98 秒） | 約 5.3 tok/s | 約 1.96 GB |
| 32k（31,900 tokens） | 約 21 tok/s（約 25 分鐘） | 約 2.1 tok/s | 約 1.98 GB |

- 32k 期間裝置可用記憶體最低約 7.4 GB。
- 32k 冷預填約需 25 分鐘，所以長會議必須靠增量預填與前綴 KV 複用，不能整段重算。
- 「4k 冷／熱」兩次預填相同，因為都從頭預填，並未測試前綴複用。
**各模型並排（同一支 Note 10+、同一天量測；預填／解碼單位 tok/s）：**

| 模型 | 預填 4k／32k | 解碼 4k／32k | `VmHWM` | 備註 |
|---|---|---|---|---|
| Prime6-2GB | 36／21 | 5.3／2.1 | 約 1.98 GB | mfa 引擎 |
| Prime6-3.5GB | 39.1／19.3 | 4.67／1.83 | 3.32–3.33 GB | mfa 引擎 |
| Prime8（d4d） | 44.2／21.6 | 4.95／1.83 | 3.30–3.32 GB | mfa 引擎；品質未過關（見上） |
| e4b mobile-v2（Gemma-4 E4B 官方，參照） | 31.2／未測 | 4.52／未測 | 約 7.0 GB | LiteRT-LM 原版 CPU，僅 4k |
| Bolt 4GB 官方（參照） | 37.3（866 tokens） | 4.32 | 約 3.73 GB | 官方 `.litertlm` 圖形的上下文上限只有 2048 tokens：4k、32k 會報 `Exceeding the maximum number of tokens allowed`，**無法讀整場會議** |
- **歷史資料（不可與上表比較）：** Prime6-3.5GB 在 Galaxy A53 的 32k 實測 `VmHWM` 3.407 GB、預填 14.8 tok/s、解碼 1.69 tok/s（見 [docs/v6-legacy-2026-12-04.md](docs/v6-legacy-2026-12-04.md)）。

## Prime8（v8）：研發中，尚未達標

### 凍結候選：`day4e`（2026-12-06，owner 裁定）

**這是 owner 的仲裁，不是通過出貨門檻。** 決定原文：「On gèle `day4e` et on rend la main au Mainteneur」。

- **檔案：** `model_split_lm_v8_d4e.tflite`，2,661,121,280 B，sha256 `35a131e2c45cb58566105af89bf2728ecb68fe3a96ec688322e7fce43016fe67`（2026-12-06 重新校驗相符）。base 為 Bolt bf16 ＋ DPO LoRA（13 對、6 步）。**權重尚未發布到 Hugging Face**（待 owner 同意）。
- **評分：** 單一官方尺度，Gemini 4 Hydrogen 12 次判分（168 個判斷），`dev20` 14 個可答題，主機端 `.tflite`，**非手機實機**：

| 指標 | `day4e` |
|---|---|
| `[[k]]` 引用精確 | 12/14 = 85.7%（排除壞金標 `dev20_en_ans_01`：12/13 = 92.3%，高於產品守線 90%） |
| 事實正確 | **12/14**（見下方金標更正；評審原判 11/14） |
| Check A（標題，7 場多視窗會議） | 7/7 單行、0 bleed |
| Check B-11 | 引用 7/7、正確 7/7、棄答 4/4，英文 2/2 |
| 棄答（`dev20`） | 6/6；誤棄答 4.8%；乾淨棄答 10/10 |
| 迴圈／時間碼洩漏／格式錯誤引用 | 0／0／0 |

- **`dev20` 金標瑕疵：** `dev20_zh_s_02` 金標寫 `6310`，但引用片段 `[[5]]` 逐字為「六千三百一」＝6301，所以「唯一的數字錯誤」是金標錯，**六個候選皆被同一錯誤扣分**；`dev20_zh_s_06` 的 `gold_facts` 缺少同義詞（個人自付／個人自理／自己承擔），金標檔未改，由「混合」規則下的語意判分涵蓋；`dev20_en_ans_01` 答案在檢索視窗外，所有候選皆失敗，不具鑑別力。owner 已於 2026-12-06 決定**採用更正後的金標為官方**（`eval/v8_day4/dev_rag_20.json`，唯一數值變更為 `dev20_zh_s_02`；舊金標保留為 `dev_rag_20.original.json`）。**事實正確性官方規則為「混合」：數字與單位嚴格，措辭與同義詞寬鬆。** `dev20_zh_2h_01` 的處置仍待決（目前僅標為診斷）。
- **尚未驗證，請勿當成已達成：**
  - Lock-128（128 個 RAG 案例、25 場未見會議）從未建立，Carbon 的停止判準因此**未能評估**。
  - 自動「正確性」代理**不是門檻**：修復後與人工標籤一致 86.8%、Cohen κ 0.649，門檻為 92% 與 κ ≥ 0.85；剩餘分歧是「嚴格或寬鬆」的定義問題。
  - 評審是 Gemini 4 Hydrogen，不是人；它沒有複審上述金標。
  - 兩種數字守衛皆已放棄（引擎端無 chunk 資訊；呼叫端實測 0 次修正、p95 4.82 s → 9.82 s、誤重試 9.7%）。
  - Prime8 在手機上的 RAM 與速度**尚未量測**（上表 d4d 數字不代表 `day4e`）。
- **紀錄與腳本：** [eval/v8_day4/](eval/v8_day4/)（harness、系譜腳本、105 個人工標籤案例、各實驗報告）。

### 目前進度（Day 4d，2026-12-05）

- 選定 `end` 分支，在主機端 `.tflite` 伺服器上評估（dev N=16，**非手機實機**）：`RAG_QA` 均分 0.9167、`SUMMARY_BRIEF_500` 合規 87.5%、`TITLE` 15/16、`CheckB_20` 精確 85.7%（12/14）。
- **這些數字僅供參考，不是定案：** dev 只有 16 題，95% 誤差約 ±0.14；評分器正在改版，新評分器在 `CheckB_20` 給 `end` 的 RAG 分數為 0.760（可答題 0.66），閘門仍未達標。
- 已做：評估伺服器確定性修正；摘要與標題的後處理在離線評估達到 16/16（尚未移植到 C++ 引擎）。
- **缺口：** `TITLE` 15/16 < 100%；摘要合規 87.5%（缺口為相鄰時間碼間隔 < 60 秒）；`CheckB_20` 85.7% < 90%；封測 `data/v8test/`、盲測人評與手機浸泡皆尚未執行。
- 細節見本頁最下方「訓練與評估細節」。

### 產品合約（三模式，單一模型，後綴熱 KV）

`[共用逐字稿 0..N]` 只預填一次，再依後綴範圍順序解碼，不重複佔用逐字稿 KV 記憶體。目前以 split-graph `.tflite`（與 Prime6 相同的 mfa 引擎）評估；最終封裝格式待定。

| # | 模式 | 輸入 | 輸出合約 |
|---|---|---|---|
| 1 | `TITLE`（先行解碼，目標 ≤35 toks、< 5 秒） | 逐字稿 ≤ 32k：`[逐字稿]`＋標題後綴；> 32k：去除標題與時間碼的 `[L_final＋Briefs]` 彙整＋標題後綴 | 單行；≤ 20 中文字或 ≤ 10 英文詞（程式已實作，但英文尚未訓練、尚未驗證，見 [#11](https://github.com/vieenrose/PrimeMinutes/issues/11)）；0 個 `##`、0 個時間碼；隨後 `kv_pos → N` 回捲 |
| 2 | `SUMMARY_BRIEF_500` | `[逐字稿]`（超過 32k 加滾動備忘 `L_k`，≤ 220 tok）＋摘要後綴 | 1–2 個 `##`、每句 30–37 字、去引用後 ≤ 500 字、≤ 6 個 `[mm:ss]`（相鄰間隔 ≥ 60 秒） |
| 3 | `RAG_QA`（跨會議問答） | `[Query]`＋倒 U 形片段 `[R1,R3,…,R4,R2]`（K ≤ 8、≤ 14k toks、片段標記 `[M1 \| YYYY-MM-DD \| mm:ss]`）＋`[Query＋棄答後綴]` | 每項陳述附來源引用 `[M編號 \| YYYY-MM-DD \| mm:ss]`；片段未提及、資訊不足、無法確認或矛盾時校準棄答；0 個 `##` 污染 |

- 推論守衛按模式隔離：`[446, 488]` 句號 EOS 加成與 ≤ 6 個 `[mm:ss]` 狀態機**只在 `SUMMARY_BRIEF_500` 啟用**；`[`、`]`、`|` 列為 `DRY` 斷詞符以保住引用；Python 與 C++ 兩端鎖定 `enable_thinking=false`。
- 超過 32k 時以滾動備忘 `L_0 → L_1 → L_2`（≤ 220 tok）延續上下文。

### 出貨門檻（全綠才出貨，目前沒有任何一項全綠）

- **摘要：** 封測盲測 Ŵ ≥ 72% 且 LCB₉₅ ≥ 62%（對 v6／mobile-v2）、E_sev／段 ≤ 0.25、crit2 ≥ 95.4%。
- **`TITLE`：** 100% 單行且 ≤ 20 字（英文 ≤ 10 詞）、相關度 ≥ 4.3／5.0、0% 無中生有。
- **`RAG_QA`：** 引用 ≥ 85%、幻覺 ≤ 基礎 Bolt＋1 pt、棄答 F1 ≥ 0.85、0% `##` 污染。
- **手機浸泡：** 摘要 ≤ 28 秒、標題 < 5 秒、RSS ≤ 3.418 GB。**這組數字原以 Galaxy A53 訂定，改用 Note 10+ 後須重新標定**（Note 10+ 與 A53 的數字不可直接比較）。

### 即時化路徑（Prime Minutes）

目標：後綴熱 KV（標題先解、回捲、再解摘要）＋增量預填與 KV 複用＋`Partial(reset)` 串流，對接 Prime Minutes 的串流合約（`Utterance` 增量附加、`UtteranceSnapshot` 穩定區分、`Partial`、`SummaryComplete`）與增量串流 ASR。前綴複用先前實測為 `reused 0`（預填 141–342 秒）；Prime6 的 mfa 引擎已含前綴複用修正，Prime8 路徑尚未重新量測。

## 文件、歷史與授權

- **App 整合指南：** [docs/voxsumdroid-integration.md](docs/voxsumdroid-integration.md)（Prime6 見 §11–§13；Prime8 部分待補）
- **Prime6 檔案校驗：** [reports/v6_release_manifest.md](reports/v6_release_manifest.md)
- **Prime6 評估報告：** [reports/radar2_report.md](reports/radar2_report.md)
- **v6 實驗歷史與比較範例（已凍結）：** [docs/v6-legacy-2026-12-04.md](docs/v6-legacy-2026-12-04.md)
- **Prime8 Day 4 harness 與凍結紀錄：** [eval/v8_day4/](eval/v8_day4/)
- **Prime8 程式碼：** 分支 `v8/day1-eval-scrubber`（`eval/title_rag_v8.py`、`eval/rag_prompt_v8.py`、`scripts/lt_server_v8.py` 等）
- **授權：** 本倉庫目前尚未指定授權條款（待 owner 決定）。

<details>
<summary>訓練與評估細節（內部研發紀錄）</summary>

### Day 4d 主機端評估

| 指標 | `_mid` | `end`（選定） |
|---|---|---|
| `RAG_QA` 均分 | 0.7917 | 0.9167 |
| `SUMMARY_BRIEF_500` 合規 | 68.75% | 87.5% |
| `TITLE` | 15/16 | 15/16 |
| `CheckB_20` 精確 | 78.6%（兩次執行出現 12/14 與 11/14） | 85.7%（12/14） |
| 主機速度（預填／解碼） | 138／5.12 tok/s | 120／4.44 tok/s |

- 前一輪 Day 4c（較舊評分器）：Brief 0.75、`TITLE` 1.00、RAG 0.7167。
- 確定性修正後，`end` 在 `CheckB_20` 三次執行輸出一致（12/14）。
- 新評分器 `hybrid_rag_gate_v2` 在 `CheckB_20` 上重算 `end`：0.760（棄答 1.0，可答題 0.66，主要受事實召回限制）；這是另一個資料集與評分方式，不能與上表的 dev-16 均分直接比較。
- 摘要與標題的後處理在離線評估：摘要 14 → 16/16、標題 15 → 16/16（C++ 引擎尚未移植）。
- 候選 RAG 後綴 S2 在 `CheckB_20` 為 13/14，但 dev-16 下降約 0.02，且有引用錯誤，因此未採用。
- 以上皆為 dev N=16，僅供趨勢參考。

### 研發排程與訓練配方（Fast-Track D1–D6）

教師與評審只走 Gemini Task 網頁＋Google Drive；RTX 5090＋DGX Spark 只在 `Dr. GRPO` 內圈作為快速校準代理。

1. **D1：** 封存 `data/v8test/`、清除 Track-B-v2 迴圈片段、落地 C++ 熱 KV 回捲與守衛、打包 Gemini Task。
2. **D2：** 1.5 epoch 32k 多任務 SFT（65/12/23）＋`Context-DPO`、零 LLM 哨兵檢查。
3. **D3：** 多任務 `Dr. GRPO`（80/14/6 分組、βKL 0.06 RAG／0.025 摘要）＋`SLERP` 回 DPO。
4. **D4：** `D2_S12`（約 5 bpw）QAT-KD → 注入打包 → 主機對齊＋手機浸泡。
5. **D5：** 封測 `v8test`＋盲測人評 A/B → 通過全部出貨門檻後才發佈 v8.0。
6. **D6：** 解耦 ≤ 2.50 bpw 精簡版（約 1.98 GB、`qdu8`＋HR＋OCTAV＋RCO、全局 donor k/v 用 `QC8W`）、手機浸泡＋封測門檻。

主計畫存於內部，未隨本倉庫公開。

</details>
