# Meeting Summarizer — Prime6（過渡出貨）與 Prime8 / v8（研發中）

> **Overview (English).** On-device meeting summarizer for the **Prime Minutes** Android/iOS app (LiteRT + a forked `mfa::Engine`).
> - **Shipping in the next Prime Minutes version:** `Prime6-3.5GB` and `Prime6-2GB`, an *interim* model that replaces all older summary models; AI notes are removed and Prime6 is also meant to answer **Ask**. Coverage and readability are better than before, but summary quality is **not fully fixed** ([PrimeMinutes #10](https://github.com/vieenrose/PrimeMinutes/issues/10), [#1](https://github.com/vieenrose/meeting-summarizer/issues/1) stay open).
> - **In progress, one app version later:** `Prime8` / v8 (the actual fix). **No release gate is fully green yet** (see Status below).
> - **Languages:** trained and evaluated on **Traditional Chinese (zh-TW) only**. English and Simplified Chinese are **untrained and unmeasured** ([PrimeMinutes #11](https://github.com/vieenrose/PrimeMinutes/issues/11)); the `-zh-` in the Hugging Face repo names means exactly that.
> - **Speed/RAM reference device:** since 2026-12-05 the **Galaxy Note 10+ (SM-N9750, Snapdragon 855, 12 GB)** replaces the Galaxy A53 (no longer accessible). First clean `Prime6-2GB` run there (4 threads, `MFA_PREFILL=128`): 4k prefill ≈ 36 tok/s, decode ≈ 5.3 tok/s; 32k prefill ≈ 21 tok/s (≈ 25 min), decode ≈ 2.1 tok/s; peak process RSS ≈ 2.0 GB. Older A53 figures below are historical and not comparable; thresholds set on the A53 must be re-calibrated on the Note 10+.

> **方向（2026-12-05，owner 決策）：Prime6（Prime6-3.5GB / Prime6-2GB）是過渡模型：覆蓋率較高、摘要比所有舊模型更易讀，雖未完全解決摘要品質問題（[Prime Minutes #10](https://github.com/vieenrose/PrimeMinutes/issues/10)），仍隨 Prime Minutes 下一版出貨並取代所有舊摘要模型；英文與簡體中文尚未訓練亦未量測（已知問題，[#11](https://github.com/vieenrose/PrimeMinutes/issues/11)）。v8（Prime8）持續改進至達到出貨門檻，於再下一版出貨。**
> 新一代摘要器 **v8 / Prime8**：單一共用 `Bolt-E4B` `.litertlm`，32k 上下文三模式——
> `SUMMARY_BRIEF_500`（≤500 字執行摘要＋Audio-Map）、`TITLE`（全場標題）、
> `RAG_QA`（會議資料集問答，校準棄答、零 `##` 污染）——執行於手機 LiteRT
>（`libLiteRt.so`＋分叉 `mfa::Engine`＋per-token INT8 KV）。排程見 `v8_Master_Plan_v1.4`
>（Fast-Track D1–D6、`Bolt-E4B` 唯一、零 `agy` Gemini Task）。v6 的實驗歷史與比較範例在
> [docs/v6-legacy-2026-12-04.md](docs/v6-legacy-2026-12-04.md)；Prime6 的整合文件見 [docs/voxsumdroid-integration.md](docs/voxsumdroid-integration.md)（§12、§13）。

## 狀態（Day 4d，2026-12-05）

- **選定 `end` arm（Day 4d；dev N=16；主機端 `.tflite` 伺服器評估，**非**手機實機）：**
  RAG 均分 **0.9167**（`_mid` 0.7917）、Brief 合規 **87.5%**（`_mid` 68.75%）、
  `TITLE` **15/16**、`CheckB_20` 精確 **85.7%**（12/14；`_mid` 78.6%）。
  主機速度：預填約 120 tok/s、解碼約 4.44 tok/s。
  前一輪 Day 4c（較舊評分器）：Brief 0.75、`TITLE` 1.00、RAG 0.7167。
- **數值的限制：** dev N=16 每題約 6 pt，95% 誤差約 ±0.14；`_mid` 的 `CheckB_20` 兩次執行結果不同（12/14 與 11/14），
  評估伺服器的確定性修正與新評分器（RAG 評分改版）正在進行，因此以上數字僅供參考，不是定案。
- **已知缺口（尚不可出貨，目前沒有任何門檻全綠）：** `TITLE` 15/16 < 100%；Brief 合規 87.5%
  （缺口為相鄰時間碼間隔 < 60 秒）；`CheckB_20` 85.7% < 90%；RAG 均分雖高於 0.85，
  但評分器改版中，須於封測確認；封測 `data/v8test/`、Day-5 盲測人評
  （Ŵ >= 72%、LCB95 >= 62%、E_sev/段 <= 0.25、TITLE >= 4.3/5.0）與 Note 10+ 浸泡（原 A53 浸泡，2026-12-05 改以 Note 10+ 為速度／記憶體基準）皆待執行。
- **下一步：** 評分器確定性與改版 -> Brief 後處理（時間碼間隔）與 `TITLE` 規則修正 -> RAG 後綴候選驗證
  -> 封存 `data/v8test/` -> Note 10+ 浸泡（摘要 <= 28 秒、標題 < 5 秒、RSS <= 3.418 GB；此門檻原以 A53 訂，待於 Note 10+ 重新標定）-> 盲測人評 A/B ->
  Stage-4B 精簡 `<= 2.50 bpw`（`~1.98 GB`、`qdu8`+HR+OCTAV+RCO、全局 donor k/v 用 `QC8W`）。

## 產品合約（三模式、單一共用 `.litertlm`、後綴熱 KV）

`[共用逐字稿 0..N]` 只預填一次，再依後綴範圍順序解碼，不重複佔用逐字稿 KV 記憶體：

| # | 模式 | 提示詞順序 | 輸出合約 |
|---|---|---|---|
| 1 | `TITLE`（先行，≤35 toks、<5 秒） | `[逐字稿]`＋標題後綴 | 單行、≤20 中文字（英文未訓練／未驗證，見 [#11](https://github.com/vieenrose/PrimeMinutes/issues/11)），0 `##`、0 時間碼；隨後 `kv_pos → N` 回捲 |
| 2 | `SUMMARY_BRIEF_500` | `[逐字稿]`（超 32k 加 `L_k` 備忘）＋摘要後綴 | 1–2 個 `##`、每句 30–37 字、去引用後 ≤500 字、≤6 個 `[mm:ss]`（間隔 ≥60 秒） |
| 3 | `RAG_QA` | `[Query]`＋倒 U 形片段 `[R1,R3,…,R4,R2]`（K ≤ 8、≤14k toks、`[M1 \| 日期 \| mm:ss]`）＋`[Query＋棄答後綴]` | 有據引用 `[M1 \| mm:ss]` 或校準棄答，0 `##` 污染 |

C++ 守衛按模式隔離：`[446, 488]` 句號 EOS 加成＋≤6 時間戳狀態機**只跑摘要模式**；
`[` 與 `|` 列為 `DRY` 斷詞符以保住引用；Python 與 C++ 兩端鎖定 `enable_thinking=false`。
超 32k 時以滾動 `L_0 → L_1 → L_2` 備忘（≤220 tok）延續上下文。

## 出貨門檻（全綠才出貨）

- **摘要：** 封測盲測 Ŵ ≥ 72% 且 LCB₉₅ ≥ 62%（對 v6/mobile-v2）、E_sev/段 ≤ 0.25、crit2 ≥ 95.4%。
- **`TITLE`：** 100% 單行 ≤20 字（英文詞數門檻待英文支援後訂）、相關度 ≥ 4.3/5.0、0% 無中生有。
- **`RAG_QA`：** 引用 ≥ 85%、幻覺 ≤ 基礎 Bolt＋1 pt、棄答 F1 ≥ 0.85、0% `##` 污染。
- 教師／評審**只走 Gemini Task 網頁＋Drive**（Carbon/Neon 教、Hydrogen/Neon 判、零 `agy`）；
  RTX 5090＋DGX Spark 只在 `Dr. GRPO` 內圈當快速校準代理。

## 快速排程（D1–D6）

1. **D1：** 封存 `data/v8test/`、清除 Track-B-v2 迴圈片段、落地 C++ 熱 KV 回捲＋守衛、打包 Gemini Task。
2. **D2：** 1.5 epoch 32k 多任務 SFT（65/12/23）＋`Context-DPO`、零 LLM 哨兵檢查。
3. **D3：** 多任務 `Dr. GRPO`（80/14/6 分組、βKL 0.06 RAG／0.025 摘要）＋`SLERP` 回 DPO。
4. **D4：** `D2_S12`（~5 bpw）QAT-KD → `inject_litertlm` → 主機對齊＋Note 10+ 浸泡（原 A53）
  （摘要 ≤28 秒、標題 <5 秒、RSS ≤ 3.418 GB）。
5. **D5：** 封測 `v8test`＋盲測人評 A/B → 通過全部出貨門檻後才發佈 v8.0。
6. **D6：** 解耦 ≤2.50 bpw 精簡版（`qdu8`＋HR＋RCO、全局 donor k/v 用 `QC8W`）、Note 10+ 浸泡（原 A53）＋封測門檻。

## 即時化路徑（Prime Minutes）

後綴熱 KV（TITLE 先解 ≤35 toks、回捲、再解 BRIEF）＋增量預填 KV 複用＋`Partial(reset)`
串流，目標對接 Prime Minutes 串流合約（`Utterance` 增量附加／`UtteranceSnapshot`
穩定區分／`Partial`／`SummaryComplete`）與增量串流 ASR。待辦：`mfa5` 前綴複用修正
（CPU 實測皆 `reused 0`、預填 141–342 秒）＋上述 Note 10+ 浸泡，之後直播摘要才省得下轉寫等待時間。

## v6 雷達圖 2（Radar 2）：Prime Minutes 下一版出貨 `Prime6-3.5GB` 與 `Prime6-2GB`

下一個 Prime Minutes 版本以 **Prime6-3.5GB 與 Prime6-2GB** 取代所有舊摘要模型（Prime8 於再下一版）。

![Radar 2：Prime6-3.5GB、Prime6-2GB、e4b mobile ft v2](docs/img/radar2.svg)

| 模型 | 單元數 | 矛盾率 % | 每矛盾字數（↑佳） | 每千字矛盾 | 無依據 % | d3（3 集均值） |
|---|---|---|---|---|---|---|
| Prime6-3.5GB | 3016 | 7.64 | 449 | 2.23 | 0.14 | 0.6980 |
| Prime6-2GB | 未測 | 未測 | 未測 | 未測 | 未測 | 0.6145（LiteRT；crit2 53/54、crit7 54/54） |
| e4b mobile ft v2 | 3572 | 9.04 | 345 | 2.90 | 0.12 | 0.6940 |

- **定義：** 每矛盾字數 = 1000 ÷（被評審句子每千字的矛盾數，含引用字元）；以 251 則 Gemini Web Hydrogen 回覆、msdev／q12／ali20 三集均值計。
- **Prime6-2GB** 尚未完成 Hydrogen 評審的彙整，且速度／記憶體量測改以 Note 10+ 為基準（A53 無法存取；32k 實測峰值 `VmHWM` ≈ 1.98 GB、預填 ≈ 21 tok/s、解碼 ≈ 2.1 tok/s，見上方說明），其餘 crit 1/3/4/6 在此表仍標 **未測**（crit 3/6 的門檻以 A53 訂，待重新標定），雷達圖僅畫已測軸（crit 2、crit 5）。
- 完整報告：[reports/radar2_report.md](reports/radar2_report.md)；指標 JSON：`reports/v5_contr_hydroW/radar2_metrics.json`；腳本 `scripts/radar2*.py`。

### v6 for Prime Minutes — 發佈連結

- [Prime6-3.5GB（HF，`33c5483`）](https://huggingface.co/Luigi/Prime6-3.5GB-meeting-summarizer-zh-LiteRT)、[Prime6-2GB（HF，`c740721`）](https://huggingface.co/Luigi/Prime6-2GB-meeting-summarizer-zh-LiteRT)、[mfa 引擎（HF，`0218b13`；Android arm64-v8a，iOS 步驟見卡片）](https://huggingface.co/Luigi/Prime6-mfa-engine)。
- 檔案大小與 SHA-256：[reports/v6_release_manifest.md](reports/v6_release_manifest.md)；App 整合：[docs/voxsumdroid-integration.md](docs/voxsumdroid-integration.md)（§11–§13）。

## 連結

- 主計畫：`v8_Master_Plan_v1.4_FastTrack_Bolt4GB_MultiFunc_2026-12-03.md`（scratch 存檔）。
- v6 歷史（已凍結）：[docs/v6-legacy-2026-12-04.md](docs/v6-legacy-2026-12-04.md)。
- App 整合：`docs/voxsumdroid-integration.md`（maintainer 維護；Prime8 brief 待補）。
