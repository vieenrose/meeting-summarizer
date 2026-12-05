# Meeting Summarizer — v8（Prime8）

> **方向（2026-12-05，owner 決策）：Prime6（Prime6-3.5GB / Prime6-2GB）是過渡模型：覆蓋率較高、摘要比所有舊模型更易讀，雖未完全解決摘要品質問題（[Prime Minutes #10](https://github.com/vieenrose/PrimeMinutes/issues/10)），仍隨 Prime Minutes 下一版出貨並取代所有舊摘要模型；英文與簡體中文為已知限制（[#11](https://github.com/vieenrose/PrimeMinutes/issues/11)）。v8（Prime8）持續改進至達到出貨門檻，於再下一版出貨。**
> 新一代摘要器 **v8 / Prime8**：單一共用 `Bolt-E4B` `.litertlm`，32k 上下文三模式——
> `SUMMARY_BRIEF_500`（≤500 字執行摘要＋Audio-Map）、`TITLE`（全場標題）、
> `RAG_QA`（會議資料集問答，校準棄答、零 `##` 污染）——執行於手機 LiteRT
>（`libLiteRt.so`＋分叉 `mfa::Engine`＋per-token INT8 KV）。排程見 `v8_Master_Plan_v1.4`
>（Fast-Track D1–D6、`Bolt-E4B` 唯一、零 `agy` Gemini Task）。v6 的實驗歷史與比較範例在
> [docs/v6-legacy-2026-12-04.md](docs/v6-legacy-2026-12-04.md)；Prime6 的整合文件見 [docs/voxsumdroid-integration.md](docs/voxsumdroid-integration.md)（§12、§13）。

## 狀態（Day 4c Phase-3，2026-12-04）

- **真機 `.tflite` 出口評估（dev N=16，`:8842`，5,552 秒）：**
  Brief 合規 **0.75**（le_500c 1.00，均值 366.8 字，0 偽标筆）、
  `TITLE` 有效 **1.00**（漏水 0）、RAG 可答引用 1.00、拒答零引用 1.00，
  但均分 **0.7167**、通過率 0.625。主機速度 OK
  （預填 93.75 tok/s，解碼 3.83 tok/s）。
  完整報告：`reports/v8_day4c_phase3_20261204.md`、原始 JSON 在 `~/.cache/v8_day4c/`。
- **已知缺口（尚不可出貨）：** RAG 均分 **0.72 < 0.85 門檻**
  （Day-3b 0.5149 已收窄但未達標）；封測 `data/v8test/` 與 Day-5 盲測人評
  （Whatt >= 72%、LCB95 >= 62%、E_sev/段 <= 0.25、TITLE >= 4.3/5.0）與 A53 浸泡皆待執行。
- **下一步（fast-track D4->D5）：** 封存 `data/v8test/` -> A53 浸泡
  （摘要 <= 28 秒、標題 < 5 秒、RSS <= 3.418 GB）-> 盲測人評 A/B ->
  若封測 RAG 仍 < 0.85 則 RAG 側 Dr. GRPO -> Stage-4B 精簏 `<= 2.50 bpw`
  （`~1.98 GB`、`qdu8`+HR+OCTAV+RCO、全局 donor k/v 用 `QC8W`）。

## 產品合約（三模式、單一共用 `.litertlm`、後綴熱 KV）

`[共用逐字稿 0..N]` 只預填一次，再依後綴範圍順序解碼，零額外記憶體：

| # | 模式 | 提示詞順序 | 輸出合約 |
|---|---|---|---|
| 1 | `TITLE`（先行，≤35 toks、<5 秒） | `[逐字稿]`＋標題後綴 | 單行、≤20 中文字／≤10 英文詞，0 `##`、0 時間碼；隨後 `kv_pos → N` 回捲 |
| 2 | `SUMMARY_BRIEF_500` | `[逐字稿]`（超 32k 加 `L_k` 備忘）＋摘要後綴 | 1–2 個 `##`、每句 30–37 字、去引用後 ≤500 字、≤6 個 `[mm:ss]`（間隔 ≥60 秒） |
| 3 | `RAG_QA` | `[Query]`＋倒 U 形片段 `[R1,R3,…,R4,R2]`（K ≤ 8、≤14k toks、`[M1 \| 日期 \| mm:ss]`）＋`[Query＋棄答後綴]` | 有據引用 `[M1 \| mm:ss]` 或校準棄答，0 `##` 污染 |

C++ 守衛按模式隔離：`[446, 488]` 句號 EOS 加成＋≤6 時間戳狀態機**只跑摘要模式**；
`[` 與 `|` 列為 `DRY` 斷詞符以保住引用；Python 與 C++ 兩端鎖定 `enable_thinking=false`。
超 32k 時以滾動 `L_0 → L_1 → L_2` 備忘（≤220 tok）延續上下文。

## 出貨門檻（全綠才出貨）

- **摘要：** 封測盲測 Ŵ ≥ 72% 且 LCB₉₅ ≥ 62%（對 v6/mobile-v2）、E_sev/段 ≤ 0.25、crit2 ≥ 95.4%。
- **`TITLE`：** 100% 單行 ≤20 字/10 詞、相關度 ≥ 4.3/5.0、0% 無中生有。
- **`RAG_QA`：** 引用 ≥ 85%、幻覺 ≤ 基礎 Bolt＋1 pt、棄答 F1 ≥ 0.85、0% `##` 污染。
- 教師／評審**只走 Gemini Task 網頁＋Drive**（Carbon/Neon 教、Hydrogen/Neon 判、零 `agy`）；
  RTX 5090＋DGX Spark 只在 `Dr. GRPO` 內圈當快速校準代理。

## 快速排程（D1–D6）

1. **D1：** 封存 `data/v8test/`、清除 Track-B-v2 迴圈片段、落地 C++ 熱 KV 回捲＋守衛、打包 Gemini Task。
2. **D2：** 1.5 epoch 32k 多任務 SFT（65/12/23）＋`Context-DPO`、零 LLM 哨兵檢查。
3. **D3：** 多任務 `Dr. GRPO`（80/14/6 分組、βKL 0.06 RAG／0.025 摘要）＋`SLERP` 回 DPO。
4. **D4：** `D2_S12`（~5 bpw）QAT-KD → `inject_litertlm` → 主機對齊＋A53 浸泡
  （摘要 ≤28 秒、標題 <5 秒、RSS ≤ 3.418 GB）。
5. **D5：** 封測 `v8test`＋盲測人評 A/B → **出貨 v8.0**。
6. **D6：** 解耦 ≤2.50 bpw 精簡版（`qdu8`＋HR＋RCO、全局 donor k/v 用 `QC8W`）、A53 浸泡＋封測門檻。

## 即時化路徑（Prime Minutes）

後綴熱 KV（TITLE 先解 ≤35 toks、回捲、再解 BRIEF）＋增量預填 KV 複用＋`Partial(reset)`
串流，可直接對接 Prime Minutes 串流合約（`Utterance` 增量附加／`UtteranceSnapshot`
穩定區分／`Partial`／`SummaryComplete`）與增量串流 ASR。待辦：`mfa5` 前綴複用修正
（CPU 實測皆 `reused 0`、預填 141–342 秒）＋上述 A53 浸泡，之後直播摘要才省得下轉寫等待時間。

## v6 雷達圖 2（Radar 2）：Prime Minutes 下一版出貨 `Prime6-3.5GB` 與 `Prime6-2GB`

下一個 Prime Minutes 版本以 **Prime6-3.5GB 與 Prime6-2GB** 取代所有舊摘要模型（Prime8 於再下一版）。

![Radar 2：Prime6-3.5GB、Prime6-2GB、e4b mobile ft v2](docs/img/radar2.svg)

| 模型 | 單元數 | 矛盾率 % | 每矛盾字數（↑佳） | 每千字矛盾 | 無依據 % | d3（3 集均值） |
|---|---|---|---|---|---|---|
| Prime6-3.5GB | 3016 | 7.64 | 449 | 2.23 | 0.14 | 0.6980 |
| Prime6-2GB | 未測 | 未測 | 未測 | 未測 | 未測 | 0.6145（LiteRT；crit2 53/54、crit7 54/54） |
| e4b mobile ft v2 | 3572 | 9.04 | 345 | 2.90 | 0.12 | 0.6940 |

- **定義：** 每矛盾字數 = 1000 ÷（被評審句子每千字的矛盾數，含引用字元）；以 251 則 Gemini Web Hydrogen 回覆、msdev／q12／ali20 三集均值計。
- **Prime6-2GB** 未做 Hydrogen 評審（Gemini 額度）與 A53 RAM／預填量測，故 crit 1/3/4/6 為 **未測**，雷達圖僅畫已測軸（crit 2、crit 5）。
- 完整報告：[reports/radar2_report.md](reports/radar2_report.md)；指標 JSON：`reports/v5_contr_hydroW/radar2_metrics.json`；腳本 `scripts/radar2*.py`。

### v6 for Prime Minutes — 發佈連結

- [Prime6-3.5GB（HF，`33c5483`）](https://huggingface.co/Luigi/Prime6-3.5GB-meeting-summarizer-zh-LiteRT)、[Prime6-2GB（HF，`c740721`）](https://huggingface.co/Luigi/Prime6-2GB-meeting-summarizer-zh-LiteRT)、[mfa 引擎（HF，`0218b13`；Android arm64-v8a，iOS 步驟見卡片）](https://huggingface.co/Luigi/Prime6-mfa-engine)。
- 檔案大小與 SHA-256：[reports/v6_release_manifest.md](reports/v6_release_manifest.md)；App 整合：[docs/voxsumdroid-integration.md](docs/voxsumdroid-integration.md)（§11–§13）。

## 連結

- 主計畫：`v8_Master_Plan_v1.4_FastTrack_Bolt4GB_MultiFunc_2026-12-03.md`（scratch 存檔）。
- v6 歷史（已凍結）：[docs/v6-legacy-2026-12-04.md](docs/v6-legacy-2026-12-04.md)。
- App 整合：`docs/voxsumdroid-integration.md`（maintainer 維護；Prime8 brief 待補）。
