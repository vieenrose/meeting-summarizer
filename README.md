# Meeting Summarizer — v8（Prime8）

> **方向（2026-12-04，owner 決策）：v6（Prime6-3.5GB / Prime6-2GB）全部暫停，全力投入 v8。**
> 新一代摘要器 **v8 / Prime8**：單一共用 `Bolt-E4B` `.litertlm`，32k 上下文三模式——
> `SUMMARY_BRIEF_500`（≤500 字執行摘要＋Audio-Map）、`TITLE`（全場標題）、
> `RAG_QA`（會議資料集問答，校準棄答、零 `##` 污染）——執行於手機 LiteRT
>（`libLiteRt.so`＋分叉 `mfa::Engine`＋per-token INT8 KV）。排程見 `v8_Master_Plan_v1.4`
>（Fast-Track D1–D6、`Bolt-E4B` 唯一、零 `agy` Gemini Task）。v6 歷史已凍結搬至
> [docs/v6-legacy-2026-12-04.md](docs/v6-legacy-2026-12-04.md)，不再更新。

## 狀態（Day 4c，2026-12-04）

- **BF16 合併勝出者 `a0.50`：** BRIEF **0.75**（500 字上限，`le_500c 0.8125`）、
  `TITLE` **1.00**、RAG 0.9042、Check B-11 **7/7（100%）**、B-20 12/14；
  `a0.75` 緊追（BRIEF 0.625），`a1.00` 較弱（BRIEF 0.5625、1 處時間洩漏）。
  基底已乾淨量化（`v8_d4c_base.wover.safetensors`，K=31,735，0 NaN/Inf）。
- **QAT-KD 完成：** `stage4c_qat_kd.py` 跑完 80 步（驗證 KL 0.086 → **0.076**），
  `v8_d4c_qat.wover.safetensors`＋`.tflite.ids` 匯出落地；真機 `.tflite` Phase-3 評估
 （`:8842` 上 `eval_v8_tflite.py`）進行中。匯出後兩顆 GPU 皆閒置。
- **已知缺口（尚未可出貨）：** Day 3b `RAG_QA 0.5149` 未達門檻（引用 ≥85%／棄答 F1 ≥0.85）；
  Day-5 封測 `data/v8test/`（45 場 × 4 種子＋150 題 `RAG_QA`）＋盲測人評
 （Ŵ ≥ 72%、LCB₉₅ ≥ 62%、E_sev/段 ≤ 0.25、`TITLE` ≥ 4.3/5.0）皆未執行——達標前不宣稱可出貨。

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

## 連結

- 主計畫：`v8_Master_Plan_v1.4_FastTrack_Bolt4GB_MultiFunc_2026-12-03.md`（scratch 存檔）。
- v6 歷史（已凍結）：[docs/v6-legacy-2026-12-04.md](docs/v6-legacy-2026-12-04.md)。
- App 整合：`docs/voxsumdroid-integration.md`（maintainer 維護；Prime8 brief 待補）。
