# Transformers + PyTorch 意圖分類評估報告

- 模型：`qwen3.5-4b-merged`
- 模型路徑：`/content/dsai4207_intent/outputs/qwen3.5-4b-merged`
- 模型類別：`Qwen3_5ForConditionalGeneration`
- 執行裝置：`cuda:0`（bfloat16）
- run 標籤：`ft-4B-raw`
- 提示模式：`raw`（thinking = `default`）
- 資料集：`/content/dsai4207_intent/data/EVAL_DATASET_ADDON.jsonl`
- 資料集代號：`EVAL_DATASET_ADDON`
- 測試筆數：**1050**
- 成功推論：**1050**
- 失敗推論：**0**
- 準確率（修復指標，主要）：**99.71%**（1047/1050）
- 嚴格命中率（完全不修復）：**99.71%**（1047/1050）
- 其中有 **0** 筆是靠模板畸形修復才命中的
- 只看成功推論的準確率：**99.71%**
- 非標籤輸出（BACKGROUND）：**0（0.00%）**
- 被 max_new_tokens 截斷的輸出：**0**

## 延遲與吞吐量

| 指標 | 值 |
|---|---:|
| 每筆平均（含批次攤提） | 29.2 ms |
| p50 | 29.2 ms |
| p90 | 29.6 ms |
| p95 | 32.1 ms |
| p99 | 32.4 ms |
| 最快 / 最慢 | 28.0 / 32.4 ms |
| 生成 token 數 | 3799 |
| 生成吞吐量 | 123.8 token/s（批次 32） |
| 總執行時間 | 30.69s |
| 暖機 | 1 次（1.09s，不計入統計） |
| 峰值 VRAM | 12.10 GB |

> 評分規則：模型的最終輸出必須**完全等於** 11 個允許標籤之一。
> 任何多餘的解釋、標點、問候語都會被記為 `BACKGROUND`（錯誤）；
> 若是「乾淨但錯誤」的標籤，則記為該標籤，不算 BACKGROUND。
>
> 「修復指標」只額外接受一種形式：合法標籤後面接著 chat template 殘留的
> `</think>` 與同一個標籤的重複（這是 Qwen3.5 內建模板強制插入空思考區塊
> 造成的，不是模型亂答）。兩個數字都列出，避免誤導。

## 每類別表現

| 期望標籤 | 筆數 | 正確（修復） | 準確率 | 正確（不修復） | 嚴格命中率 |
|---|---:|---:|---:|---:|---:|
| `CARD_LOST` | 100 | 98 | 98.00% | 98 | 98.00% |
| `FRAUD_ALERT` | 100 | 100 | 100.00% | 100 | 100.00% |
| `BILL_DISPUTE` | 100 | 100 | 100.00% | 100 | 100.00% |
| `PAYMENT_ISSUE` | 100 | 99 | 99.00% | 99 | 99.00% |
| `ACCOUNT_ACCESS` | 100 | 100 | 100.00% | 100 | 100.00% |
| `BALANCE_INQUIRY` | 100 | 100 | 100.00% | 100 | 100.00% |
| `LOAN_INQUIRY` | 100 | 100 | 100.00% | 100 | 100.00% |
| `PRODUCT_INFO` | 100 | 100 | 100.00% | 100 | 100.00% |
| `ACCOUNT_CLOSURE` | 100 | 100 | 100.00% | 100 | 100.00% |
| `COMPLAINT_SERVICE` | 100 | 100 | 100.00% | 100 | 100.00% |
| `OTHERS` | 50 | 50 | 100.00% | 50 | 100.00% |

## 預測分布

| 預測 | 次數 | 占比 |
|---|---:|---:|
| `CARD_LOST` | 98 | 9.33% |
| `FRAUD_ALERT` | 100 | 9.52% |
| `BILL_DISPUTE` | 101 | 9.62% |
| `PAYMENT_ISSUE` | 99 | 9.43% |
| `ACCOUNT_ACCESS` | 101 | 9.62% |
| `BALANCE_INQUIRY` | 100 | 9.52% |
| `LOAN_INQUIRY` | 100 | 9.52% |
| `PRODUCT_INFO` | 100 | 9.52% |
| `ACCOUNT_CLOSURE` | 101 | 9.62% |
| `COMPLAINT_SERVICE` | 100 | 9.52% |
| `OTHERS` | 50 | 4.76% |
| `BACKGROUND` | 0 | 0.00% |

## 錯誤 / 非標準輸出（3 筆）

| # | 期望 | 預測 | 模型原始輸出 | 使用者輸入 |
|---:|---|---|---|---|
| 1 | `CARD_LOST` | `ACCOUNT_ACCESS` | `ACCOUNT_ACCESS` | 我確定不在身上，也不在家裡，餘額多少不重要，我要的是把卡停掉。幫我停用並補發？再麻煩您 |
| 2 | `CARD_LOST` | `ACCOUNT_CLOSURE` | `ACCOUNT_CLOSURE` | 麻煩一下，從週末開始就找不到，帳單上寫什麼我現在都不在意。可以幫我停卡嗎？謝謝 |
| 3 | `PAYMENT_ISSUE` | `BILL_DISPUTE` | `BILL_DISPUTE` | hey so My standing order got cancelled by your system without telling me. My kid is screaming in the background, ignore that. To be clear I'm not saying the figure is wrong. Can you please push it through manually? thanks |
