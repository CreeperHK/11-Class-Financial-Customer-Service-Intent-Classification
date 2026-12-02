# Transformers + PyTorch 意圖分類評估報告

- 模型：`qwen3.5-2b-merged`
- 模型路徑：`/content/dsai4207_intent/outputs/qwen3.5-2b-merged`
- 模型類別：`Qwen3_5ForConditionalGeneration`
- 執行裝置：`cuda:0`（bfloat16）
- run 標籤：`quick-ft-2B`
- 提示模式：`chat`（thinking = `off`）
- 資料集：`/content/dsai4207_intent/data/EVAL_DATASET_ADDON.jsonl`
- 資料集代號：`EVAL_DATASET_ADDON`
- 測試筆數：**40**
- 成功推論：**40**
- 失敗推論：**0**
- 準確率（修復指標，主要）：**100.00%**（40/40）
- 嚴格命中率（完全不修復）：**67.50%**（27/40）
- 其中有 **13** 筆是靠模板畸形修復才命中的
- 只看成功推論的準確率：**100.00%**
- 非標籤輸出（BACKGROUND）：**0（0.00%）**
- 被 max_new_tokens 截斷的輸出：**0**

## 延遲與吞吐量

| 指標 | 值 |
|---|---:|
| 每筆平均（含批次攤提） | 48.2 ms |
| p50 | 38.5 ms |
| p90 | 87.3 ms |
| p95 | 87.3 ms |
| p99 | 87.3 ms |
| 最快 / 最慢 | 38.5 / 87.3 ms |
| 生成 token 數 | 323 |
| 生成吞吐量 | 166.7 token/s（批次 32） |
| 總執行時間 | 1.94s |
| 暖機 | 1 次（1.27s，不計入統計） |
| 峰值 VRAM | 5.56 GB |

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
| `CARD_LOST` | 4 | 4 | 100.00% | 4 | 100.00% |
| `FRAUD_ALERT` | 6 | 6 | 100.00% | 6 | 100.00% |
| `BILL_DISPUTE` | 3 | 3 | 100.00% | 2 | 66.67% |
| `PAYMENT_ISSUE` | 3 | 3 | 100.00% | 0 | 0.00% |
| `ACCOUNT_ACCESS` | 2 | 2 | 100.00% | 0 | 0.00% |
| `BALANCE_INQUIRY` | 6 | 6 | 100.00% | 6 | 100.00% |
| `LOAN_INQUIRY` | 5 | 5 | 100.00% | 5 | 100.00% |
| `PRODUCT_INFO` | 4 | 4 | 100.00% | 0 | 0.00% |
| `ACCOUNT_CLOSURE` | 3 | 3 | 100.00% | 3 | 100.00% |
| `COMPLAINT_SERVICE` | 4 | 4 | 100.00% | 1 | 25.00% |
| `OTHERS` | 0 | 0 | 0.00% | 0 | 0.00% |

## 預測分布

| 預測 | 次數 | 占比 |
|---|---:|---:|
| `CARD_LOST` | 4 | 10.00% |
| `FRAUD_ALERT` | 6 | 15.00% |
| `BILL_DISPUTE` | 3 | 7.50% |
| `PAYMENT_ISSUE` | 3 | 7.50% |
| `ACCOUNT_ACCESS` | 2 | 5.00% |
| `BALANCE_INQUIRY` | 6 | 15.00% |
| `LOAN_INQUIRY` | 5 | 12.50% |
| `PRODUCT_INFO` | 4 | 10.00% |
| `ACCOUNT_CLOSURE` | 3 | 7.50% |
| `COMPLAINT_SERVICE` | 4 | 10.00% |
| `OTHERS` | 0 | 0.00% |
| `BACKGROUND` | 0 | 0.00% |

## 錯誤 / 非標準輸出（0 筆）

| # | 期望 | 預測 | 模型原始輸出 | 使用者輸入 |
|---:|---|---|---|---|
