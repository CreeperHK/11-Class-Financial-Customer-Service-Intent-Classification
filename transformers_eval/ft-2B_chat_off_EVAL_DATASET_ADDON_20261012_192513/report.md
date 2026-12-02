# Transformers + PyTorch 意圖分類評估報告

- 模型：`qwen3.5-2b-merged`
- 模型路徑：`/content/dsai4207_intent/outputs/qwen3.5-2b-merged`
- 模型類別：`Qwen3_5ForConditionalGeneration`
- 執行裝置：`cuda:0`（bfloat16）
- run 標籤：`ft-2B`
- 提示模式：`chat`（thinking = `off`）
- 資料集：`/content/dsai4207_intent/data/EVAL_DATASET_ADDON.jsonl`
- 資料集代號：`EVAL_DATASET_ADDON`
- 測試筆數：**1050**
- 成功推論：**1050**
- 失敗推論：**0**
- 準確率（修復指標，主要）：**98.48%**（1034/1050）
- 嚴格命中率（完全不修復）：**69.52%**（730/1050）
- 其中有 **307** 筆是靠模板畸形修復才命中的
- 只看成功推論的準確率：**98.48%**
- 非標籤輸出（BACKGROUND）：**1（0.10%）**
- 被 max_new_tokens 截斷的輸出：**0**

## 延遲與吞吐量

| 指標 | 值 |
|---|---:|
| 每筆平均（含批次攤提） | 27.6 ms |
| p50 | 27.3 ms |
| p90 | 28.5 ms |
| p95 | 29.6 ms |
| p99 | 31.6 ms |
| 最快 / 最慢 | 26.6 / 31.6 ms |
| 生成 token 數 | 6708 |
| 生成吞吐量 | 230.2 token/s（批次 32） |
| 總執行時間 | 29.14s |
| 暖機 | 1 次（1.04s，不計入統計） |
| 峰值 VRAM | 5.76 GB |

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
| `CARD_LOST` | 100 | 94 | 94.00% | 94 | 94.00% |
| `FRAUD_ALERT` | 100 | 100 | 100.00% | 100 | 100.00% |
| `BILL_DISPUTE` | 100 | 100 | 100.00% | 58 | 58.00% |
| `PAYMENT_ISSUE` | 100 | 96 | 96.00% | 48 | 48.00% |
| `ACCOUNT_ACCESS` | 100 | 98 | 98.00% | 49 | 49.00% |
| `BALANCE_INQUIRY` | 100 | 99 | 99.00% | 79 | 79.00% |
| `LOAN_INQUIRY` | 100 | 100 | 100.00% | 100 | 100.00% |
| `PRODUCT_INFO` | 100 | 97 | 97.00% | 31 | 31.00% |
| `ACCOUNT_CLOSURE` | 100 | 100 | 100.00% | 73 | 73.00% |
| `COMPLAINT_SERVICE` | 100 | 100 | 100.00% | 48 | 48.00% |
| `OTHERS` | 50 | 50 | 100.00% | 50 | 100.00% |

## 預測分布

| 預測 | 次數 | 占比 |
|---|---:|---:|
| `CARD_LOST` | 94 | 8.95% |
| `FRAUD_ALERT` | 102 | 9.71% |
| `BILL_DISPUTE` | 104 | 9.90% |
| `PAYMENT_ISSUE` | 96 | 9.14% |
| `ACCOUNT_ACCESS` | 100 | 9.52% |
| `BALANCE_INQUIRY` | 99 | 9.43% |
| `LOAN_INQUIRY` | 100 | 9.52% |
| `PRODUCT_INFO` | 97 | 9.24% |
| `ACCOUNT_CLOSURE` | 104 | 9.90% |
| `COMPLAINT_SERVICE` | 100 | 9.52% |
| `OTHERS` | 53 | 5.05% |
| `BACKGROUND` | 1 | 0.10% |

## 錯誤 / 非標準輸出（16 筆）

| # | 期望 | 預測 | 模型原始輸出 | 使用者輸入 |
|---:|---|---|---|---|
| 1 | `CARD_LOST` | `ACCOUNT_CLOSURE` | `ACCOUNT_CLOSURE` | 欸不好意思應該是搭車的時候掉在車上了，上面有幾筆我看不懂的消費，但那不是重點。可以幫我停卡嗎？感謝 |
| 2 | `PAYMENT_ISSUE` | `BILL_DISPUTE` | `BILL_DISPUTE` | ok so You took the minimum payment when I set it to the full statement balance. To be clear I'm not saying the figure is wrong. Can you correct the posting and confirm the payment date? |
| 3 | `CARD_LOST` | `ACCOUNT_CLOSURE` | `ACCOUNT_CLOSURE` | 那個包包跟外套都翻過了，就是沒有，餘額多少不重要，我要的是把卡停掉。幫我停用並補發？先謝謝了 |
| 4 | `CARD_LOST` | `ACCOUNT_CLOSURE` | `ACCOUNT_CLOSURE` | 欸不好意思包包跟外套都翻過了，就是沒有，餘額多少不重要，我要的是把卡停掉。可以幫我停卡嗎？先謝謝了 |
| 5 | `ACCOUNT_ACCESS` | `FRAUD_ALERT` | `FRAUD_ALERT` | hiya I never get the one-time code on my new phone number. Nobody has broken into the account as far as I can see. Can you help me regain access today? ta |
| 6 | `CARD_LOST` | `ACCOUNT_CLOSURE` | `ACCOUNT_CLOSURE` | 我確定不在身上，也不在家裡，餘額多少不重要，我要的是把卡停掉。幫我停用並補發？再麻煩您 |
| 7 | `PRODUCT_INFO` | `OTHERS` | `OTHERS` | morning I'm trying to understand how the two-tier interest rate works on the e-saver. Also my train was delayed this morning. Everything is fine, this is only research. Could you explain how it works? any help appreciated |
| 8 | `PRODUCT_INFO` | `OTHERS` | `OTHERS` | I'm trying to understand whether the card offers a 0% period on balance transfers. Also my train was delayed this morning. There's no problem to report, I'm just weighing options. Can you send me the summary sheet? ta |
| 9 | `CARD_LOST` | `ACCOUNT_ACCESS` | `ACCOUNT_ACCESS` | 是這樣啦包包跟外套都翻過了，就是沒有，我知道有一筆還沒入帳的消費，那個先不管。幫我停用並補發？謝謝 |
| 10 | `CARD_LOST` | `ACCOUNT_ACCESS` | `ACCOUNT_ACCESS` | 你好，應該是搭車的時候掉在車上了，我知道有一筆還沒入帳的消費，那個先不管。幫我停用並補發？再麻煩您 |
| 11 | `ACCOUNT_ACCESS` | `FRAUD_ALERT` | `FRAUD_ALERT` | hey so My PIN is blocked at the ATM and I don't remember the original. Nobody has broken into the account as far as I can see. Can you help me regain access today? |
| 12 | `PAYMENT_ISSUE` | `BILL_DISPUTE` | `BILL_DISPUTE` | right so You took the minimum payment when I set it to the full statement balance. The amount itself is fine, I'm not disputing the bill. Can you correct the posting and confirm the payment date? cheers |
| 13 | `PRODUCT_INFO` | `OTHERS` | `OTHERS` | I'm trying to understand the difference between the cashback card and the travel card. Also my train was delayed this morning. No complaint and nothing to dispute -- I'm just asking. Can you send me the summary sheet? |
| 14 | `BALANCE_INQUIRY` | `BACKGROUND` | `` | hi there so I'd like the total I've spent on the card this month, please. Also my train was delayed this morning. I'm not disputing anything, this is only for my records. Send it to my email if that's quicker. |
| 15 | `PAYMENT_ISSUE` | `BILL_DISPUTE` | `BILL_DISPUTE` | hiya You took the minimum payment when I set it to the full statement balance. Nobody is arguing about the number, I just need it paid. Can you please push it through manually? thanks |
| 16 | `PAYMENT_ISSUE` | `BILL_DISPUTE` | `BILL_DISPUTE` | You took the minimum payment when I set it to the full statement balance. We're mid-renovation so I'm on my mobile data. Nobody is arguing about the number, I just need it paid. Can you correct the posting and confirm the payment date? |
