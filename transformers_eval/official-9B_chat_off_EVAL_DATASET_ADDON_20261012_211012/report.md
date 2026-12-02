# Transformers + PyTorch 意圖分類評估報告

- 模型：`Qwen3.5-9B`
- 模型路徑：`Qwen/Qwen3.5-9B`
- 模型類別：`Qwen3_5ForConditionalGeneration`
- 執行裝置：`cuda:0`（bfloat16）
- run 標籤：`official-9B`
- 提示模式：`chat`（thinking = `off`）
- 資料集：`/content/dsai4207_intent/data/EVAL_DATASET_ADDON.jsonl`
- 資料集代號：`EVAL_DATASET_ADDON`
- 測試筆數：**1050**
- 成功推論：**1050**
- 失敗推論：**0**
- 準確率（修復指標，主要）：**96.48%**（1013/1050）
- 嚴格命中率（完全不修復）：**96.48%**（1013/1050）
- 其中有 **0** 筆是靠模板畸形修復才命中的
- 只看成功推論的準確率：**96.48%**
- 非標籤輸出（BACKGROUND）：**0（0.00%）**
- 被 max_new_tokens 截斷的輸出：**0**

## 延遲與吞吐量

| 指標 | 值 |
|---|---:|
| 每筆平均（含批次攤提） | 38.9 ms |
| p50 | 38.3 ms |
| p90 | 42.0 ms |
| p95 | 42.1 ms |
| p99 | 42.2 ms |
| 最快 / 最慢 | 36.9 / 42.2 ms |
| 生成 token 數 | 3779 |
| 生成吞吐量 | 92.2 token/s（批次 32） |
| 總執行時間 | 40.98s |
| 暖機 | 1 次（1.21s，不計入統計） |
| 峰值 VRAM | 21.26 GB |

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
| `CARD_LOST` | 100 | 95 | 95.00% | 95 | 95.00% |
| `FRAUD_ALERT` | 100 | 90 | 90.00% | 90 | 90.00% |
| `BILL_DISPUTE` | 100 | 100 | 100.00% | 100 | 100.00% |
| `PAYMENT_ISSUE` | 100 | 99 | 99.00% | 99 | 99.00% |
| `ACCOUNT_ACCESS` | 100 | 95 | 95.00% | 95 | 95.00% |
| `BALANCE_INQUIRY` | 100 | 99 | 99.00% | 99 | 99.00% |
| `LOAN_INQUIRY` | 100 | 91 | 91.00% | 91 | 91.00% |
| `PRODUCT_INFO` | 100 | 100 | 100.00% | 100 | 100.00% |
| `ACCOUNT_CLOSURE` | 100 | 100 | 100.00% | 100 | 100.00% |
| `COMPLAINT_SERVICE` | 100 | 100 | 100.00% | 100 | 100.00% |
| `OTHERS` | 50 | 44 | 88.00% | 44 | 88.00% |

## 預測分布

| 預測 | 次數 | 占比 |
|---|---:|---:|
| `CARD_LOST` | 100 | 9.52% |
| `FRAUD_ALERT` | 95 | 9.05% |
| `BILL_DISPUTE` | 110 | 10.48% |
| `PAYMENT_ISSUE` | 100 | 9.52% |
| `ACCOUNT_ACCESS` | 96 | 9.14% |
| `BALANCE_INQUIRY` | 100 | 9.52% |
| `LOAN_INQUIRY` | 91 | 8.67% |
| `PRODUCT_INFO` | 110 | 10.48% |
| `ACCOUNT_CLOSURE` | 103 | 9.81% |
| `COMPLAINT_SERVICE` | 100 | 9.52% |
| `OTHERS` | 45 | 4.29% |
| `BACKGROUND` | 0 | 0.00% |

## 錯誤 / 非標準輸出（37 筆）

| # | 期望 | 預測 | 模型原始輸出 | 使用者輸入 |
|---:|---|---|---|---|
| 1 | `CARD_LOST` | `FRAUD_ALERT` | `FRAUD_ALERT` | 從週末開始就找不到，上面有幾筆我看不懂的消費，但那不是重點。請把這張卡鎖起來？感謝 |
| 2 | `OTHERS` | `ACCOUNT_CLOSURE` | `ACCOUNT_CLOSURE` | Please close my gym account, not a bank one. Sorry, I'm typing this on a cracked phone screen. Nothing to do with my bank, sorry. Can you tell me? cheers |
| 3 | `PAYMENT_ISSUE` | `OTHERS` | `OTHERS` | hi there so My standing order got cancelled by your system without telling me. I accept what I owe, this is purely about the mechanics. Can you sort the schedule out for me? tbh i'm a bit lost. |
| 4 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 我想了解房貸的利率跟年限，我還沒申請，只是在比較。可以給我看試算表嗎？ |
| 5 | `CARD_LOST` | `FRAUD_ALERT` | `FRAUD_ALERT` | 那個從週末開始就找不到，帳單上寫什麼我現在都不在意。請把這張卡鎖起來？ |
| 6 | `OTHERS` | `ACCOUNT_CLOSURE` | `ACCOUNT_CLOSURE` | hi um Please close my gym account, not a bank one. Nothing to do with my bank, sorry. Any ideas? cheers |
| 7 | `FRAUD_ALERT` | `BILL_DISPUTE` | `BILL_DISPUTE` | There's three separate ATM withdrawals in Manila on the same day, and the card is physically here with me, I promise. I'm doing this while cooking dinner, so bear with me. Please raise a dispute on those transactions and lock the account down. can you sort this pls. |
| 8 | `BALANCE_INQUIRY` | `PAYMENT_ISSUE` | `PAYMENT_ISSUE` | morning I'd like whether a specific payment has already cleared, please. No complaint, just reading it off. Can you read it out or send it across? |
| 9 | `FRAUD_ALERT` | `BILL_DISPUTE` | `BILL_DISPUTE` | There's a GBP 640 charge at an electronics shop in Warsaw I have never visited, and nothing has gone missing, the card is in my purse. My kid is screaming in the background, ignore that. Please raise a dispute on those transactions and lock the account down. cheers |
| 10 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 那個我在評估一筆五十萬的信用貸款，我還沒申請，只是在比較。可以給我看試算表嗎？ |
| 11 | `CARD_LOST` | `FRAUD_ALERT` | `FRAUD_ALERT` | 那個沿路回去找也都沒看到，帳單上寫什麼我現在都不在意。請把這張卡鎖起來？ |
| 12 | `FRAUD_ALERT` | `BILL_DISPUTE` | `BILL_DISPUTE` | so um There's a USD 970 purchase on a gambling site I don't use, and I've never lost or misplaced this card. My kid is screaming in the background, ignore that. Sorry, let me correct myself. Please raise a dispute on those transactions and lock the account down. pls help |
| 13 | `OTHERS` | `PRODUCT_INFO` | `PRODUCT_INFO` | 我想問「利息」這兩個字的唸法，不是要辦銀行的業務，麻煩跟我說一下，謝謝。 |
| 14 | `FRAUD_ALERT` | `BILL_DISPUTE` | `BILL_DISPUTE` | 你好，有一筆我沒辦過的訂閱扣款，卡在我皮夾裡，沒有被人拿走，麻煩把帳戶凍結並列為爭議款。先謝謝了 |
| 15 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 你好，我想了解房貸的利率跟年限，我還沒申請，只是在比較。可以給我看試算表嗎？ |
| 16 | `ACCOUNT_ACCESS` | `CARD_LOST` | `CARD_LOST` | 想問一下，卡片晶片壞了，刷卡都讀不到，沒有被盜用，也沒有要結案，我只是想恢復使用。麻煩幫我重設密碼。 |
| 17 | `ACCOUNT_ACCESS` | `CARD_LOST` | `CARD_LOST` | 那個卡片晶片壞了，刷卡都讀不到，沒有被盜用，也沒有要結案，我只是想恢復使用。幫我更新一下資料。 |
| 18 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 欸不好意思我想了解房貸的利率跟年限，我還沒申請，只是在比較。麻煩提供還款明細，謝謝。 |
| 19 | `ACCOUNT_ACCESS` | `CARD_LOST` | `CARD_LOST` | The chip on the card has stopped reading in every terminal. Sorry, I'm typing this on a cracked phone screen. Nothing has been stolen and no transaction is unauthorised. Can you unlock it and let me set a new one? tbh i'm a bit lost. |
| 20 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 欸不好意思我想了解房貸的利率跟年限，我還沒申請，只是在比較。請問這樣每個月要繳多少？ |
| 21 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 你好，我在評估一筆五十萬的信用貸款，我還沒申請，只是在比較。可以給我看試算表嗎？ |
| 22 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 那個我想了解房貸的利率跟年限，我還沒申請，只是在比較。請問這樣每個月要繳多少？ |
| 23 | `OTHERS` | `ACCOUNT_CLOSURE` | `ACCOUNT_CLOSURE` | 欸不好意思我要停掉健身房會員，不是停卡，不是要辦銀行的業務，抱歉我一邊上班一邊打字。麻煩跟我說一下，謝謝。 |
| 24 | `ACCOUNT_ACCESS` | `CARD_LOST` | `CARD_LOST` | 卡片晶片壞了，刷卡都讀不到，沒有被盜用，也沒有要結案，我只是想恢復使用。請協助我恢復使用。 |
| 25 | `FRAUD_ALERT` | `BILL_DISPUTE` | `BILL_DISPUTE` | morning There's three separate ATM withdrawals in Manila on the same day, and the card is physically here with me, I promise. Please raise a dispute on those transactions and lock the account down. thanks |
| 26 | `FRAUD_ALERT` | `BILL_DISPUTE` | `BILL_DISPUTE` | ok so There's a EUR 2100 transfer out of the account at 3am, and the card is physically here with me, I promise. I'm writing this from the airport queue. Please raise a dispute on those transactions and lock the account down. |
| 27 | `FRAUD_ALERT` | `BILL_DISPUTE` | `BILL_DISPUTE` | right so There's a EUR 2100 transfer out of the account at 3am, and my card has not left my wallet -- it's in my hand as I type. I'm writing this from the airport queue. Please raise a dispute on those transactions and lock the account down. cheers |
| 28 | `CARD_LOST` | `FRAUD_ALERT` | `FRAUD_ALERT` | 應該是搭車的時候掉在車上了，帳單上寫什麼我現在都不在意。請把這張卡鎖起來？拜託幫我處理一下 |
| 29 | `ACCOUNT_ACCESS` | `CARD_LOST` | `CARD_LOST` | 想問一下，卡片晶片壞了，刷卡都讀不到，沒有被盜用，也沒有要結案，我只是想恢復使用。幫我更新一下資料。 |
| 30 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 你好，我想了解房貸的利率跟年限，我還沒申請，只是在比較。請問這樣每個月要繳多少？ |
| 31 | `OTHERS` | `ACCOUNT_ACCESS` | `ACCOUNT_ACCESS` | 欸不好意思我的遊戲帳號被鎖了，不是銀行的帳戶，不是要辦銀行的業務，一邊煮飯一邊打字，請見諒。麻煩跟我說一下，謝謝。 |
| 32 | `FRAUD_ALERT` | `BILL_DISPUTE` | `BILL_DISPUTE` | hi um There's a GBP 1250 airline booking made with my card details, and I still have the physical card and I've never lost it. I'm at work so I might go quiet for a bit. Please raise a dispute on those transactions and lock the account down. |
| 33 | `FRAUD_ALERT` | `BILL_DISPUTE` | `BILL_DISPUTE` | There's three separate ATM withdrawals in Manila on the same day, and the card is physically here with me, I promise. I'm on holiday so the time difference is confusing. Please raise a dispute on those transactions and lock the account down. thanks |
| 34 | `OTHERS` | `BALANCE_INQUIRY` | `BALANCE_INQUIRY` | 想問一下，我想查一下「餘額」這兩個字是什麼意思，這跟銀行完全沒關係，可以幫我解答嗎？ |
| 35 | `CARD_LOST` | `FRAUD_ALERT` | `FRAUD_ALERT` | ㄟ從週末開始就找不到，上面有幾筆我看不懂的消費，但那不是重點。請把這張卡鎖起來？謝謝 |
| 36 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 我想了解房貸的利率跟年限，我還沒申請，只是在比較。麻煩提供還款明細，謝謝。 |
| 37 | `FRAUD_ALERT` | `BILL_DISPUTE` | `BILL_DISPUTE` | 我的卡片沒有遺失，是被人盜用了。 抱歉打錯字，鍵盤怪怪的。. There's seven small card payments of GBP 4.99 each within two minutes, and the card is right in front of me on the desk. To be clear, ignore that first part. Please raise a dispute on those transactions and lock the account down. |
