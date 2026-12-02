# Transformers + PyTorch 意圖分類評估報告

- 模型：`Qwen3.5-4B-Base`
- 模型路徑：`Qwen/Qwen3.5-4B-Base`
- 模型類別：`Qwen3_5ForConditionalGeneration`
- 執行裝置：`cuda:0`（bfloat16）
- run 標籤：`official-4B`
- 提示模式：`chat`（thinking = `off`）
- 資料集：`/content/dsai4207_intent/data/EVAL_DATASET_ADDON.jsonl`
- 資料集代號：`EVAL_DATASET_ADDON`
- 測試筆數：**1050**
- 成功推論：**1050**
- 失敗推論：**0**
- 準確率（修復指標，主要）：**86.57%**（909/1050）
- 嚴格命中率（完全不修復）：**86.57%**（909/1050）
- 其中有 **0** 筆是靠模板畸形修復才命中的
- 只看成功推論的準確率：**86.57%**
- 非標籤輸出（BACKGROUND）：**0（0.00%）**
- 被 max_new_tokens 截斷的輸出：**0**

## 延遲與吞吐量

| 指標 | 值 |
|---|---:|
| 每筆平均（含批次攤提） | 33.6 ms |
| p50 | 33.3 ms |
| p90 | 36.2 ms |
| p95 | 36.4 ms |
| p99 | 36.7 ms |
| 最快 / 最慢 | 32.0 / 36.7 ms |
| 生成 token 數 | 3543 |
| 生成吞吐量 | 100.0 token/s（批次 32） |
| 總執行時間 | 35.43s |
| 暖機 | 1 次（1.16s，不計入統計） |
| 峰值 VRAM | 12.11 GB |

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
| `FRAUD_ALERT` | 100 | 95 | 95.00% | 95 | 95.00% |
| `BILL_DISPUTE` | 100 | 100 | 100.00% | 100 | 100.00% |
| `PAYMENT_ISSUE` | 100 | 98 | 98.00% | 98 | 98.00% |
| `ACCOUNT_ACCESS` | 100 | 72 | 72.00% | 72 | 72.00% |
| `BALANCE_INQUIRY` | 100 | 100 | 100.00% | 100 | 100.00% |
| `LOAN_INQUIRY` | 100 | 6 | 6.00% | 6 | 6.00% |
| `PRODUCT_INFO` | 100 | 96 | 96.00% | 96 | 96.00% |
| `ACCOUNT_CLOSURE` | 100 | 100 | 100.00% | 100 | 100.00% |
| `COMPLAINT_SERVICE` | 100 | 99 | 99.00% | 99 | 99.00% |
| `OTHERS` | 50 | 45 | 90.00% | 45 | 90.00% |

## 預測分布

| 預測 | 次數 | 占比 |
|---|---:|---:|
| `CARD_LOST` | 124 | 11.81% |
| `FRAUD_ALERT` | 97 | 9.24% |
| `BILL_DISPUTE` | 103 | 9.81% |
| `PAYMENT_ISSUE` | 98 | 9.33% |
| `ACCOUNT_ACCESS` | 73 | 6.95% |
| `BALANCE_INQUIRY` | 101 | 9.62% |
| `LOAN_INQUIRY` | 6 | 0.57% |
| `PRODUCT_INFO` | 190 | 18.10% |
| `ACCOUNT_CLOSURE` | 104 | 9.90% |
| `COMPLAINT_SERVICE` | 99 | 9.43% |
| `OTHERS` | 55 | 5.24% |
| `BACKGROUND` | 0 | 0.00% |

## 錯誤 / 非標準輸出（141 筆）

| # | 期望 | 預測 | 模型原始輸出 | 使用者輸入 |
|---:|---|---|---|---|
| 1 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | so um I'm weighing up a small GBP 3000 loan for a boiler replacement and want to know the rate and terms you offer on borrowing. Specifically the cheapest rate you offer and whether there's a fee for paying early. Just scoping it out before I commit to anything. Could you send me a repayment schedule? |
| 2 | `CARD_LOST` | `FRAUD_ALERT` | `FRAUD_ALERT` | 從週末開始就找不到，上面有幾筆我看不懂的消費，但那不是重點。請把這張卡鎖起來？感謝 |
| 3 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | I'm weighing up a GBP 18000 personal loan over four years and want to know the costs and terms that apply to a loan like this. My sister said I should just ask you directly. Specifically rates, monthly repayment and whether early settlement costs anything. I haven't applied anywhere, I'm comparing first. What would the total interest come to? pls help |
| 4 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hello, quick one I'm weighing up a GBP 18000 personal loan over four years and want to know the rates and fees that come with a loan from you. Specifically rates, monthly repayment and whether early settlement costs anything. This is early research, I'm not applying yet. What would the total interest come to? hope that makes sense. |
| 5 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | I'm weighing up roughly GBP 40000 for a business expansion and want to know the rate and terms you offer on borrowing. 我還沒申請，只是想先了解。. Specifically the paperwork you need from a sole trader and the maximum term. Just scoping it out before I commit to anything. Can you give me an illustration? ta |
| 6 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hello, quick one I'm weighing up a mortgage of GBP 240000 over 25 years and want to know the rates and fees that come with a loan from you. Specifically the rate, arrangement fee and how long the offer stays valid. This is early research, I'm not applying yet. Can you give me an illustration? thanks |
| 7 | `ACCOUNT_ACCESS` | `CARD_LOST` | `CARD_LOST` | 麻煩一下，我搬家了要改地址，沒有被盜用，也沒有要結案，我只是想恢復使用。請協助我恢復使用。 |
| 8 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | ok so I'm weighing up a mortgage port to a bigger house and want to know the rate and terms you offer on borrowing. Specifically whether I can move the existing rate and what the extra lending costs. Just scoping it out before I commit to anything. What would that cost me per month? any help appreciated |
| 9 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hiya I'm weighing up a small GBP 3000 loan for a boiler replacement and want to know the rate and terms you offer on borrowing. Sorry, I'm typing this on a cracked phone screen. Specifically the cheapest rate you offer and whether there's a fee for paying early. I haven't applied anywhere, I'm comparing first. What would the total interest come to? |
| 10 | `PRODUCT_INFO` | `OTHERS` | `OTHERS` | hi there so I'm trying to understand whether that account can be opened by a non-resident. Everything is fine, this is only research. Can you send me the summary sheet? |
| 11 | `OTHERS` | `ACCOUNT_CLOSURE` | `ACCOUNT_CLOSURE` | Please close my gym account, not a bank one. Sorry, I'm typing this on a cracked phone screen. Nothing to do with my bank, sorry. Can you tell me? cheers |
| 12 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 想問一下，我想問創業貸款的條件，我還沒申請，只是在比較。請問這樣每個月要繳多少？ |
| 13 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 我想問創業貸款的條件，我還沒申請，只是在比較。請問這樣每個月要繳多少？ |
| 14 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | so um I'm weighing up a GBP 9000 car loan to buy a used car and want to know the rate and terms you offer on borrowing. I'm at work so I might go quiet for a bit. Specifically whether the rate depends on the age of the car and the deposit. I haven't applied anywhere, I'm comparing first. Could you send me a repayment schedule? cheers |
| 15 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | morning I'm weighing up a small GBP 3000 loan for a boiler replacement and want to know the rate and terms you offer on borrowing. Specifically the cheapest rate you offer and whether there's a fee for paying early. This is early research, I'm not applying yet. What would that cost me per month? pls help |
| 16 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | I'm weighing up a mortgage port to a bigger house and want to know the rates and conditions for that kind of lending. Also my train was delayed this morning. Specifically whether I can move the existing rate and what the extra lending costs. This is early research, I'm not applying yet. Could you send me a repayment schedule? any help appreciated |
| 17 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hi there so I'm weighing up a mortgage of GBP 240000 over 25 years and want to know the rate and terms you offer on borrowing. Specifically the rate, arrangement fee and how long the offer stays valid. This is early research, I'm not applying yet. Could you send me a repayment schedule? |
| 18 | `PRODUCT_INFO` | `OTHERS` | `OTHERS` | I'm trying to understand whether that account can be opened by a non-resident. Everything is fine, this is only research. How do the two compare in practice? hope that makes sense. |
| 19 | `PAYMENT_ISSUE` | `ACCOUNT_ACCESS` | `ACCOUNT_ACCESS` | hi there so My standing order got cancelled by your system without telling me. I accept what I owe, this is purely about the mechanics. Can you sort the schedule out for me? tbh i'm a bit lost. |
| 20 | `PAYMENT_ISSUE` | `OTHERS` | `OTHERS` | I need to move my due date from the 28th to the 3rd. Sorry, I'm typing this on a cracked phone screen. To be clear I'm not saying the figure is wrong. Can you please push it through manually? any help appreciated |
| 21 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 我想了解房貸的利率跟年限，我還沒申請，只是在比較。可以給我看試算表嗎？ |
| 22 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hey so I'm weighing up a mortgage of GBP 240000 over 25 years and want to know the rates and fees that come with a loan from you. I'm also moving house next month, which is chaos. Specifically the rate, arrangement fee and how long the offer stays valid. Just scoping it out before I commit to anything. What would the total interest come to? hope that makes sense. |
| 23 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 想問一下，我在評估一筆五十萬的信用貸款，我還沒申請，只是在比較。請問這樣每個月要繳多少？ |
| 24 | `FRAUD_ALERT` | `BILL_DISPUTE` | `BILL_DISPUTE` | 有一筆我沒辦過的訂閱扣款，卡就在我手上，沒有不見，麻煩把帳戶凍結並列為爭議款。 |
| 25 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hello, quick one I'm weighing up a GBP 18000 personal loan over four years and want to know the rates and conditions for that kind of lending. I'm doing this while cooking dinner, so bear with me. Specifically rates, monthly repayment and whether early settlement costs anything. I'm only planning at this stage, nothing is agreed. Could you send me a repayment schedule? thanks |
| 26 | `ACCOUNT_ACCESS` | `CARD_LOST` | `CARD_LOST` | so um I want to add a travel notice for Japan next month. Nobody has broken into the account as far as I can see. Can you update the details and let me back in? pls help |
| 27 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 那個我想問創業貸款的條件，我還沒申請，只是在比較。麻煩提供還款明細，謝謝。 |
| 28 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 我在考慮車貸，我還沒申請，只是在比較。請問這樣每個月要繳多少？ |
| 29 | `ACCOUNT_ACCESS` | `CARD_LOST` | `CARD_LOST` | 是這樣啦我在 ATM 密碼被鎖卡了，沒有被盜用，也沒有要結案，我只是想恢復使用。請幫我解鎖讓我登入。 |
| 30 | `OTHERS` | `ACCOUNT_CLOSURE` | `ACCOUNT_CLOSURE` | hi um Please close my gym account, not a bank one. Nothing to do with my bank, sorry. Any ideas? cheers |
| 31 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hey so I'm weighing up a mortgage of GBP 240000 over 25 years and want to know the rates and fees that come with a loan from you. Specifically the rate, arrangement fee and how long the offer stays valid. I haven't applied anywhere, I'm comparing first. What would the total interest come to? can you sort this pls. |
| 32 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | right so I'm weighing up a small GBP 3000 loan for a boiler replacement and want to know the rates and conditions for that kind of lending. I'm also moving house next month, which is chaos. Specifically the cheapest rate you offer and whether there's a fee for paying early. I'm only planning at this stage, nothing is agreed. Could you send me a repayment schedule? tbh i'm a bit lost. |
| 33 | `ACCOUNT_ACCESS` | `CARD_LOST` | `CARD_LOST` | 是這樣啦我在 ATM 密碼被鎖卡了，沒有被盜用，也沒有要結案，我只是想恢復使用。幫我更新一下資料。 |
| 34 | `ACCOUNT_ACCESS` | `CARD_LOST` | `CARD_LOST` | right so My PIN is blocked at the ATM and I don't remember the original. I'm cancelling the account with nobody, I just need access again. Can you unlock it and let me set a new one? thanks |
| 35 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hey so I'm weighing up a mortgage of GBP 240000 over 25 years and want to know the rates and fees that come with a loan from you. My sister said I should just ask you directly. Specifically the rate, arrangement fee and how long the offer stays valid. Just scoping it out before I commit to anything. What would the total interest come to? can you sort this pls. |
| 36 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hi there so I'm weighing up a mortgage port to a bigger house and want to know the rates and fees that come with a loan from you. Sorry, this is the third time I'm writing this out. Specifically whether I can move the existing rate and what the extra lending costs. Just scoping it out before I commit to anything. What would the total interest come to? can you sort this pls. |
| 37 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hello, quick one I'm weighing up a mortgage port to a bigger house and want to know the rate and terms you offer on borrowing. I'm also moving house next month, which is chaos. Specifically whether I can move the existing rate and what the extra lending costs. This is early research, I'm not applying yet. Can you give me an illustration? cheers |
| 38 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | I'm weighing up roughly GBP 40000 for a business expansion and want to know the costs and terms that apply to a loan like this. We're mid-renovation so I'm on my mobile data. Specifically the paperwork you need from a sole trader and the maximum term. I'm only planning at this stage, nothing is agreed. What would the total interest come to? |
| 39 | `PRODUCT_INFO` | `OTHERS` | `OTHERS` | morning I'm trying to understand whether that account can be opened by a non-resident. I'm also moving house next month, which is chaos. No complaint and nothing to dispute -- I'm just asking. How do the two compare in practice? |
| 40 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | ok so I'm weighing up roughly GBP 40000 for a business expansion and want to know the rates and conditions for that kind of lending. Specifically the paperwork you need from a sole trader and the maximum term. I haven't applied anywhere, I'm comparing first. What would that cost me per month? thanks |
| 41 | `ACCOUNT_ACCESS` | `CARD_LOST` | `CARD_LOST` | hi there so My PIN is blocked at the ATM and I don't remember the original. Sorry, I'm typing this on a cracked phone screen. I want to stay with you, this is purely about getting back in. Can you please reset it so I can get back in? |
| 42 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 是這樣啦我在考慮車貸，我還沒申請，只是在比較。麻煩提供還款明細，謝謝。 |
| 43 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | morning I'm weighing up roughly GBP 40000 for a business expansion and want to know the rates and fees that come with a loan from you. Also my train was delayed this morning. Specifically the paperwork you need from a sole trader and the maximum term. Just scoping it out before I commit to anything. What would that cost me per month? tbh i'm a bit lost. |
| 44 | `COMPLAINT_SERVICE` | `OTHERS` | `OTHERS` | hiya Your chat agent gave me four different answers to the same question. My sister said I should just ask you directly. Nothing was lost or stolen, and no charge is wrong. This is the people. I want a written response and this acknowledged as a failure. can you sort this pls. |
| 45 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 是這樣啦我想問創業貸款的條件，我還沒申請，只是在比較。麻煩提供還款明細，謝謝。 |
| 46 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | right so I'm weighing up a small GBP 3000 loan for a boiler replacement and want to know the rate and terms you offer on borrowing. Sorry, I'm typing this on a cracked phone screen. Specifically the cheapest rate you offer and whether there's a fee for paying early. I haven't applied anywhere, I'm comparing first. What would that cost me per month? |
| 47 | `ACCOUNT_ACCESS` | `OTHERS` | `OTHERS` | I never get the one-time code on my new phone number. I'm also moving house next month, which is chaos. Nothing has been stolen and no transaction is unauthorised. Can you unlock it and let me set a new one? yeah thanks |
| 48 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hey so I'm weighing up a mortgage port to a bigger house and want to know the costs and terms that apply to a loan like this. Specifically whether I can move the existing rate and what the extra lending costs. I'm only planning at this stage, nothing is agreed. What would that cost me per month? can you sort this pls. |
| 49 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 那個我在評估一筆五十萬的信用貸款，我還沒申請，只是在比較。可以給我看試算表嗎？ |
| 50 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hi there so I'm weighing up a mortgage of GBP 240000 over 25 years and want to know the rate and terms you offer on borrowing. Apologies for the typos, my keyboard is broken. Specifically the rate, arrangement fee and how long the offer stays valid. Just scoping it out before I commit to anything. Could you send me a repayment schedule? yeah thanks |
| 51 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | right so I'm weighing up a mortgage of GBP 240000 over 25 years and want to know the costs and terms that apply to a loan like this. I'm doing this while cooking dinner, so bear with me. Specifically the rate, arrangement fee and how long the offer stays valid. I haven't applied anywhere, I'm comparing first. Can you give me an illustration? pls help |
| 52 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | I'm weighing up a mortgage of GBP 240000 over 25 years and want to know the costs and terms that apply to a loan like this. Specifically the rate, arrangement fee and how long the offer stays valid. This is early research, I'm not applying yet. What would the total interest come to? any help appreciated |
| 53 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hi um I'm weighing up a GBP 18000 personal loan over four years and want to know the costs and terms that apply to a loan like this. Sorry, I'm typing this on a cracked phone screen. Specifically rates, monthly repayment and whether early settlement costs anything. Just scoping it out before I commit to anything. Could you send me a repayment schedule? thanks |
| 54 | `OTHERS` | `ACCOUNT_CLOSURE` | `ACCOUNT_CLOSURE` | 麻煩一下，我要停掉健身房會員，不是停卡，這跟銀行完全沒關係，麻煩跟我說一下，謝謝。 |
| 55 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hi there so I'm weighing up a GBP 18000 personal loan over four years and want to know the costs and terms that apply to a loan like this. I'm on holiday so the time difference is confusing. Specifically rates, monthly repayment and whether early settlement costs anything. I'm only planning at this stage, nothing is agreed. Could you send me a repayment schedule? cheers |
| 56 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hello, quick one I'm weighing up a mortgage of GBP 240000 over 25 years and want to know the rate and terms you offer on borrowing. Also my train was delayed this morning. Specifically the rate, arrangement fee and how long the offer stays valid. I'm only planning at this stage, nothing is agreed. Can you give me an illustration? any help appreciated |
| 57 | `FRAUD_ALERT` | `CARD_LOST` | `CARD_LOST` | so um There's a GBP 1250 airline booking made with my card details, and nothing has gone missing, the card is in my purse. Please please stop the transactions and put a block on the account. ta |
| 58 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | ok so I'm weighing up a mortgage of GBP 240000 over 25 years and want to know the rates and fees that come with a loan from you. I'm doing this while cooking dinner, so bear with me. Specifically the rate, arrangement fee and how long the offer stays valid. This is early research, I'm not applying yet. What would that cost me per month? thanks |
| 59 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hey so I'm weighing up a mortgage of GBP 240000 over 25 years and want to know the costs and terms that apply to a loan like this. Specifically the rate, arrangement fee and how long the offer stays valid. I haven't applied anywhere, I'm comparing first. What would the total interest come to? |
| 60 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hi there so I'm weighing up roughly GBP 40000 for a business expansion and want to know the rates and fees that come with a loan from you. Also the weather here has been awful all week. Specifically the paperwork you need from a sole trader and the maximum term. This is early research, I'm not applying yet. Could you send me a repayment schedule? thanks |
| 61 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | I'm weighing up roughly GBP 40000 for a business expansion and want to know the costs and terms that apply to a loan like this. Specifically the paperwork you need from a sole trader and the maximum term. Just scoping it out before I commit to anything. What would that cost me per month? yeah thanks |
| 62 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 我在評估一筆五十萬的信用貸款，我還沒申請，只是在比較。請問這樣每個月要繳多少？ |
| 63 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hey so I'm weighing up a GBP 9000 car loan to buy a used car and want to know the rates and conditions for that kind of lending. I'm also moving house next month, which is chaos. Specifically whether the rate depends on the age of the car and the deposit. I'm only planning at this stage, nothing is agreed. What would that cost me per month? cheers |
| 64 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 想問一下，我在評估一筆五十萬的信用貸款，我還沒申請，只是在比較。可以給我看試算表嗎？ |
| 65 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | so um I'm weighing up a small GBP 3000 loan for a boiler replacement and want to know the rates and fees that come with a loan from you. My sister said I should just ask you directly. Specifically the cheapest rate you offer and whether there's a fee for paying early. I haven't applied anywhere, I'm comparing first. What would the total interest come to? pls help |
| 66 | `ACCOUNT_ACCESS` | `CARD_LOST` | `CARD_LOST` | 想問一下，我在 ATM 密碼被鎖卡了，沒有被盜用，也沒有要結案，我只是想恢復使用。請協助我恢復使用。 |
| 67 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | I'm weighing up roughly GBP 40000 for a business expansion and want to know the rate and terms you offer on borrowing. 我還沒申請，只是想先了解。. Specifically the paperwork you need from a sole trader and the maximum term. This is early research, I'm not applying yet. Can you give me an illustration? |
| 68 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | morning I'm weighing up a GBP 9000 car loan to buy a used car and want to know the costs and terms that apply to a loan like this. Specifically whether the rate depends on the age of the car and the deposit. This is early research, I'm not applying yet. What would the total interest come to? yeah thanks |
| 69 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | I'm weighing up roughly GBP 40000 for a business expansion and want to know the rates and fees that come with a loan from you. Specifically the paperwork you need from a sole trader and the maximum term. This is early research, I'm not applying yet. What would that cost me per month? yeah thanks |
| 70 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hello, quick one I'm weighing up a small GBP 3000 loan for a boiler replacement and want to know the rate and terms you offer on borrowing. Specifically the cheapest rate you offer and whether there's a fee for paying early. I haven't applied anywhere, I'm comparing first. What would the total interest come to? |
| 71 | `ACCOUNT_ACCESS` | `CARD_LOST` | `CARD_LOST` | My PIN is blocked at the ATM and I don't remember the original. I'm writing this from the airport queue. Nothing has been stolen and no transaction is unauthorised. Actually, forget what I just said. Can you help me regain access today? any help appreciated |
| 72 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hello, quick one I'm weighing up a GBP 18000 personal loan over four years and want to know the costs and terms that apply to a loan like this. Sorry, this is the third time I'm writing this out. Specifically rates, monthly repayment and whether early settlement costs anything. I'm only planning at this stage, nothing is agreed. Could you send me a repayment schedule? |
| 73 | `FRAUD_ALERT` | `BILL_DISPUTE` | `BILL_DISPUTE` | 你好，有一筆我沒辦過的訂閱扣款，卡在我皮夾裡，沒有被人拿走，麻煩把帳戶凍結並列為爭議款。先謝謝了 |
| 74 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hello, quick one I'm weighing up a mortgage of GBP 240000 over 25 years and want to know the rates and conditions for that kind of lending. I'm on holiday so the time difference is confusing. Specifically the rate, arrangement fee and how long the offer stays valid. I'm only planning at this stage, nothing is agreed. What would that cost me per month? tbh i'm a bit lost. |
| 75 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | right so I'm weighing up a mortgage of GBP 240000 over 25 years and want to know the costs and terms that apply to a loan like this. I'm also moving house next month, which is chaos. Specifically the rate, arrangement fee and how long the offer stays valid. I'm only planning at this stage, nothing is agreed. What would that cost me per month? any help appreciated |
| 76 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 我想問創業貸款的條件，我還沒申請，只是在比較。麻煩提供還款明細，謝謝。 |
| 77 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 你好，我想了解房貸的利率跟年限，我還沒申請，只是在比較。可以給我看試算表嗎？ |
| 78 | `ACCOUNT_ACCESS` | `CARD_LOST` | `CARD_LOST` | 想問一下，卡片晶片壞了，刷卡都讀不到，沒有被盜用，也沒有要結案，我只是想恢復使用。麻煩幫我重設密碼。 |
| 79 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 是這樣啦我在考慮車貸，我還沒申請，只是在比較。可以給我看試算表嗎？ |
| 80 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hi there so I'm weighing up a mortgage port to a bigger house and want to know the rates and fees that come with a loan from you. 我還沒申請，只是想先了解。. Specifically whether I can move the existing rate and what the extra lending costs. I'm only planning at this stage, nothing is agreed. What would the total interest come to? can you sort this pls. |
| 81 | `ACCOUNT_ACCESS` | `CARD_LOST` | `CARD_LOST` | 那個卡片晶片壞了，刷卡都讀不到，沒有被盜用，也沒有要結案，我只是想恢復使用。幫我更新一下資料。 |
| 82 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 欸不好意思我想了解房貸的利率跟年限，我還沒申請，只是在比較。麻煩提供還款明細，謝謝。 |
| 83 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 我在考慮車貸，我還沒申請，只是在比較。麻煩提供還款明細，謝謝。 |
| 84 | `ACCOUNT_ACCESS` | `CARD_LOST` | `CARD_LOST` | The chip on the card has stopped reading in every terminal. Sorry, I'm typing this on a cracked phone screen. Nothing has been stolen and no transaction is unauthorised. Can you unlock it and let me set a new one? tbh i'm a bit lost. |
| 85 | `ACCOUNT_ACCESS` | `CARD_LOST` | `CARD_LOST` | 你好，我在 ATM 密碼被鎖卡了，沒有被盜用，也沒有要結案，我只是想恢復使用。請協助我恢復使用。 |
| 86 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 欸不好意思我想了解房貸的利率跟年限，我還沒申請，只是在比較。請問這樣每個月要繳多少？ |
| 87 | `PRODUCT_INFO` | `OTHERS` | `OTHERS` | hi um I'm trying to understand whether that account can be opened by a non-resident. Nothing has gone wrong, I'm comparing before I decide. How do the two compare in practice? can you sort this pls. |
| 88 | `ACCOUNT_ACCESS` | `CARD_LOST` | `CARD_LOST` | right so The chip on the card has stopped reading in every terminal. Sorry, this is the third time I'm writing this out. I want to stay with you, this is purely about getting back in. Can you unlock it and let me set a new one? ta |
| 89 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 你好，我在評估一筆五十萬的信用貸款，我還沒申請，只是在比較。可以給我看試算表嗎？ |
| 90 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hi there so I'm weighing up a small GBP 3000 loan for a boiler replacement and want to know the rates and fees that come with a loan from you. I'm writing this from the airport queue. Specifically the cheapest rate you offer and whether there's a fee for paying early. I'm only planning at this stage, nothing is agreed. What would the total interest come to? any help appreciated |
| 91 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 那個我想了解房貸的利率跟年限，我還沒申請，只是在比較。請問這樣每個月要繳多少？ |
| 92 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 麻煩一下，我在考慮車貸，我還沒申請，只是在比較。可以給我看試算表嗎？ |
| 93 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | I'm weighing up a mortgage port to a bigger house and want to know the costs and terms that apply to a loan like this. Apologies for the typos, my keyboard is broken. Specifically whether I can move the existing rate and what the extra lending costs. I haven't applied anywhere, I'm comparing first. What would that cost me per month? |
| 94 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | ok so I'm weighing up a small GBP 3000 loan for a boiler replacement and want to know the rates and fees that come with a loan from you. Sorry, I'm typing this on a cracked phone screen. Specifically the cheapest rate you offer and whether there's a fee for paying early. I'm only planning at this stage, nothing is agreed. Could you send me a repayment schedule? ta |
| 95 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | right so I'm weighing up a mortgage of GBP 240000 over 25 years and want to know the costs and terms that apply to a loan like this. Specifically the rate, arrangement fee and how long the offer stays valid. I haven't applied anywhere, I'm comparing first. Could you send me a repayment schedule? pls help |
| 96 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 欸不好意思我在考慮車貸，我還沒申請，只是在比較。可以給我看試算表嗎？ |
| 97 | `OTHERS` | `ACCOUNT_CLOSURE` | `ACCOUNT_CLOSURE` | 欸不好意思我要停掉健身房會員，不是停卡，不是要辦銀行的業務，抱歉我一邊上班一邊打字。麻煩跟我說一下，謝謝。 |
| 98 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | I'm weighing up a GBP 9000 car loan to buy a used car and want to know the rate and terms you offer on borrowing. Specifically whether the rate depends on the age of the car and the deposit. This is early research, I'm not applying yet. Can you give me an illustration? any help appreciated |
| 99 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 你好，我想問創業貸款的條件，我還沒申請，只是在比較。請問這樣每個月要繳多少？ |
| 100 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | right so I'm weighing up a GBP 18000 personal loan over four years and want to know the rate and terms you offer on borrowing. I'm on holiday so the time difference is confusing. Specifically rates, monthly repayment and whether early settlement costs anything. Just scoping it out before I commit to anything. Can you give me an illustration? ta |
| 101 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hi there so I'm weighing up a small GBP 3000 loan for a boiler replacement and want to know the rates and fees that come with a loan from you. Specifically the cheapest rate you offer and whether there's a fee for paying early. I'm only planning at this stage, nothing is agreed. Could you send me a repayment schedule? any help appreciated |
| 102 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hello, quick one I'm weighing up a mortgage of GBP 240000 over 25 years and want to know the rates and fees that come with a loan from you. Also the weather here has been awful all week. Specifically the rate, arrangement fee and how long the offer stays valid. I haven't applied anywhere, I'm comparing first. What would that cost me per month? thanks |
| 103 | `ACCOUNT_ACCESS` | `CARD_LOST` | `CARD_LOST` | 卡片晶片壞了，刷卡都讀不到，沒有被盜用，也沒有要結案，我只是想恢復使用。請協助我恢復使用。 |
| 104 | `ACCOUNT_ACCESS` | `CARD_LOST` | `CARD_LOST` | hey so My PIN is blocked at the ATM and I don't remember the original. Nobody has broken into the account as far as I can see. Can you help me regain access today? |
| 105 | `ACCOUNT_ACCESS` | `CARD_LOST` | `CARD_LOST` | hi um My PIN is blocked at the ATM and I don't remember the original. 沒有被盜用，我只是登不進去。. Nothing has been stolen and no transaction is unauthorised. Can you please reset it so I can get back in? thanks |
| 106 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 那個我在考慮車貸，我還沒申請，只是在比較。麻煩提供還款明細，謝謝。 |
| 107 | `ACCOUNT_ACCESS` | `OTHERS` | `OTHERS` | hey so I want to add a travel notice for Japan next month. I'm actually supposed to be in a meeting right now. I want to stay with you, this is purely about getting back in. Can you update the details and let me back in? |
| 108 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 我想問創業貸款的條件，我還沒申請，只是在比較。可以給我看試算表嗎？ |
| 109 | `FRAUD_ALERT` | `CARD_LOST` | `CARD_LOST` | ok so There's a EUR 2100 transfer out of the account at 3am, and the card is physically here with me, I promise. I'm writing this from the airport queue. Please raise a dispute on those transactions and lock the account down. |
| 110 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hello, quick one I'm weighing up a GBP 9000 car loan to buy a used car and want to know the costs and terms that apply to a loan like this. 我下個月要搬家，有點亂。. 我還沒申請，只是想先了解。. Specifically whether the rate depends on the age of the car and the deposit. Just scoping it out before I commit to anything. What would that cost me per month? tbh i'm a bit lost. |
| 111 | `ACCOUNT_ACCESS` | `CARD_LOST` | `CARD_LOST` | right so The chip on the card has stopped reading in every terminal. I'm also moving house next month, which is chaos. I want to stay with you, this is purely about getting back in. Can you sort the verification so I can log in? pls help |
| 112 | `ACCOUNT_ACCESS` | `CARD_LOST` | `CARD_LOST` | hello, quick one My PIN is blocked at the ATM and I don't remember the original. Sorry, this is the third time I'm writing this out. Nothing has been stolen and no transaction is unauthorised. Can you please reset it so I can get back in? hope that makes sense. |
| 113 | `ACCOUNT_ACCESS` | `CARD_LOST` | `CARD_LOST` | so um I never get the one-time code on my new phone number. I'm actually supposed to be in a meeting right now. Nothing has been stolen and no transaction is unauthorised. Can you update the details and let me back in? ta |
| 114 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | I'm weighing up a GBP 9000 car loan to buy a used car and want to know the rate and terms you offer on borrowing. Specifically whether the rate depends on the age of the car and the deposit. I haven't applied anywhere, I'm comparing first. What would that cost me per month? |
| 115 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | I'm weighing up a GBP 18000 personal loan over four years and want to know the costs and terms that apply to a loan like this. My kid is screaming in the background, ignore that. Specifically rates, monthly repayment and whether early settlement costs anything. This is early research, I'm not applying yet. What would that cost me per month? |
| 116 | `ACCOUNT_ACCESS` | `OTHERS` | `OTHERS` | hey so I want to add a travel notice for Japan next month. Nothing has been stolen and no transaction is unauthorised. Can you update the details and let me back in? cheers |
| 117 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hi there so I'm weighing up a GBP 18000 personal loan over four years and want to know the costs and terms that apply to a loan like this. I'm writing this from the airport queue. Specifically rates, monthly repayment and whether early settlement costs anything. I'm only planning at this stage, nothing is agreed. What would the total interest come to? ta |
| 118 | `ACCOUNT_ACCESS` | `CARD_LOST` | `CARD_LOST` | right so The chip on the card has stopped reading in every terminal. Also the weather here has been awful all week. I want to stay with you, this is purely about getting back in. Can you please reset it so I can get back in? any help appreciated |
| 119 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | ㄟ我在考慮車貸，我還沒申請，只是在比較。可以給我看試算表嗎？ |
| 120 | `ACCOUNT_ACCESS` | `OTHERS` | `OTHERS` | hello, quick one I want to add a travel notice for Japan next month. I'm at work so I might go quiet for a bit. This is not a closure request -- I want to keep the account and get in. Can you please reset it so I can get back in? |
| 121 | `ACCOUNT_ACCESS` | `CARD_LOST` | `CARD_LOST` | 想問一下，卡片晶片壞了，刷卡都讀不到，沒有被盜用，也沒有要結案，我只是想恢復使用。幫我更新一下資料。 |
| 122 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hey so I'm weighing up a mortgage of GBP 240000 over 25 years and want to know the rates and fees that come with a loan from you. My sister said I should just ask you directly. Specifically the rate, arrangement fee and how long the offer stays valid. Just scoping it out before I commit to anything. Can you give me an illustration? any help appreciated |
| 123 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 那個我想問創業貸款的條件，我還沒申請，只是在比較。請問這樣每個月要繳多少？ |
| 124 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hi um I'm weighing up a mortgage of GBP 240000 over 25 years and want to know the rates and conditions for that kind of lending. Specifically the rate, arrangement fee and how long the offer stays valid. I'm only planning at this stage, nothing is agreed. What would the total interest come to? |
| 125 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | I'm weighing up roughly GBP 40000 for a business expansion and want to know the costs and terms that apply to a loan like this. Specifically the paperwork you need from a sole trader and the maximum term. I haven't applied anywhere, I'm comparing first. Could you send me a repayment schedule? cheers |
| 126 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hi um I'm weighing up a GBP 18000 personal loan over four years and want to know the rates and fees that come with a loan from you. Apologies for the typos, my keyboard is broken. Specifically rates, monthly repayment and whether early settlement costs anything. I'm only planning at this stage, nothing is agreed. Can you give me an illustration? |
| 127 | `ACCOUNT_ACCESS` | `CARD_LOST` | `CARD_LOST` | The chip on the card has stopped reading in every terminal. This is not a closure request -- I want to keep the account and get in. Can you update the details and let me back in? |
| 128 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 你好，我想了解房貸的利率跟年限，我還沒申請，只是在比較。請問這樣每個月要繳多少？ |
| 129 | `ACCOUNT_ACCESS` | `CARD_LOST` | `CARD_LOST` | ㄟ我在 ATM 密碼被鎖卡了，沒有被盜用，也沒有要結案，我只是想恢復使用。請協助我恢復使用。 |
| 130 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | so um I'm weighing up roughly GBP 40000 for a business expansion and want to know the rates and fees that come with a loan from you. 我還沒申請，只是想先了解。. Specifically the paperwork you need from a sole trader and the maximum term. I haven't applied anywhere, I'm comparing first. Could you send me a repayment schedule? |
| 131 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hello, quick one I'm weighing up a GBP 18000 personal loan over four years and want to know the rate and terms you offer on borrowing. Specifically rates, monthly repayment and whether early settlement costs anything. I'm only planning at this stage, nothing is agreed. What would the total interest come to? any help appreciated |
| 132 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | I'm weighing up a GBP 18000 personal loan over four years and want to know the rates and fees that come with a loan from you. Specifically rates, monthly repayment and whether early settlement costs anything. I'm only planning at this stage, nothing is agreed. What would that cost me per month? yeah thanks |
| 133 | `FRAUD_ALERT` | `BILL_DISPUTE` | `BILL_DISPUTE` | hi um There's a GBP 1250 airline booking made with my card details, and I still have the physical card and I've never lost it. I'm at work so I might go quiet for a bit. Please raise a dispute on those transactions and lock the account down. |
| 134 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | so um I'm weighing up a GBP 9000 car loan to buy a used car and want to know the rates and conditions for that kind of lending. Specifically whether the rate depends on the age of the car and the deposit. Just scoping it out before I commit to anything. What would the total interest come to? |
| 135 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 欸不好意思我在考慮車貸，我還沒申請，只是在比較。請問這樣每個月要繳多少？ |
| 136 | `ACCOUNT_ACCESS` | `CARD_LOST` | `CARD_LOST` | morning The chip on the card has stopped reading in every terminal. I'm on holiday so the time difference is confusing. I want to stay with you, this is purely about getting back in. Can you update the details and let me back in? |
| 137 | `OTHERS` | `BALANCE_INQUIRY` | `BALANCE_INQUIRY` | 想問一下，我想查一下「餘額」這兩個字是什麼意思，這跟銀行完全沒關係，可以幫我解答嗎？ |
| 138 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | morning I'm weighing up a mortgage port to a bigger house and want to know the rates and conditions for that kind of lending. We're mid-renovation so I'm on my mobile data. Specifically whether I can move the existing rate and what the extra lending costs. I'm only planning at this stage, nothing is agreed. What would the total interest come to? cheers |
| 139 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | hello, quick one I'm weighing up a GBP 9000 car loan to buy a used car and want to know the rate and terms you offer on borrowing. I'm actually supposed to be in a meeting right now. Specifically whether the rate depends on the age of the car and the deposit. I'm only planning at this stage, nothing is agreed. What would the total interest come to? tbh i'm a bit lost. |
| 140 | `CARD_LOST` | `FRAUD_ALERT` | `FRAUD_ALERT` | ㄟ從週末開始就找不到，上面有幾筆我看不懂的消費，但那不是重點。請把這張卡鎖起來？謝謝 |
| 141 | `LOAN_INQUIRY` | `PRODUCT_INFO` | `PRODUCT_INFO` | 我想了解房貸的利率跟年限，我還沒申請，只是在比較。麻煩提供還款明細，謝謝。 |
