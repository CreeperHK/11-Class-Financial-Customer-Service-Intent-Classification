# Transformers + PyTorch 意圖分類評估報告

- 模型：`qwen3.5-2b-merged`
- 模型路徑：`/content/dsai4207_intent/outputs/qwen3.5-2b-merged`
- 模型類別：`Qwen3_5ForConditionalGeneration`
- 執行裝置：`cuda:0`（bfloat16）
- run 標籤：`ft-2B-think`
- 提示模式：`chat`（thinking = `on`）
- 資料集：`/content/dsai4207_intent/data/EVAL_DATASET_ADDON.jsonl`
- 資料集代號：`EVAL_DATASET_ADDON`
- 測試筆數：**1050**
- 成功推論：**1050**
- 失敗推論：**0**
- 準確率（修復指標，主要）：**96.10%**（1009/1050）
- 嚴格命中率（完全不修復）：**96.10%**（1009/1050）
- 其中有 **0** 筆是靠模板畸形修復才命中的
- 只看成功推論的準確率：**96.10%**
- 非標籤輸出（BACKGROUND）：**6（0.57%）**
- 被 max_new_tokens 截斷的輸出：**1**

## 延遲與吞吐量

| 指標 | 值 |
|---|---:|
| 每筆平均（含批次攤提） | 791.8 ms |
| p50 | 759.7 ms |
| p90 | 1010.7 ms |
| p95 | 1188.8 ms |
| p99 | 1475.7 ms |
| 最快 / 最慢 | 186.2 / 1475.7 ms |
| 生成 token 數 | 107414 |
| 生成吞吐量 | 129.2 token/s（批次 32） |
| 總執行時間 | 831.58s |
| 暖機 | 1 次（3.55s，不計入統計） |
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
| `CARD_LOST` | 100 | 84 | 84.00% | 84 | 84.00% |
| `FRAUD_ALERT` | 100 | 100 | 100.00% | 100 | 100.00% |
| `BILL_DISPUTE` | 100 | 99 | 99.00% | 99 | 99.00% |
| `PAYMENT_ISSUE` | 100 | 94 | 94.00% | 94 | 94.00% |
| `ACCOUNT_ACCESS` | 100 | 93 | 93.00% | 93 | 93.00% |
| `BALANCE_INQUIRY` | 100 | 99 | 99.00% | 99 | 99.00% |
| `LOAN_INQUIRY` | 100 | 100 | 100.00% | 100 | 100.00% |
| `PRODUCT_INFO` | 100 | 94 | 94.00% | 94 | 94.00% |
| `ACCOUNT_CLOSURE` | 100 | 98 | 98.00% | 98 | 98.00% |
| `COMPLAINT_SERVICE` | 100 | 100 | 100.00% | 100 | 100.00% |
| `OTHERS` | 50 | 48 | 96.00% | 48 | 96.00% |

## 預測分布

| 預測 | 次數 | 占比 |
|---|---:|---:|
| `CARD_LOST` | 84 | 8.00% |
| `FRAUD_ALERT` | 110 | 10.48% |
| `BILL_DISPUTE` | 106 | 10.10% |
| `PAYMENT_ISSUE` | 94 | 8.95% |
| `ACCOUNT_ACCESS` | 94 | 8.95% |
| `BALANCE_INQUIRY` | 99 | 9.43% |
| `LOAN_INQUIRY` | 100 | 9.52% |
| `PRODUCT_INFO` | 94 | 8.95% |
| `ACCOUNT_CLOSURE` | 107 | 10.19% |
| `COMPLAINT_SERVICE` | 101 | 9.62% |
| `OTHERS` | 55 | 5.24% |
| `BACKGROUND` | 6 | 0.57% |

## 錯誤 / 非標準輸出（41 筆）

| # | 期望 | 預測 | 模型原始輸出 | 使用者輸入 |
|---:|---|---|---|---|
| 1 | `CARD_LOST` | `FRAUD_ALERT` | `FRAUD_ALERT` | ok so My card has gone missing -- I must have dropped it in the shopping centre car park. Apologies for the typos, my keyboard is broken. I know there's a pending charge on it, ignore that. Can you freeze it before anyone can use it? |
| 2 | `PRODUCT_INFO` | `BACKGROUND` | `` | I'm trying to understand what benefits come with the student account. Nothing has gone wrong, I'm comparing before I decide. Can you send me the summary sheet? can you sort this pls. |
| 3 | `PAYMENT_ISSUE` | `BILL_DISPUTE` | `BILL_DISPUTE` | hello, quick one You took the minimum payment when I set it to the full statement balance. I'm doing this while cooking dinner, so bear with me. To be clear I'm not saying the figure is wrong. Can you fix the autopay so it runs next month? thanks |
| 4 | `OTHERS` | `ACCOUNT_CLOSURE` | `ACCOUNT_CLOSURE` | Please close my gym account, not a bank one. Sorry, I'm typing this on a cracked phone screen. Nothing to do with my bank, sorry. Can you tell me? cheers |
| 5 | `CARD_LOST` | `ACCOUNT_CLOSURE` | `ACCOUNT_CLOSURE` | 欸不好意思應該是搭車的時候掉在車上了，上面有幾筆我看不懂的消費，但那不是重點。可以幫我停卡嗎？感謝 |
| 6 | `PRODUCT_INFO` | `BACKGROUND` | `` | so um I'm trying to understand what benefits come with the student account. I'm writing this from the airport queue. No complaint and nothing to dispute -- I'm just asking. How do the two compare in practice? any help appreciated |
| 7 | `CARD_LOST` | `ACCOUNT_CLOSURE` | `ACCOUNT_CLOSURE` | 是這樣啦我把家裡翻遍了都找不到，上面有幾筆我看不懂的消費，但那不是重點。可以幫我停卡嗎？ |
| 8 | `PAYMENT_ISSUE` | `BILL_DISPUTE` | `BILL_DISPUTE` | ok so You took the minimum payment when I set it to the full statement balance. To be clear I'm not saying the figure is wrong. Can you correct the posting and confirm the payment date? |
| 9 | `PRODUCT_INFO` | `BACKGROUND` | `` | right so I'm trying to understand how the two-tier interest rate works on the e-saver. Also my train was delayed this morning. I haven't had any issue, I'm interested in the product itself. Where can I read the terms? ta |
| 10 | `CARD_LOST` | `FRAUD_ALERT` | `FRAUD_ALERT` | hi there so My card has gone missing -- I think it slid out of my jacket on the night bus. We're mid-renovation so I'm on my mobile data. I know there's a pending charge on it, ignore that. Can you freeze it before anyone can use it? any help appreciated |
| 11 | `CARD_LOST` | `BILL_DISPUTE` | `BILL_DISPUTE` | 那個包包跟外套都翻過了，就是沒有，我知道有一筆還沒入帳的消費，那個先不管。請把這張卡鎖起來？謝謝 |
| 12 | `CARD_LOST` | `ACCOUNT_CLOSURE` | `ACCOUNT_CLOSURE` | 那個包包跟外套都翻過了，就是沒有，餘額多少不重要，我要的是把卡停掉。幫我停用並補發？先謝謝了 |
| 13 | `ACCOUNT_ACCESS` | `OTHERS` | `OTHERS` | I want to add a travel notice for Japan next month. I want to stay with you, this is purely about getting back in. Can you please reset it so I can get back in? ta |
| 14 | `CARD_LOST` | `ACCOUNT_CLOSURE` | `ACCOUNT_CLOSURE` | 欸不好意思包包跟外套都翻過了，就是沒有，餘額多少不重要，我要的是把卡停掉。可以幫我停卡嗎？先謝謝了 |
| 15 | `PRODUCT_INFO` | `BACKGROUND` | `` | hi um I'm trying to understand how the two-tier interest rate works on the e-saver. My kid is screaming in the background, ignore that. Everything is fine, this is only research. Can you send me the summary sheet? yeah thanks |
| 16 | `CARD_LOST` | `ACCOUNT_CLOSURE` | `ACCOUNT_CLOSURE` | 我確定不在身上，也不在家裡，餘額多少不重要，我要的是把卡停掉。幫我停用並補發？再麻煩您 |
| 17 | `ACCOUNT_CLOSURE` | `OTHERS` | `OTHERS` | morning I'm transferring everything to another bank. I'm at work so I might go quiet for a bit. No security issue, no missing card -- I've just decided to leave. Tell me the steps, especially what happens to the standing orders. yeah thanks |
| 18 | `ACCOUNT_ACCESS` | `FRAUD_ALERT` | `FRAUD_ALERT` | hiya I never get the one-time code on my new phone number. Nobody has broken into the account as far as I can see. Can you update the details and let me back in? hope that makes sense. |
| 19 | `ACCOUNT_CLOSURE` | `BACKGROUND` | `首先，用户输入是："麻煩一下，我要把錢全部轉到別家銀行，沒有被鎖住，也不是被盜用，我就是不想再用了。我可以全部結清後直接結案嗎？"<br><br>我需要分析这个输入，并输出一个精确的标签。标签列表包括：CARD_LOST, FRAUD_ALERT, BILL_DISPUTE, PAYMENT_ISSUE, ACCOUNT_ACCESS, BALANCE_INQUIRY, LOAN_INQUIRY, PRODUCT_INFO, ACCOUNT_CLOSURE, COMPLAINT_SERVICE, OTHERS。<br><br>用户描述的情况是：用户想将钱转到其他银行，没有提到任何安全问题，如被锁住或被盗用。用户明确表示不想再用了，并询问是否可以全部结清后直接结案。<br><br>关键点：<br>- 用户想转移资金到别家银行。<br>- 没有提到任何欺诈或安全问题。<br>- 用户不想再使用账户。<br>- 询问是否可以结清并结案。<br><br>这听起来像是用户想要关闭账户或转移资金。但用户没有明确说“关闭账户”，而是说“把钱全部转到别家银行”。这可能意味着用户想将资金转出，而不是关闭账户。<br><br>然而，用户提到“我可以全部结清後直接結案嗎？”，这暗示用户可能想关闭账户，但资金转移是另一个动作。<br><br>在金融客户服务的上下文中，如果用户想转移资金到别家银行，但没有提到账户问题，这可能属于“OTHERS”类别，因为这不是一个标准的账户操作。<br><br>但用户说“我要把錢全部轉到別家銀行”，这类似于资金转移或转账。在银行服务中，这通常属于“PAYMENT_ISSUE”或“ACCOUNT_ACCESS”，但用户没有提到支付问题或账户访问。<br><br>用户没有提到任何错误或问题，只是说“我不想再用了”，并询问是否可以结清。结清通常意味着关闭账户。<br><br>所以，用户可能想关闭账户，但资金转移是额外的。但用户没有明确说关闭账户，而是说转移资金。<br><br>回顾标签：ACCOUNT_CLOSURE 是关闭账户。用户询问是否可以结清，这暗示关闭账户。<br><br>但用户说“把钱全部转到别家银行”，这可能意味着用户想将资金转出，而不是关闭账户。然而，在银行术语中，结清账户通常涉及关闭账户并转移资金。<br><br>为了精确，我应该基于用户的主要意图。用户的主要意图是“我不想再用了”，并询问是否可以结清。结清账户通常包括关闭账户和转移资金。<br><br>但用户没有明确说关闭账户，而是说转移资金。所以，这可能属于“OTHERS”，因为这不是一个标准的账户操作。<br><br>检查其他标签：PAYMENT_ISSUE 是关于支付问题，但用户没有提到支付。BALANCE_INQUIRY 是余额查询，用户没有问余额。LOAN_INQUIRY 是贷款查询，不相关。PRODUCT_INFO 是产品信息，不相关。ACCOUNT_ACCESS 是账户访问，不相关。COMPLAINT_SERVICE 是投诉，用户没有投诉。FRAUD_ALERT 是欺诈警报，用户没有提到欺诈。CARD_LOST 是卡片丢失，不相关。<br><br>所以，最接近的标签可能是ACCOUNT_CLOSURE，因为用户询问是否可以结清，这暗示关闭账户。但用户没有明确说关闭账户，而是说转移资金。<br><br>在银行服务中，如果用户想转移资金到别家银行，但账户还在，这可能属于“PAYMENT_ISSUE”或“ACCOUNT_ACCESS”，但用户没有提到支付或访问问题。<br><br>用户说“我要把錢全部轉到別家銀行”，这类似于转账或资金转移。在金融客户服务的上下文中，这通常属于“OTHERS”，因为不是账户操作。<br><br>但用户提到“我可以全部結清後直接結案嗎？”，这暗示用户可能想关闭账户，但资金转移是另一个动作。然而，用户没有明确说关闭账户。<br><br>为了安全起见，我应该基于用户的主要意图。用户的主要意图是“我不想再用了”，并询问是否可以结清。结清账户通常包括关闭账户和转移资金。<br><br>但用户没有说关闭账户，而是说转移资金。所以，这可能属于“OTHERS”。<br><br>另一个标签是PAYMENT_ISSUE，但用户没有提到支付问题。<br><br>或许用户想关闭账户，但资金转移是用户自己做的。但用户询问是否可以结清，所以用户可能想关闭账户。<br><br>在客户服务中，如果用户说“我不想再用了”，并询问是否可以结清，这通常意味着用户想关闭账户。<br><br>所以，我认为ACCOUNT_CLOSURE是最合适的标签。<br><br>但让我们确认：用户说“我要把錢全部轉到別家銀行”，这可能是用户自己转移资金，但用户询问是否可以结清，所以用户可能想关闭账户。<br><br>在银行服务中，结清账户通常涉及关闭账户并转移资金。所以，用户可能想关闭账户。<br><br>因此，输出` | 麻煩一下，我要把錢全部轉到別家銀行，沒有被鎖住，也不是被盜用，我就是不想再用了。我可以全部結清後直接結案嗎？ |
| 20 | `BILL_DISPUTE` | `FRAUD_ALERT` | `FRAUD_ALERT` | ㄟ多了一筆沒人通知過我的手續費，這筆費用從來沒跟我說過，我戶頭有錢，我是不想付一筆錯誤的費用。請幫我取消這筆並退款。 |
| 21 | `BALANCE_INQUIRY` | `OTHERS` | `OTHERS` | 欸不好意思我需要上個月的帳單副本，沒有什麼問題，我只是要看數字。請幫我寄一份到信箱。 |
| 22 | `CARD_LOST` | `FRAUD_ALERT` | `FRAUD_ALERT` | 是這樣啦我確定不在身上，也不在家裡，上面有幾筆我看不懂的消費，但那不是重點。先幫我掛失補發新卡？再麻煩您 |
| 23 | `ACCOUNT_ACCESS` | `FRAUD_ALERT` | `FRAUD_ALERT` | right so I want to add my partner as a joint user on the online account. Nobody has broken into the account as far as I can see. Can you sort the verification so I can log in? pls help |
| 24 | `PAYMENT_ISSUE` | `BILL_DISPUTE` | `BILL_DISPUTE` | ok so You took the minimum payment when I set it to the full statement balance. Also my train was delayed this morning. Nobody is arguing about the number, I just need it paid. Can you please push it through manually? tbh i'm a bit lost. |
| 25 | `CARD_LOST` | `ACCOUNT_CLOSURE` | `ACCOUNT_CLOSURE` | 麻煩一下，從週末開始就找不到，帳單上寫什麼我現在都不在意。可以幫我停卡嗎？謝謝 |
| 26 | `CARD_LOST` | `OTHERS` | `OTHERS` | 你好，應該是搭車的時候掉在車上了，我知道有一筆還沒入帳的消費，那個先不管。幫我停用並補發？再麻煩您 |
| 27 | `ACCOUNT_ACCESS` | `FRAUD_ALERT` | `FRAUD_ALERT` | hey so My PIN is blocked at the ATM and I don't remember the original. Nobody has broken into the account as far as I can see. Can you help me regain access today? |
| 28 | `ACCOUNT_ACCESS` | `COMPLAINT_SERVICE` | `COMPLAINT_SERVICE` | ok so I never get the one-time code on my new phone number. There's no missing card and no dodgy transaction involved. Can you unlock it and let me set a new one? |
| 29 | `PAYMENT_ISSUE` | `BILL_DISPUTE` | `BILL_DISPUTE` | right so You took the minimum payment when I set it to the full statement balance. The amount itself is fine, I'm not disputing the bill. Can you correct the posting and confirm the payment date? cheers |
| 30 | `PRODUCT_INFO` | `OTHERS` | `OTHERS` | I'm trying to understand the difference between the cashback card and the travel card. Also my train was delayed this morning. No complaint and nothing to dispute -- I'm just asking. Can you send me the summary sheet? |
| 31 | `CARD_LOST` | `FRAUD_ALERT` | `FRAUD_ALERT` | My card has gone missing -- I retraced my whole commute and it never turned up. I know there's a pending charge on it, ignore that. Sorry, let me correct myself. Can you freeze it before anyone can use it? tbh i'm a bit lost. |
| 32 | `CARD_LOST` | `FRAUD_ALERT` | `FRAUD_ALERT` | hello, quick one My card has gone missing -- I left it in a taxi and the driver says it's not there. There are a couple of charges on it I don't recognise, but that's not the issue right now. Can you freeze it before anyone can use it? hope that makes sense. |
| 33 | `ACCOUNT_ACCESS` | `OTHERS` | `OTHERS` | Facial recognition stopped working after I updated the phone. Also the weather here has been awful all week. I want to stay with you, this is purely about getting back in. Can you sort the verification so I can log in? thanks |
| 34 | `CARD_LOST` | `ACCOUNT_CLOSURE` | `ACCOUNT_CLOSURE` | 是這樣啦我把家裡翻遍了都找不到，餘額多少不重要，我要的是把卡停掉。幫我停用並補發？ |
| 35 | `PRODUCT_INFO` | `BACKGROUND` | `` | hi um I'm trying to understand what benefits come with the student account. My kid is screaming in the background, ignore that. I haven't had any issue, I'm interested in the product itself. Where can I read the terms? ta |
| 36 | `CARD_LOST` | `ACCOUNT_CLOSURE` | `ACCOUNT_CLOSURE` | 那個應該是搭車的時候掉在車上了，餘額多少不重要，我要的是把卡停掉。幫我停用並補發？麻煩了 |
| 37 | `ACCOUNT_ACCESS` | `OTHERS` | `OTHERS` | hiya My session times out after ten seconds so I can't finish anything. Nothing has been stolen and no transaction is unauthorised. Can you sort the verification so I can log in? ta |
| 38 | `CARD_LOST` | `FRAUD_ALERT` | `FRAUD_ALERT` | hi there so My card has gone missing -- I left it in a taxi and the driver says it's not there. I'm writing this from the airport queue. I know there's a pending charge on it, ignore that. To be clear, ignore that first part. Can you freeze it before anyone can use it? ta |
| 39 | `PAYMENT_ISSUE` | `BILL_DISPUTE` | `BILL_DISPUTE` | hiya You took the minimum payment when I set it to the full statement balance. Nobody is arguing about the number, I just need it paid. Can you please push it through manually? thanks |
| 40 | `PAYMENT_ISSUE` | `BILL_DISPUTE` | `BILL_DISPUTE` | You took the minimum payment when I set it to the full statement balance. We're mid-renovation so I'm on my mobile data. Nobody is arguing about the number, I just need it paid. Can you correct the posting and confirm the payment date? |
| 41 | `OTHERS` | `ACCOUNT_ACCESS` | `ACCOUNT_ACCESS` | hi um My card is damaged, but it's a birthday card I need to replace. Nothing to do with my bank, sorry. Could you help with that? |
