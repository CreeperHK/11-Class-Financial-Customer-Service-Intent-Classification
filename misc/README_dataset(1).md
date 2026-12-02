# 評估資料集放置說明

## 放哪裡

1. 直接把你的 JSONL 放到 `/content/dsai4207_intent/data`，命名為 `EVAL_DATASET.jsonl`
   （或放到 Drive 的 `colab_output/misc/EVAL_DATASET.jsonl`，步驟 1.1 會取回）。
2. 想用別的檔名，就改步驟 1 的 `EVAL_DATASET` 那一行。

## 格式（JSONL，一行一筆）

```json
{"messages": [{"role": "system", "content": "You are a financial customer-service intent classifier. Read the customer message and reply with EXACTLY one label from this list, and nothing else: CARD_LOST, FRAUD_ALERT, BILL_DISPUTE, PAYMENT_ISSUE, ACCOUNT_ACCESS, BALANCE_INQUIRY, LOAN_INQUIRY, PRODUCT_INFO, ACCOUNT_CLOSURE, COMPLAINT_SERVICE, OTHERS."}, {"role": "user", "content": "I lost my card at the gym yesterday, please freeze it."}, {"role": "assistant", "content": "CARD_LOST"}]}
```

## 規則

* `messages` 必須剛好 3 個，順序為 system -> user -> assistant。
* `assistant.content` 必須完全等於下列 11 個標籤之一：
  `CARD_LOST`、`FRAUD_ALERT`、`BILL_DISPUTE`、`PAYMENT_ISSUE`、`ACCOUNT_ACCESS`、`BALANCE_INQUIRY`、`LOAN_INQUIRY`、`PRODUCT_INFO`、`ACCOUNT_CLOSURE`、`COMPLAINT_SERVICE`、`OTHERS`
* `user.content` 不能是空的。
* 評估採嚴格精確比對：模型輸出多一個字、多一句解釋都算錯（記為 `BACKGROUND`）。

## 目前狀態

* 目標檔案：`/content/dsai4207_intent/data/EVAL_DATASET_ADDON.jsonl`
* 狀態：存在
