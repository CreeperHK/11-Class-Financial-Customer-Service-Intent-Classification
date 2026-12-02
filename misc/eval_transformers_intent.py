#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
eval_transformers_intent.py
===========================
金融客服意圖分類：**純 Transformers + PyTorch 推論**的嚴格精確比對
（strict exact match）評估程式。

與 llama.cpp 版本的差異
----------------------
* 沒有 llama-server、沒有 GGUF、沒有量化、沒有 HTTP。
  直接用 `transformers` 載入 HF 模型（合併 LoRA 後的模型或官方 base），
  在 GPU 上以 PyTorch 推論。
* 少了「伺服器」這一層，所以延遲數字是**乾淨的模型推論延遲**
  （不含 HTTP、tokenizer 伺服器端處理與排隊）。
* 其餘評分規則、指標定義、報表格式完全沿用，方便與舊結果對照。

兩種提示模式（prompt mode）
--------------------------
chat : 用模型內建的 Jinja chat template（`tokenizer.apply_chat_template`）產生提示。
       這是「部署時真正會發生的事」。
       可用 `--thinking on/off` 控制模板的 `enable_thinking` 開關。
raw  : 直接餵入與微調時**完全相同**的 ChatML 字串
       （system + user + `<|im_start|>assistant\n`），不經過任何模板。
       這可以排除 chat template 造成的差異，用來確認模型本身有沒有學會格式。

評分規則（與 llama.cpp 版一致，不變）
------------------------------------
模型的最終答案必須**完全等於** 11 個允許標籤之一才算正確；
多一個字、少一個字、多一句解釋，一律計為 `BACKGROUND`（錯誤）。

批次推論（批次解碼的切片位置，很容易寫錯）
------------------------------------------
`generate()` 在左填充時，是把**新的 token 接在「填補後的整齊長度」之後**：

    generated.shape[1] == padded_len + 實際生成長度
    每一列的新 token 都從 padded_len 開始（不是從自己真正的提示長度開始）

所以切片一律用 `generated[:, padded_len:]`。
若用「該列真正的提示長度」（`attention_mask` 的列和）去切，
短句那一列會切到自己的提示尾巴、長句那一列會切到鄰居的輸出，
輸出就會變成「模型在續寫使用者的句子」，分數掉到 5～7%
（症狀看起來很像 system prompt 沒送進去，但其實送了）。
本檔案在 `generate_batch()` 有註解說明，並用 `--batch-size 1` 與 32 交叉驗證過。

用法範例
--------
# 1) 評估合併後的微調模型（chat 模式、關閉思考、全部 500 筆）
python eval_transformers_intent.py \\
    --model outputs/qwen3.5-2b-merged \\
    --dataset data/EVAL_DATASET.jsonl \\
    --label ft-2B --prompt-mode chat --thinking off \\
    --output-dir results

# 2) 官方 base 當對照組
python eval_transformers_intent.py \\
    --model Qwen/Qwen3.5-2B-Base --label official-2B --thinking off

# 3) 只先試 40 筆（確認流程沒問題再跑全部）
python eval_transformers_intent.py --model outputs/qwen3.5-2b-merged --limit 40

# 4) 只看提示與一筆真實輸出（除錯用）
python eval_transformers_intent.py --model outputs/qwen3.5-2b-merged --probe
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# 標籤定義（11 類核心意圖 + BACKGROUND 代表「不是乾淨標籤」）
# ---------------------------------------------------------------------------

LABELS = [
    "CARD_LOST",
    "FRAUD_ALERT",
    "BILL_DISPUTE",
    "PAYMENT_ISSUE",
    "ACCOUNT_ACCESS",
    "BALANCE_INQUIRY",
    "LOAN_INQUIRY",
    "PRODUCT_INFO",
    "ACCOUNT_CLOSURE",
    "COMPLAINT_SERVICE",
    "OTHERS",
]
BACKGROUND = "BACKGROUND"
ALL_PREDICTIONS = LABELS + [BACKGROUND]

# 與微調階段完全相同的 ChatML 標記（raw 模式用）。
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
EOT_TEXT = "<|endoftext|>"
ASSISTANT_HEADER = f"{IM_START}assistant\n"

REASONING_PATTERNS = [
    re.compile(r"<think>.*?</think>", re.I | re.S),
    re.compile(r"<analysis>.*?</analysis>", re.I | re.S),
    re.compile(r"<reasoning>.*?</reasoning>", re.I | re.S),
]

SPECIAL_TOKEN_RX = re.compile(
    r"<\|(?:im_start|im_end|endoftext|end_of_text|eot_id|start_header_id|end_header_id)\|>"
)


# ---------------------------------------------------------------------------
# 輸出清理：與 llama.cpp 版本逐字相同，只多做了「移除特殊 token」這一層，
# 因為 Transformers 會把 <|im_end|> 留下來，而 llama-server 會停在那裡。
# ---------------------------------------------------------------------------

THINK_TAIL_RX = re.compile(
    r"^\s*(?P<label>[A-Z_]+)[ \t]*(?:\r?\n)?\s*</think>\s*(?P<rest>.*)$", re.S
)
LEADING_THINK_RX = re.compile(r"^(?:\s*(?:</think>|<think>))+\s*", re.I)


def repair_exact_label_think_suffix(text: str) -> str:
    """修理後端 chat template 造成的「標籤 + 思考結束標記」畸形輸出。

    為什麼需要這個函式（實測結果，不是憑空猜測）：

    套用 Qwen3.5 內建的 Jinja chat template 時，就算把思考關掉，
    assistant 前綴仍然是 `<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n`
    （模板永遠會塞一個空的思考區塊）。而我們微調時用的是乾淨的
    `<|im_start|>assistant\\n`，所以微調後的模型經常吐出：

        CARD_LOST\\n</think>\\n\\nCARD_LOST      模型先給標籤，再重複一次
        CARD_LOST\\n</think>\\n\\n               只有標籤與模板殘留
        CARD_LOST\\n</think>\\n\\nCARD_LO        重複的那次被 max_tokens 截斷

    這些輸出的**第一個 token 就是正確標籤**，污染源是模板而不是模型。
    本函式只接受「合法標籤 + `</think>` + 空白／同一個標籤或其前綴」這種
    明確可歸因於模板的形式；其他任何多餘文字（解釋、問候語、別的標籤）
    一律原樣傳回，仍然會被判為 BACKGROUND。
    """
    if not text:
        return ""

    # 開頭若殘留 <think> / </think> 標記，先剝掉再判斷。
    cleaned = LEADING_THINK_RX.sub("", text) or text

    for label in LABELS:
        # 原版 LM Studio / llama.cpp 觀察到的格式（含被轉義成反斜線 n 的版本）。
        if cleaned in (f"{label}\n</think>", f"{label}\\n</think>", f"{label}\n</think>\n\n"):
            return label

    m = THINK_TAIL_RX.match(cleaned)
    if not m:
        return text

    label = m.group("label")
    rest = m.group("rest").strip()
    if label not in LABELS:
        return text
    if not rest or rest == label:
        return label
    # 重複的標籤被 max_tokens 截斷（例如 CARD_LO）也算命中，因為模型在
    # 第一個 token 就已經給出正確答案；這種情況另外用 strict 指標統計。
    if 3 <= len(rest) < len(label) and label.startswith(rest):
        return label
    return text


def strip_reasoning(text: str) -> str:
    """移除思考區塊（成對或未閉合），只留下真正的最終答案。"""
    if not text:
        return ""
    cleaned = text

    # 1) 完整的思考區塊。
    for pat in REASONING_PATTERNS:
        cleaned = pat.sub("", cleaned)

    # 2) 未閉合的思考區塊：從開頭標記一路砍到結尾。
    opening_markers_pattern = r"(?:<think>|<analysis>|<reasoning>|<\|think\|>).*"
    cleaned = re.sub(opening_markers_pattern, "", cleaned, flags=re.I | re.S)

    # 3) 孤立的結束標記：只保留最後一個標記之後的內容。
    closing_markers = ["</think>", "</analysis>", "</reasoning>", "<|end_think|>", "<|endofthinking|>"]
    marker_positions = []
    lower_cleaned = cleaned.lower()
    for marker in closing_markers:
        marker_lower = marker.lower()
        start_pos = 0
        while True:
            pos = lower_cleaned.find(marker_lower, start_pos)
            if pos == -1:
                break
            marker_positions.append((pos, len(marker)))
            start_pos = pos + len(marker)

    if marker_positions:
        pos, marker_len = max(marker_positions, key=lambda x: x[0])
        cleaned = cleaned[pos + marker_len:]

    # 4) 貼在答案前後的殘留標記。
    cleaned = re.sub(r"^\s*(?:<think>|<analysis>|<reasoning>|<\|think\|>)\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*(?:</think>|</analysis>|</reasoning>|<\|end_think\|>|<\|endofthinking\|>)\s*$", "", cleaned, flags=re.I)

    # 5) 程式碼圍籬。
    cleaned = re.sub(r"^\s*```(?:text)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```\s*$", "", cleaned)

    return cleaned.strip()


def clean_special_tokens(text: str) -> str:
    """移除 <|im_end|> / <|endoftext|> 這類特殊 token 的字面殘留。

    Transformers 解碼時會把這些 token 一起 decode 出來（llama-server 則是
    直接停在那裡），所以先清掉再進評分邏輯，兩邊的規則才會一致。
    """
    return SPECIAL_TOKEN_RX.sub("", text or "")


def extract_answer(raw_text: str) -> tuple[str, str]:
    """把模型原始輸出轉成 `(final_text, strict_text)`。

    * `final_text` ：移除 `<|im_end|>` 這類特殊 token → 剝除思考區塊 →
      **模板畸形修復**（主要指標）。
    * `strict_text`：只做到「剝除思考區塊」，**完全不修復**（嚴格指標）。
      （特殊 token 一定要先移除，否則所有輸出都會因為尾端的 `<|im_end|>`
      而永遠不相等，嚴格指標會全部變成 0，失去意義。）
    """
    cleaned = clean_special_tokens(raw_text)
    repaired = repair_exact_label_think_suffix(cleaned)
    strict = strip_reasoning(cleaned)
    if repaired != cleaned:
        return repaired, strict
    return strict, strict


def classify_output(final_text: str) -> tuple[str, bool]:
    """嚴格比對：只有完全等於合法標籤才算命中，否則記為 BACKGROUND。"""
    normalized = (final_text or "").strip()
    if normalized in LABELS:
        return normalized, True
    return BACKGROUND, False


# ---------------------------------------------------------------------------
# 資料集
# ---------------------------------------------------------------------------

def load_dataset(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            messages = obj.get("messages", [])
            user_msg = next((m for m in messages if m.get("role") == "user"), None)
            assistant_msg = next((m for m in messages if m.get("role") == "assistant"), None)
            system_msg = next((m for m in messages if m.get("role") == "system"), None)

            if not user_msg or not assistant_msg:
                raise ValueError(f"Line {line_no}: missing user/assistant message")

            expected = str(assistant_msg.get("content", "")).strip()
            if expected not in LABELS:
                raise ValueError(f"Line {line_no}: unknown expected label: {expected!r}")

            rows.append({
                "line_no": line_no,
                "system": system_msg.get("content", "") if system_msg else "",
                "user": user_msg.get("content", ""),
                "expected": expected,
            })
    return rows


def build_raw_prompt(system_prompt: str, user_text: str) -> str:
    """與微調時 build_prompt() 完全相同的字串（不含答案）。"""
    return (
        f"{IM_START}system\n{system_prompt}{IM_END}\n"
        f"{IM_START}user\n{user_text}{IM_END}\n"
        f"{ASSISTANT_HEADER}"
    )


# ---------------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------------

def pick_model_class():
    """優先使用 Notebook 已驗證的 Qwen3_5ForConditionalGeneration。"""
    try:
        from transformers import Qwen3_5ForConditionalGeneration  # noqa: WPS433

        return Qwen3_5ForConditionalGeneration, "Qwen3_5ForConditionalGeneration"
    except Exception:  # noqa: BLE001
        from transformers import AutoModelForCausalLM  # noqa: WPS433

        return AutoModelForCausalLM, "AutoModelForCausalLM"


def load_tokenizer(model_path: str):
    from transformers import AutoProcessor, AutoTokenizer  # noqa: WPS433

    try:
        tok = AutoTokenizer.from_pretrained(model_path)
    except Exception:  # noqa: BLE001
        tok = AutoProcessor.from_pretrained(model_path).tokenizer
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(model_path: str, dtype, device: str = "cuda"):
    """載入模型。

    刻意不用 AutoModelForCausalLM（不會 unwrap text_config），
    也刻意不用 flash_attention_2（Qwen3.5 有已知的 3D position id bug）。
    device_map 是指定單一裝置（不是 "auto"），確保模型整份在 GPU 上，
    不會被 accelerate 拆到 CPU 而讓延遲暴增。
    """
    model_cls, _name = pick_model_class()
    kwargs = dict(dtype=dtype, attn_implementation="sdpa", device_map={"": device})
    try:
        model = model_cls.from_pretrained(model_path, **kwargs)
    except TypeError:
        kwargs["torch_dtype"] = kwargs.pop("dtype")
        model = model_cls.from_pretrained(model_path, **kwargs)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# 報表
# ---------------------------------------------------------------------------

def pct(n: int, d: int) -> float:
    return 0.0 if d == 0 else 100.0 * n / d


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "", str(s)).strip(".") or "model"


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[idx]


def build_markdown(results, meta, duration_sec, latencies) -> str:
    total = len(results)
    successful = [r for r in results if r["status"] == "OK"]
    exact_correct = sum(r["prediction"] == r["expected"] for r in successful)
    exact_correct_strict = sum(r.get("prediction_strict") == r["expected"] for r in successful)
    background = sum(r["prediction"] == BACKGROUND for r in successful)
    failed_requests = total - len(successful)
    truncated = sum(1 for r in successful if r.get("truncated"))
    repaired = sum(1 for r in successful if r.get("prediction") != r.get("prediction_strict"))

    per_label = {}
    for label in LABELS:
        subset = [r for r in successful if r["expected"] == label]
        correct = sum(r["prediction"] == label for r in subset)
        strict_correct = sum(r.get("prediction_strict") == label for r in subset)
        per_label[label] = {
            "support": len(subset),
            "correct": correct,
            "accuracy": pct(correct, len(subset)),
            "strict_correct": strict_correct,
            "strict_accuracy": pct(strict_correct, len(subset)),
        }

    lat = latencies or [r["latency_sec"] for r in successful]
    mean_lat = (sum(lat) / len(lat)) if lat else 0.0
    gen_tokens = sum(int((r.get("usage") or {}).get("completion_tokens", 0)) for r in successful)
    throughput = (gen_tokens / duration_sec) if duration_sec > 0 else 0.0

    lines = [
        "# Transformers + PyTorch 意圖分類評估報告",
        "",
        f"- 模型：`{meta['model_name']}`",
        f"- 模型路徑：`{meta['model_path']}`",
        f"- 模型類別：`{meta['model_class']}`",
        f"- 執行裝置：`{meta['device']}`（{meta['dtype']}）",
        f"- run 標籤：`{meta['label']}`",
        f"- 提示模式：`{meta['prompt_mode']}`（thinking = `{meta['thinking']}`）",
        f"- 資料集：`{meta['dataset']}`",
        f"- 資料集代號：`{meta.get('dataset_tag', '')}`",
        f"- 測試筆數：**{total}**",
        f"- 成功推論：**{len(successful)}**",
        f"- 失敗推論：**{failed_requests}**",
        f"- 準確率（修復指標，主要）：**{pct(exact_correct, total):.2f}%**（{exact_correct}/{total}）",
        f"- 嚴格命中率（完全不修復）：**{pct(exact_correct_strict, total):.2f}%**（{exact_correct_strict}/{total}）",
        f"- 其中有 **{repaired}** 筆是靠模板畸形修復才命中的",
        f"- 只看成功推論的準確率：**{pct(exact_correct, len(successful)):.2f}%**",
        f"- 非標籤輸出（BACKGROUND）：**{background}（{pct(background, total):.2f}%）**",
        f"- 被 max_new_tokens 截斷的輸出：**{truncated}**",
        "",
        "## 延遲與吞吐量",
        "",
        "| 指標 | 值 |",
        "|---|---:|",
        f"| 每筆平均（含批次攤提） | {mean_lat * 1000:.1f} ms |",
        f"| p50 | {percentile(lat, 0.5) * 1000:.1f} ms |",
        f"| p90 | {percentile(lat, 0.9) * 1000:.1f} ms |",
        f"| p95 | {percentile(lat, 0.95) * 1000:.1f} ms |",
        f"| p99 | {percentile(lat, 0.99) * 1000:.1f} ms |",
        f"| 最快 / 最慢 | {min(lat) * 1000:.1f} / {max(lat) * 1000:.1f} ms |"
        if lat else "| 最快 / 最慢 | - |",
        f"| 生成 token 數 | {gen_tokens} |",
        f"| 生成吞吐量 | {throughput:.1f} token/s（批次 {meta['batch_size']}） |",
        f"| 總執行時間 | {duration_sec:.2f}s |",
        f"| 暖機 | {meta['warmup_runs']} 次（{meta['warmup_sec']:.2f}s，不計入統計） |",
        f"| 峰值 VRAM | {meta.get('peak_vram_gb', 0.0):.2f} GB |",
        "",
        "> 評分規則：模型的最終輸出必須**完全等於** 11 個允許標籤之一。",
        "> 任何多餘的解釋、標點、問候語都會被記為 `BACKGROUND`（錯誤）；",
        "> 若是「乾淨但錯誤」的標籤，則記為該標籤，不算 BACKGROUND。",
        ">",
        "> 「修復指標」只額外接受一種形式：合法標籤後面接著 chat template 殘留的",
        "> `</think>` 與同一個標籤的重複（這是 Qwen3.5 內建模板強制插入空思考區塊",
        "> 造成的，不是模型亂答）。兩個數字都列出，避免誤導。",
        "",
        "## 每類別表現",
        "",
        "| 期望標籤 | 筆數 | 正確（修復） | 準確率 | 正確（不修復） | 嚴格命中率 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label in LABELS:
        x = per_label[label]
        lines.append(
            f"| `{label}` | {x['support']} | {x['correct']} | {x['accuracy']:.2f}% "
            f"| {x['strict_correct']} | {x['strict_accuracy']:.2f}% |"
        )

    lines += ["", "## 預測分布", "", "| 預測 | 次數 | 占比 |", "|---|---:|---:|"]
    pred_counter = Counter(r["prediction"] for r in successful)
    for p in ALL_PREDICTIONS:
        c = pred_counter.get(p, 0)
        lines.append(f"| `{p}` | {c} | {pct(c, len(successful)):.2f}% |")

    errors = [r for r in successful if r["prediction"] != r["expected"]]
    lines += [
        "",
        f"## 錯誤 / 非標準輸出（{len(errors)} 筆）",
        "",
        "| # | 期望 | 預測 | 模型原始輸出 | 使用者輸入 |",
        "|---:|---|---|---|---|",
    ]
    for idx, r in enumerate(errors, 1):
        output = (r["final_output"] or "").replace("|", "\\|").replace("\n", "<br>")
        user = r["user"].replace("|", "\\|").replace("\n", "<br>")
        lines.append(f"| {idx} | `{r['expected']}` | `{r['prediction']}` | `{output}` | {user} |")

    if failed_requests:
        lines += ["", "## 失敗的推論", ""]
        for r in results:
            if r["status"] != "OK":
                lines.append(f"- 第 {r['line_no']} 行：`{r['error']}`")

    return "\n".join(lines) + "\n"


def compute_confusion_matrix(results):
    """回傳 (labels, cm)，labels 包含 BACKGROUND（模型吐出非標籤內容時的去處）。"""
    from sklearn.metrics import confusion_matrix

    labels = LABELS + [BACKGROUND]
    y_true = [r["expected"] for r in results]
    y_pred = [r["prediction"] if r["status"] == "OK" else BACKGROUND for r in results]
    return labels, confusion_matrix(y_true, y_pred, labels=labels)


def write_confusion_csv(results, output_path: Path) -> None:
    """混淆矩陣的原始數字（方便貼進報告或做後續統計）。"""
    import csv

    labels, cm = compute_confusion_matrix(results)
    with output_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["expected \\ predicted"] + labels + ["row_total"])
        for label, row in zip(labels, cm):
            counts = [int(v) for v in row]
            writer.writerow([label] + counts + [sum(counts)])


def write_confusion_matrix(results, output_path: Path) -> None:
    """混淆矩陣（圖 + CSV）。CSV 方便直接貼進報告，圖方便一眼看出錯在哪。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import ConfusionMatrixDisplay

    labels, cm = compute_confusion_matrix(results)
    write_confusion_csv(results, output_path.with_suffix(".csv"))

    # 列正規化的版本：每一列總和為 100%，比較容易看出「哪一類被吃掉了」。
    row_totals = cm.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        cm_norm = np.where(row_totals > 0, cm.astype(float) / np.maximum(row_totals, 1) * 100.0, 0.0)
    cm_norm = np.nan_to_num(cm_norm)

    fig_w = max(12, 0.9 * len(labels))
    fig_h = max(10, 0.75 * len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(fig_w * 1.9, fig_h))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels).plot(
        ax=axes[0], xticks_rotation=55, cmap="Blues", colorbar=True, values_format="d")
    axes[0].set_title("Intent Classification Confusion Matrix (counts)")
    ConfusionMatrixDisplay(confusion_matrix=cm_norm, display_labels=labels).plot(
        ax=axes[1], xticks_rotation=55, cmap="Blues", colorbar=True, values_format=".0f")
    axes[1].set_title("Row-normalised (%)")
    for ax in axes:
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Expected")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_accuracy_plot(results, output_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values, strict_values = [], []
    for label in LABELS:
        subset = [r for r in results if r["expected"] == label]
        correct = sum(r["status"] == "OK" and r["prediction"] == label for r in subset)
        strict_correct = sum(
            r["status"] == "OK" and r.get("prediction_strict") == label for r in subset)
        values.append(pct(correct, len(subset)))
        strict_values.append(pct(strict_correct, len(subset)))

    x = range(len(LABELS))
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar([i - 0.2 for i in x], values, width=0.4, label="repaired (main)", color="#4C72B0")
    ax.bar([i + 0.2 for i in x], strict_values, width=0.4, label="strict (no repair)", color="#DD8452")
    ax.set_xticks(list(x))
    ax.set_xticklabels(LABELS, rotation=55)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Per-label Accuracy (Transformers + PyTorch)")
    ax.legend()
    for i, v in enumerate(values):
        ax.text(i - 0.2, min(v + 2, 99), f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_predictions_csv(results, output_path: Path) -> None:
    import csv

    cols = ["index", "line_no", "expected", "prediction", "prediction_strict", "status",
            "latency_sec", "completion_tokens", "prompt_tokens", "truncated",
            "finish_reason", "user", "final_output"]
    with output_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            row = dict(r)
            usage = r.get("usage") or {}
            row["completion_tokens"] = usage.get("completion_tokens", 0)
            row["prompt_tokens"] = usage.get("prompt_tokens", 0)
            writer.writerow(row)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="用 Transformers + PyTorch（不用 llama.cpp）評估意圖分類模型。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    ap.add_argument("--model", required=True,
                    help="HF 模型路徑或 repo id（合併後的 LoRA 模型，或官方 base）")
    ap.add_argument("--dataset", default="", help="測試集 JSONL 路徑")
    ap.add_argument("--output-dir", default="results", help="輸出資料夾")
    ap.add_argument("--label", default="", help="這次實驗的名稱（預設用模型資料夾名）")
    ap.add_argument("--model-class", default="", help="覆寫模型類別名稱（通常不用給）")

    # 提示與解碼
    ap.add_argument("--prompt-mode", choices=["chat", "raw"], default="chat")
    ap.add_argument("--thinking", choices=["off", "on", "default"], default="off")
    ap.add_argument("--max-new-tokens", type=int, default=0,
                    help="0 = thinking off 用 32，thinking on 用 --thinking-max-new-tokens")
    ap.add_argument("--thinking-max-new-tokens", type=int, default=1024)
    ap.add_argument("--max-input-tokens", type=int, default=1024,
                    help="提示最長 token 數，超過就從左邊截掉（0 = 不截）")
    ap.add_argument("--chat-template-file", default="",
                    help="用這個 Jinja 檔覆寫 tokenizer 內建的 chat template")
    ap.add_argument("--batch-size", type=int, default=32, help="一次推論幾筆（A100 40GB 建議 32～64）")
    ap.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    ap.add_argument("--device", default="cuda", help="cuda / cpu")

    # 執行控制
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 筆（0 = 全部）")
    ap.add_argument("--warmup", type=int, default=1, help="正式開始前的暖機次數（0 = 不暖機）")
    ap.add_argument("--probe", action="store_true",
                    help="只印出提示尾端與一筆真實輸出，不跑完整評估（除錯用）")

    args = ap.parse_args(argv)

    if args.batch_size < 1:
        ap.error("--batch-size 必須 >= 1")
    if args.max_new_tokens <= 0:
        # 實測：thinking off 時模型會吐出「標籤 + </think> + 重複標籤」，
        # 8 個 token 會把重複的那次截斷，所以預設給 32 比較安全。
        args.max_new_tokens = (args.thinking_max_new_tokens if args.thinking == "on" else 32)

    return args


def main(argv=None) -> int:
    args = parse_args(argv)

    import torch  # noqa: WPS433

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    dtype = dtype_map[args.dtype]

    dataset_path = Path(args.dataset).resolve() if args.dataset else None
    if dataset_path is None or not dataset_path.exists():
        raise FileNotFoundError(f"找不到評估資料集：{dataset_path}；請用 --dataset 指定。")

    rows = load_dataset(dataset_path)
    if args.limit and args.limit < len(rows):
        rows = rows[: args.limit]
        print(f"[info] --limit 生效：只評估前 {len(rows)} 筆")

    label = args.label.strip() or Path(args.model).name
    dataset_tag = safe_name(dataset_path.stem)
    run_name = f"{label}_{args.prompt_mode}_{args.thinking}_{dataset_tag}"

    # --- 載入模型與 tokenizer -------------------------------------------------
    print(f"=== 載入模型 {args.model}")
    tok = load_tokenizer(args.model)
    if args.chat_template_file:
        tmpl_path = Path(args.chat_template_file)
        tok.chat_template = tmpl_path.read_text(encoding="utf-8")
        print(f"    已用 {tmpl_path.name} 覆寫 chat template")
    if tok.chat_template is None and args.prompt_mode == "chat":
        raise RuntimeError(f"{args.model} 沒有 chat template；請用 --chat-template-file 指定。")
    tok.padding_side = "left"   # 批次解碼必須左填充，否則短句會被 padding 影響

    model = load_model(args.model, dtype, args.device)
    _cls, model_class_name = pick_model_class()
    if args.model_class:
        model_class_name = args.model_class

    device = next(model.parameters()).device
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    print(f"    模型類別 {model_class_name}｜裝置 {device}｜精度 {args.dtype}")

    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        print(f"    載入後 VRAM：可用 {free_b / 1024**3:.1f} GB / 總計 {total_b / 1024**3:.1f} GB")
        if free_b < 6 * 1024 ** 3 and args.batch_size > 8:
            print(f"    [警告] 可用 VRAM 只剩 {free_b / 1024**3:.1f} GB；"
                  f"建議把 --batch-size 調小（目前 {args.batch_size}）以免 OOM。")

    eos_ids = {tok.eos_token_id}
    im_end_id = tok.convert_tokens_to_ids(IM_END)
    if isinstance(im_end_id, int) and im_end_id >= 0:
        eos_ids.add(im_end_id)
    eos_ids.discard(None)
    print(f"    stop token ids = {sorted(eos_ids)}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = out_root / f"{safe_name(run_name)}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"資料集      : {dataset_path}")
    print(f"資料集代號  : {dataset_tag}")
    print(f"筆數        : {len(rows)}")
    print(f"提示模式    : {args.prompt_mode} / thinking={args.thinking} / "
          f"max_new_tokens={args.max_new_tokens}")
    print(f"批次大小    : {args.batch_size}")
    print(f"輸出        : {run_dir}")

    # --- 提示建構 -------------------------------------------------------------
    def build_messages(row):
        return [{"role": "system", "content": row["system"]},
                {"role": "user", "content": row["user"]}]

    def render_prompt(row) -> str:
        if args.prompt_mode == "raw":
            return build_raw_prompt(row["system"], row["user"])
        kwargs = {}
        if args.thinking == "on":
            kwargs["enable_thinking"] = True
        elif args.thinking == "off":
            kwargs["enable_thinking"] = False
        try:
            return tok.apply_chat_template(build_messages(row), tokenize=False,
                                           add_generation_prompt=True, **kwargs)
        except TypeError:
            # 這個版本的模板不吃 enable_thinking；退回不帶參數的呼叫。
            return tok.apply_chat_template(build_messages(row), tokenize=False,
                                           add_generation_prompt=True)

    # 除錯用：先看清楚實際餵給模型什麼，以及模型真實回傳什麼。
    if args.probe:
        row = rows[0]
        prompt = render_prompt(row)
        print("\n=== 實際提示（尾端 600 字元）===")
        print(repr(prompt[-600:]))
        ids = tok(prompt, return_tensors="pt").input_ids.to(device)
        print(f"\n提示 token 數：{ids.shape[-1]}")
        with torch.inference_mode():
            out = model.generate(input_ids=ids, max_new_tokens=args.max_new_tokens,
                                 do_sample=False, pad_token_id=tok.pad_token_id)
        text = tok.decode(out[0][ids.shape[-1]:], skip_special_tokens=False)
        print("\n=== 一筆真實輸出（原始）===")
        print(repr(text))
        final, strict = extract_answer(text)
        print("解析後 final :", repr(final))
        print("解析後 strict:", repr(strict))
        print(f"(probe 輸出資料夾：{run_dir})")
        (run_dir / "probe.txt").write_text(
            f"prompt_tail:\n{repr(prompt[-600:])}\n\nraw_output:\n{repr(text)}\n"
            f"\nfinal: {final!r}\nstrict: {strict!r}\n", encoding="utf-8")
        return 0

    # --- 暖機 ----------------------------------------------------------------
    warmup_sec = 0.0
    if args.warmup > 0:
        row = rows[0]
        t0 = time.perf_counter()
        for _ in range(args.warmup):
            ids = tok(render_prompt(row), return_tensors="pt").input_ids.to(device)
            with torch.inference_mode():
                model.generate(input_ids=ids, max_new_tokens=args.max_new_tokens,
                               do_sample=False, pad_token_id=tok.pad_token_id)
        warmup_sec = time.perf_counter() - t0
        print(f"[warmup] {args.warmup} 次，耗時 {warmup_sec:.2f}s（不計入延遲統計）")

    # --- 逐批推論 -------------------------------------------------------------
    def generate_batch(batch_rows, batch_prompts):
        """回傳 [(text, prompt_tokens, completion_tokens, finish_reason, truncated), ...]。

        重要（這個坑會讓分數整個壞掉）
        ------------------------------
        `generate()` 在左填充時，是把**新的 token 接在「填補後的整齊長度」之後**
        （`generated.shape[1] == padded_len + new_tokens`），
        所以每一列的新 token 一律從 `enc["input_ids"].shape[1]` 開始，
        **不能**用「該列真正的提示長度」去切——那會切到別的列的內容
        （短句會切到自己的提示尾巴，長句會切到鄰居的輸出），
        結果就是一堆看起來像「模型在續寫使用者訊息」的鬼東西。
        """
        enc = tok(batch_prompts, return_tensors="pt", padding=True,
                  truncation=bool(args.max_input_tokens),
                  max_length=args.max_input_tokens or None).to(device)
        prompt_lens = enc["attention_mask"].sum(dim=1).tolist()
        padded_len = int(enc["input_ids"].shape[1])

        with torch.inference_mode():
            generated = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )

        # 所有列的新 token 都從 padded_len 開始（左填充時 padding 在左邊，
        # 新 token 接在所有列的同一欄之後）。
        new_tokens = generated[:, padded_len:]

        out = []
        for i in range(new_tokens.shape[0]):
            ids = new_tokens[i]
            # 逐 token 找出第一個停止 token，順便把真正的生成長度記下來。
            stop_pos = None
            id_list = ids.tolist()
            for pos, tid in enumerate(id_list):
                if tid in eos_ids:
                    stop_pos = pos
                    break
            if stop_pos is not None:
                ids = ids[:stop_pos]
                finish_reason, truncated = "stop", False
            else:
                finish_reason, truncated = "length", True

            text = tok.decode(ids, skip_special_tokens=False)
            # 保險起見：解碼字串裡若還留著字面的停止標記，一樣切掉。
            cut = len(text)
            for literal in (IM_END, EOT_TEXT):
                pos = text.find(literal)
                if pos != -1:
                    cut = min(cut, pos)
            trimmed = text[:cut]

            # 實際生成的 token 數（不含停止 token 之後的部分）。
            completion = len(tok(trimmed)["input_ids"]) if trimmed else 0
            out.append((trimmed, int(prompt_lens[i]), completion,
                        finish_reason, truncated))
        return out

    started = time.perf_counter()
    results: list[dict] = []
    latencies: list[float] = []
    total_batches = (len(rows) + args.batch_size - 1) // args.batch_size

    for b_idx in range(total_batches):
        batch = rows[b_idx * args.batch_size: (b_idx + 1) * args.batch_size]
        prompts = [render_prompt(r) for r in batch]
        t0 = time.perf_counter()
        try:
            generated = generate_batch(batch, prompts)
            error = ""
        except Exception as exc:  # noqa: BLE001 - 記錄下來，不讓整組實驗中斷
            generated = [("", 0, 0, "error", False)] * len(batch)
            error = repr(exc)
        batch_sec = time.perf_counter() - t0
        per_item = batch_sec / max(1, len(batch))

        for row, (text, ptok, ctok, finish, truncated) in zip(batch, generated):
            if error:
                prediction, prediction_strict = BACKGROUND, BACKGROUND
                status, final_output = "INFER_ERROR", ""
            else:
                final_text, strict_text = extract_answer(text)
                prediction, _ = classify_output(final_text)
                prediction_strict, _ = classify_output(strict_text)
                status, final_output = "OK", final_text

            idx = len(results) + 1
            results.append({
                "index": idx,
                "line_no": row["line_no"],
                "user": row["user"],
                "expected": row["expected"],
                "prediction": prediction,
                "prediction_strict": prediction_strict,
                "status": status,
                "error": error,
                "final_output": final_output,
                "raw_output": text,
                "finish_reason": finish,
                "truncated": bool(truncated),
                "latency_sec": per_item,
                "batch_index": b_idx,
                "batch_sec": batch_sec,
                "model": args.model,
                "usage": {"prompt_tokens": ptok, "completion_tokens": ctok,
                          "total_tokens": ptok + ctok},
                "config": {
                    "prompt_mode": args.prompt_mode,
                    "thinking": args.thinking,
                    "max_new_tokens": args.max_new_tokens,
                    "batch_size": args.batch_size,
                    "dtype": args.dtype,
                },
            })
            latencies.append(per_item)
            marker = "O" if status == "OK" and prediction == row["expected"] else "X"
            print(f"[{idx:4d}/{len(rows)}] {marker} expected={row['expected']:<18} "
                  f"predicted={prediction:<18} {per_item:6.3f}s output={final_output[:60]!r}",
                  flush=True)

        print(f"    -- 批次 {b_idx + 1}/{total_batches}：{batch_sec:.2f}s "
              f"（{len(batch)} 筆，{per_item * 1000:.1f} ms/筆）", flush=True)

    duration = time.perf_counter() - started
    peak_vram_gb = (torch.cuda.max_memory_allocated() / 1024 ** 3) if torch.cuda.is_available() else 0.0

    # --- 指標 ---------------------------------------------------------------
    total = len(results)
    ok_results = [r for r in results if r["status"] == "OK"]
    correct = sum(r["status"] == "OK" and r["prediction"] == r["expected"] for r in results)
    correct_strict = sum(
        r["status"] == "OK" and r.get("prediction_strict") == r["expected"] for r in results)
    background = sum(r["prediction"] == BACKGROUND for r in results)

    def usage_sum(field):
        return sum(int((r.get("usage") or {}).get(field, 0)) for r in ok_results)

    meta = {
        "label": label,
        "model_name": Path(args.model).name or args.model,
        "model_path": str(args.model),
        "model_class": model_class_name,
        "class": "fine-tuned" if label.startswith(("ft", "finetuned")) else
                 ("reference" if label.startswith(("official", "base")) else "other"),
        "backend": "transformers + pytorch（無 llama.cpp、無 GGUF、無量化）",
        "device": str(device),
        "dtype": args.dtype,
        "dataset": str(dataset_path),
        "dataset_tag": dataset_tag,
        "total_cases": total,
        "prompt_mode": args.prompt_mode,
        "thinking": args.thinking,
        "max_new_tokens": args.max_new_tokens,
        "max_input_tokens": args.max_input_tokens,
        "batch_size": args.batch_size,
        "chat_template_file": args.chat_template_file,
        "limit": args.limit,
        "warmup_runs": args.warmup,
        "warmup_sec": warmup_sec,
        "allowed_labels": LABELS,
        "prediction_classes_for_confusion_matrix": ALL_PREDICTIONS,
    }
    meta.update({
        "exact_correct": correct,
        "accuracy_percent": pct(correct, total),
        "accuracy_percent_strict": pct(correct_strict, total),
        "exact_correct_strict": correct_strict,
        "repaired_by_template_fix": sum(
            1 for r in ok_results if r.get("prediction") != r.get("prediction_strict")),
        "accuracy_percent_on_success": pct(correct, len(ok_results)),
        "background_count": background,
        "non_label_outputs": background,
        "truncated_outputs": sum(1 for r in ok_results if r["truncated"]),
        "inference_failures": total - len(ok_results),
        "runtime_seconds": duration,
        "latency_ms_mean": (sum(latencies) / len(latencies) * 1000) if latencies else 0.0,
        "latency_ms_p50": percentile(latencies, 0.5) * 1000,
        "latency_ms_p90": percentile(latencies, 0.9) * 1000,
        "latency_ms_p95": percentile(latencies, 0.95) * 1000,
        "latency_ms_p99": percentile(latencies, 0.99) * 1000,
        "latency_ms_min": (min(latencies) * 1000) if latencies else 0.0,
        "latency_ms_max": (max(latencies) * 1000) if latencies else 0.0,
        "prompt_tokens_total": usage_sum("prompt_tokens"),
        "completion_tokens_total": usage_sum("completion_tokens"),
        "throughput_tokens_per_sec": (usage_sum("completion_tokens") / duration) if duration > 0 else 0.0,
        "peak_vram_gb": peak_vram_gb,
    })

    # --- 輸出 ---------------------------------------------------------------
    # 健全性檢查：一組實驗的生成 token 總數不可能超過 筆數 × max_new_tokens。
    # 超過就代表解碼有問題（例如批次切片寫錯），這種分數不能留。
    _budget = total * args.max_new_tokens
    if meta["completion_tokens_total"] > _budget:
        raise RuntimeError(
            f"解碼健全性檢查失敗：生成 {meta['completion_tokens_total']} 個 token，"
            f"但上限只有 {_budget}（{total} 筆 × max_new_tokens={args.max_new_tokens}）。"
            f"這代表批次解碼的切片位置錯了（新 token 必須從 "
            f"enc['input_ids'].shape[1] 開始，不是從每一列真正的提示長度）。"
            f"請確認使用的是最新版的 eval_transformers_intent.py。")

    with (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    (run_dir / "report.md").write_text(
        build_markdown(results, meta, duration, latencies), encoding="utf-8")

    txt = (
        f"label: {label}\n"
        f"model: {args.model}\n"
        f"model_class: {model_class_name}\n"
        f"device: {device} ({args.dtype})\n"
        f"prompt_mode: {args.prompt_mode}\n"
        f"thinking: {args.thinking}\n"
        f"dataset: {dataset_path}\n"
        f"dataset_tag: {dataset_tag}\n"
        f"total: {total}\n"
        f"correct (repaired): {correct}\n"
        f"accuracy (repaired): {pct(correct, total):.2f}%\n"
        f"correct (strict, no repair): {correct_strict}\n"
        f"accuracy (strict): {pct(correct_strict, total):.2f}%\n"
        f"repaired by template fix: {meta['repaired_by_template_fix']}\n"
        f"background (non-label): {background}\n"
        f"truncated: {meta['truncated_outputs']}\n"
        f"inference failures: {meta['inference_failures']}\n"
        f"latency mean/p50/p95 (ms): {meta['latency_ms_mean']:.1f} / "
        f"{meta['latency_ms_p50']:.1f} / {meta['latency_ms_p95']:.1f}\n"
        f"throughput (tok/s): {meta['throughput_tokens_per_sec']:.1f}\n"
        f"peak VRAM (GB): {peak_vram_gb:.2f}\n"
        f"runtime (s): {duration:.2f}\n"
    )
    (run_dir / "summary.txt").write_text(txt, encoding="utf-8")
    (run_dir / "metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    write_predictions_csv(results, run_dir / "predictions.csv")
    write_confusion_matrix(results, run_dir / "confusion_matrix.png")
    write_accuracy_plot(results, run_dir / "per_label_accuracy.png")

    # 給 notebook 用的單列摘要，方便直接彙總成一張大表。
    (out_root / f"summary_{safe_name(run_name)}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print()
    print("=" * 78)
    print(f"{label} | {args.prompt_mode} | thinking={args.thinking} | dataset={dataset_tag}")
    print(f"準確率（修復模板畸形）：{pct(correct, total):.2f}%  ({correct}/{total})")
    print(f"嚴格命中率（不修復）  ：{pct(correct_strict, total):.2f}%  ({correct_strict}/{total})")
    print(f"靠修復才命中的筆數    ：{meta['repaired_by_template_fix']}")
    print(f"非標籤輸出            ：{background}  截斷：{meta['truncated_outputs']}  "
          f"失敗：{meta['inference_failures']}")
    print(f"延遲 mean/p50/p95     ：{meta['latency_ms_mean']:.1f} / "
          f"{meta['latency_ms_p50']:.1f} / {meta['latency_ms_p95']:.1f} ms")
    print(f"生成吞吐量            ：{meta['throughput_tokens_per_sec']:.1f} token/s")
    print(f"峰值 VRAM             ：{peak_vram_gb:.2f} GB")
    print(f"報告：{(run_dir / 'report.md').resolve()}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
