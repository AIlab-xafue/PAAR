import json
import math
import os
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score

LABEL2ID = {"down": 0, "neutral": 1, "up": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
LABEL_ORDER = ["down", "neutral", "up"]
FINANCE_KEYWORDS = [
    "回购", "增持", "减持", "分红", "派息", "业绩预增", "业绩预减", "业绩预亏", "扭亏", "亏损", "盈利",
    "重组", "并购", "收购", "投资", "中标", "合同", "诉讼", "仲裁", "处罚", "停牌", "复牌", "质押",
    "解除质押", "担保", "违规", "问询函", "年报", "半年报", "三季报", "一季报", "股权激励", "回售",
]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def ensure_dir(path: str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_dataset(data_path: str) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    required = [
        "stock_id", "trade_date", "open", "high", "low", "close", "volume", "amount",
        "close_t1", "ret_t1", "label_3c", "disclosure_fulltext", "pdf_count", "need_ocr_count",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV 缺少必要列: {missing}")

    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values(["trade_date", "stock_id"]).reset_index(drop=True)

    df["disclosure_fulltext"] = df["disclosure_fulltext"].fillna("")
    df["pdf_count"] = pd.to_numeric(df["pdf_count"], errors="coerce").fillna(0).astype(int)
    df["need_ocr_count"] = pd.to_numeric(df["need_ocr_count"], errors="coerce").fillna(0).astype(int)
    df["has_text"] = (df["disclosure_fulltext"].str.len() > 0).astype(int)
    df["ocr_ratio"] = np.where(df["pdf_count"] > 0, df["need_ocr_count"] / df["pdf_count"], 0.0)
    df["text_len"] = df["disclosure_fulltext"].str.len()
    df["keyword_hits"] = df["disclosure_fulltext"].fillna("").apply(count_finance_keywords)
    df["label_id"] = df["label_3c"].map(LABEL2ID)
    if df["label_id"].isna().any():
        bad = sorted(df.loc[df["label_id"].isna(), "label_3c"].unique().tolist())
        raise ValueError(f"发现未知标签: {bad}")
    df["label_id"] = df["label_id"].astype(int)
    return df


def time_split_by_global_date(
    df: pd.DataFrame, train_ratio: float = 0.7, val_ratio: float = 0.1, test_ratio: float = 0.2
) -> Dict[str, pd.Series]:
    total = train_ratio + val_ratio + test_ratio
    if not math.isclose(total, 1.0, rel_tol=1e-6):
        raise ValueError("train_ratio + val_ratio + test_ratio 必须等于 1")

    unique_dates = sorted(df["trade_date"].dropna().unique())
    n_dates = len(unique_dates)
    train_end = int(n_dates * train_ratio)
    val_end = int(n_dates * (train_ratio + val_ratio))
    train_dates = set(unique_dates[:train_end])
    val_dates = set(unique_dates[train_end:val_end])
    test_dates = set(unique_dates[val_end:])

    splits = {
        "train": df["trade_date"].isin(train_dates),
        "val": df["trade_date"].isin(val_dates),
        "test": df["trade_date"].isin(test_dates),
    }
    if splits["train"].sum() == 0 or splits["val"].sum() == 0 or splits["test"].sum() == 0:
        raise ValueError("切分后某个集合为空，请检查数据规模或切分比例")
    return splits


def summarize_split(df: pd.DataFrame, mask: pd.Series) -> Dict[str, object]:
    sub = df.loc[mask]
    label_dist = sub["label_3c"].value_counts(normalize=True).sort_index().to_dict()
    return {
        "n_rows": int(len(sub)),
        "n_dates": int(sub["trade_date"].nunique()),
        "date_min": str(sub["trade_date"].min().date()),
        "date_max": str(sub["trade_date"].max().date()),
        "label_distribution": label_dist,
        "has_text_ratio": float(sub["has_text"].mean()),
    }


def save_json(obj: Dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def clean_text(text: str) -> str:
    text = str(text or "")
    text = text.replace("\u3000", " ")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"第\s*\d+\s*页\s*共\s*\d+\s*页", " ", text)
    text = re.sub(r"公告编号[:：]?\s*[A-Za-z0-9\-]+", " ", text)
    text = re.sub(r"本公司及董事会全体成员保证信息披露的内容真实、准确、完整[^。；]*[。；]", " ", text)
    text = re.sub(r"特此公告[。；]?", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def head_tail_truncate(text: str, head_chars: int = 1500, tail_chars: int = 1500) -> str:
    text = clean_text(text)
    if len(text) <= head_chars + tail_chars:
        return text
    return text[:head_chars] + " [SEP] " + text[-tail_chars:]


def split_into_blocks(text: str, min_block_chars: int = 50) -> List[str]:
    text = clean_text(text)
    if not text:
        return []
    blocks = re.split(r"(?:\n{2,}|。|；|!|！|\?|？)", text)
    out = []
    for b in blocks:
        b = b.strip()
        if len(b) >= min_block_chars:
            out.append(b)
    if not out and text:
        out = [text[i : i + 200] for i in range(0, len(text), 200)]
    return out


def count_finance_keywords(text: str) -> int:
    text = str(text or "")
    return sum(text.count(k) for k in FINANCE_KEYWORDS)


def evidence_select(text: str, top_k_blocks: int = 6, prefer_title: str = "") -> str:
    title = clean_text(prefer_title)
    blocks = split_into_blocks(text)
    if not blocks:
        return ""

    title_tokens = set(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]+", title)) if title else set()
    scored = []
    for idx, block in enumerate(blocks):
        block_len = len(block)
        kw = count_finance_keywords(block)
        pos_bonus = max(0, 1.0 - idx / max(len(blocks), 1))
        length_bonus = min(block_len / 300.0, 1.0)
        overlap = 0
        if title_tokens:
            block_tokens = set(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]+", block))
            overlap = len(title_tokens & block_tokens)
        score = 2.0 * kw + 1.5 * overlap + 1.0 * pos_bonus + 0.5 * length_bonus
        scored.append((score, idx, block))
    scored.sort(key=lambda x: (-x[0], x[1]))
    selected = [x[2] for x in scored[:top_k_blocks]]
    return " [EVID] ".join(selected)


def build_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1, 2],
            target_names=LABEL_ORDER,
            digits=4,
            output_dict=True,
            zero_division=0,
        ),
    }
    return metrics


def save_report(metrics: Dict[str, object], path_txt: str) -> None:
    report_txt = classification_report_from_dict(metrics["classification_report"])
    with open(path_txt, "w", encoding="utf-8") as f:
        f.write(report_txt)
        f.write("\n\n")
        f.write(f"accuracy={metrics['accuracy']:.4f}\n")
        f.write(f"macro_f1={metrics['macro_f1']:.4f}\n")
        f.write(f"balanced_accuracy={metrics['balanced_accuracy']:.4f}\n")


def classification_report_from_dict(report: Dict[str, Dict[str, float]]) -> str:
    rows = []
    header = f"{'label':<12}{'precision':>10}{'recall':>10}{'f1-score':>10}{'support':>10}"
    rows.append(header)
    rows.append("-" * len(header))
    for label in LABEL_ORDER + ["macro avg", "weighted avg"]:
        if label not in report:
            continue
        r = report[label]
        rows.append(
            f"{label:<12}{r.get('precision', 0):>10.4f}{r.get('recall', 0):>10.4f}{r.get('f1-score', 0):>10.4f}{int(r.get('support', 0)):>10}"
        )
    return "\n".join(rows)


def entropy_from_probs(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    probs = np.clip(probs, eps, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    return -(probs * np.log(probs)).sum(axis=1)


def maybe_get_title_col(df: pd.DataFrame) -> str:
    for cand in ["title_concat", "ann_title", "title", "disclosure_title"]:
        if cand in df.columns:
            return cand
    return ""
