from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score

from common import clean_text, evidence_select, maybe_get_title_col

LABEL2ID = {"down": 0, "neutral": 1, "up": 2}
LABEL_ORDER = ["down", "neutral", "up"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TF-IDF text baseline for stock trend classification.")
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--text_mode", type=str, default="headtail", choices=["head", "tail", "headtail", "full", "evidence"])
    parser.add_argument("--max_chars", type=int, default=1200)
    parser.add_argument("--top_k_blocks", type=int, default=6)
    parser.add_argument("--analyzer", type=str, default="char", choices=["char", "word"])
    parser.add_argument("--ngram_min", type=int, default=3)
    parser.add_argument("--ngram_max", type=int, default=5)
    parser.add_argument("--min_df", type=int, default=3)
    parser.add_argument("--max_features", type=int, default=180000)
    parser.add_argument("--c_value", type=float, default=2.0)
    parser.add_argument("--train_end_date", type=str, default="2025-09-10")
    parser.add_argument("--val_end_date", type=str, default="2025-10-22")
    parser.add_argument("--train_only_has_text", action="store_true")
    parser.add_argument("--keep_no_text_uniform", action="store_true")
    return parser.parse_args()


def ensure_dir(path: str) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def normalize_text(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).replace("\x00", " ").strip()


def build_text(text: str, max_chars: int, mode: str, title: str = "", top_k_blocks: int = 6) -> str:
    text = normalize_text(text)
    title = clean_text(title)
    if not text:
        return "[NO_TEXT]"

    if mode == "evidence":
        evidence = evidence_select(text, top_k_blocks=top_k_blocks, prefer_title=title)
        parts = []
        if title:
            parts.append("[TITLE] " + title)
        if evidence:
            parts.append("[BODY] " + evidence)
        merged = " ".join(parts).strip()
        return merged[:max_chars] if merged else "[NO_TEXT]"

    if mode == "full":
        return text[:max_chars]
    if len(text) <= max_chars:
        return text
    if mode == "head":
        return text[:max_chars]
    if mode == "tail":
        return text[-max_chars:]
    half = max_chars // 2
    return text[:half] + " [SEP_TEXT] " + text[-half:]


def map_label(v):
    if pd.isna(v):
        return None
    s = str(v).strip().lower()
    if s in LABEL2ID:
        return LABEL2ID[s]
    raise ValueError(f"Unrecognized label_3c: {v}")


def load_and_split(data_path: str, train_end_date: str, val_end_date: str):
    df = pd.read_csv(data_path)
    required = ["stock_id", "trade_date", "label_3c", "disclosure_fulltext"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values(["trade_date", "stock_id"]).reset_index(drop=True)
    df["disclosure_fulltext"] = df["disclosure_fulltext"].fillna("").astype(str)
    df["has_text"] = (df["disclosure_fulltext"].str.len() > 0).astype(int)
    df["label_id"] = df["label_3c"].apply(map_label)
    df = df[df["label_id"].notna()].copy()
    df["label_id"] = df["label_id"].astype(int)

    train_end = pd.to_datetime(train_end_date)
    val_end = pd.to_datetime(val_end_date)
    train_df = df[df["trade_date"] <= train_end].copy()
    val_df = df[(df["trade_date"] > train_end) & (df["trade_date"] <= val_end)].copy()
    test_df = df[df["trade_date"] > val_end].copy()
    return train_df, val_df, test_df


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_down": float(f1_score(y_true, y_pred, labels=[0], average="macro", zero_division=0)),
        "f1_neutral": float(f1_score(y_true, y_pred, labels=[1], average="macro", zero_division=0)),
        "f1_up": float(f1_score(y_true, y_pred, labels=[2], average="macro", zero_division=0)),
    }


def classification_report_text(y_true: np.ndarray, y_pred: np.ndarray) -> str:
    return classification_report(y_true, y_pred, target_names=LABEL_ORDER, digits=4, zero_division=0)


def fill_all_rows_predictions(full_df: pd.DataFrame, sub_df: pd.DataFrame, probs_sub: np.ndarray, keep_no_text_uniform: bool) -> pd.DataFrame:
    out = full_df[["stock_id", "trade_date", "label_id", "label_3c", "has_text"]].copy().reset_index(drop=True)
    out["p_down"] = np.nan
    out["p_neutral"] = np.nan
    out["p_up"] = np.nan

    sub_key = sub_df[["stock_id", "trade_date"]].copy()
    sub_key["idx_sub"] = np.arange(len(sub_key))
    merged = out.merge(sub_key, on=["stock_id", "trade_date"], how="left")
    has_pred = merged["idx_sub"].notna().values
    idx_sub = merged.loc[has_pred, "idx_sub"].astype(int).values
    out.loc[has_pred, "p_down"] = probs_sub[idx_sub, 0]
    out.loc[has_pred, "p_neutral"] = probs_sub[idx_sub, 1]
    out.loc[has_pred, "p_up"] = probs_sub[idx_sub, 2]

    missing_pred = out["p_down"].isna().values
    if keep_no_text_uniform:
        out.loc[missing_pred, ["p_down", "p_neutral", "p_up"]] = 1.0 / 3.0
    else:
        out.loc[missing_pred, "p_down"] = 0.0
        out.loc[missing_pred, "p_neutral"] = 1.0
        out.loc[missing_pred, "p_up"] = 0.0

    out["label_true"] = out["label_id"].astype(int)
    out["label_pred"] = out[["p_down", "p_neutral", "p_up"]].values.argmax(axis=1).astype(int)
    return out


def save_prediction_outputs(prefix: str, full_df: pd.DataFrame, sub_df: pd.DataFrame, probs_sub: np.ndarray, outdir: Path, keep_no_text_uniform: bool):
    pred_sub = probs_sub.argmax(axis=1)
    sub_metrics = compute_metrics(sub_df["label_id"].to_numpy(dtype=np.int64), pred_sub)
    report_sub = classification_report_text(sub_df["label_id"].to_numpy(dtype=np.int64), pred_sub)

    all_pred_df = fill_all_rows_predictions(full_df, sub_df, probs_sub, keep_no_text_uniform=keep_no_text_uniform)
    y_all = all_pred_df["label_true"].to_numpy(dtype=np.int64)
    pred_all = all_pred_df["label_pred"].to_numpy(dtype=np.int64)
    all_metrics = compute_metrics(y_all, pred_all)
    report_all = classification_report_text(y_all, pred_all)

    save_df = all_pred_df[["stock_id", "trade_date", "label_true", "label_pred", "p_down", "p_neutral", "p_up"]].copy()
    save_df["trade_date"] = pd.to_datetime(save_df["trade_date"]).dt.strftime("%Y-%m-%d")
    save_df.to_csv(outdir / f"{prefix}_predictions.csv", index=False, encoding="utf-8-sig")

    with open(outdir / f"{prefix}_classification_report.txt", "w", encoding="utf-8") as f:
        f.write("[all_days]\n")
        f.write(report_all)
        f.write("\n\n[text_present_only]\n")
        f.write(report_sub)

    with open(outdir / f"{prefix}_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"all_days": all_metrics, "text_present_only": sub_metrics}, f, ensure_ascii=False, indent=2)
    return all_metrics, sub_metrics


def main() -> None:
    args = parse_args()
    outdir = ensure_dir(args.output_dir)
    train_df, val_df, test_df = load_and_split(args.data_path, args.train_end_date, args.val_end_date)

    title_col = ""
    for frame in (train_df, val_df, test_df):
        title_col = maybe_get_title_col(frame)
        if title_col:
            break

    for df in (train_df, val_df, test_df):
        if title_col and title_col in df.columns:
            titles = df[title_col].fillna("").astype(str)
        else:
            titles = pd.Series([""] * len(df), index=df.index)
        df["text_input"] = [
            build_text(text, max_chars=args.max_chars, mode=args.text_mode, title=title, top_k_blocks=args.top_k_blocks)
            for text, title in zip(df["disclosure_fulltext"].tolist(), titles.tolist())
        ]

    train_sub_df = train_df[train_df["has_text"] == 1].copy() if args.train_only_has_text else train_df.copy()
    val_sub_df = val_df[val_df["has_text"] == 1].copy() if args.train_only_has_text else val_df.copy()
    test_sub_df = test_df[test_df["has_text"] == 1].copy() if args.train_only_has_text else test_df.copy()
    if len(train_sub_df) == 0 or len(val_sub_df) == 0 or len(test_sub_df) == 0:
        raise ValueError("Text samples are empty after filtering.")

    model = PipelineWrapper(
        analyzer=args.analyzer,
        ngram_min=args.ngram_min,
        ngram_max=args.ngram_max,
        min_df=args.min_df,
        max_features=args.max_features,
        c_value=args.c_value,
    )
    model.fit(train_sub_df["text_input"].tolist(), train_sub_df["label_id"].tolist())

    val_probs = model.predict_proba(val_sub_df["text_input"].tolist())
    test_probs = model.predict_proba(test_sub_df["text_input"].tolist())
    val_metrics_all, val_metrics_text_only = save_prediction_outputs(
        "val",
        val_df,
        val_sub_df,
        val_probs,
        outdir,
        keep_no_text_uniform=args.keep_no_text_uniform,
    )
    test_metrics_all, test_metrics_text_only = save_prediction_outputs(
        "test",
        test_df,
        test_sub_df,
        test_probs,
        outdir,
        keep_no_text_uniform=args.keep_no_text_uniform,
    )

    summary = {
        "model": "tfidf_logreg",
        "text_mode": args.text_mode,
        "max_chars": args.max_chars,
        "analyzer": args.analyzer,
        "ngram_range": [args.ngram_min, args.ngram_max],
        "min_df": args.min_df,
        "max_features": args.max_features,
        "c_value": args.c_value,
        "train_only_has_text": bool(args.train_only_has_text),
        "keep_no_text_uniform": bool(args.keep_no_text_uniform),
        "train_samples_all": int(len(train_df)),
        "val_samples_all": int(len(val_df)),
        "test_samples_all": int(len(test_df)),
        "train_samples_text_present": int(len(train_sub_df)),
        "val_samples_text_present": int(len(val_sub_df)),
        "test_samples_text_present": int(len(test_sub_df)),
        "val_metrics_all_days": val_metrics_all,
        "val_metrics_text_present_only": val_metrics_text_only,
        "test_metrics_all_days": test_metrics_all,
        "test_metrics_text_present_only": test_metrics_text_only,
    }
    with open(outdir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(outdir / "classification_report.txt", "w", encoding="utf-8") as fw, open(outdir / "test_classification_report.txt", "r", encoding="utf-8") as fr:
        fw.write(fr.read())

    print("[OK] TF-IDF text baseline complete")
    print("Val all-days macro-F1:", round(val_metrics_all["macro_f1"], 4))
    print("Val text-present-only macro-F1:", round(val_metrics_text_only["macro_f1"], 4))
    print("Test all-days macro-F1:", round(test_metrics_all["macro_f1"], 4))
    print("Test text-present-only macro-F1:", round(test_metrics_text_only["macro_f1"], 4))
    print("Output dir:", outdir)


class PipelineWrapper:
    def __init__(self, analyzer: str, ngram_min: int, ngram_max: int, min_df: int, max_features: int, c_value: float):
        self.vectorizer = TfidfVectorizer(
            analyzer=analyzer,
            ngram_range=(ngram_min, ngram_max),
            min_df=min_df,
            max_features=max_features,
            sublinear_tf=True,
        )
        self.classifier = LogisticRegression(
            max_iter=2000,
            C=c_value,
            class_weight="balanced",
            solver="saga",
            n_jobs=-1,
        )

    def fit(self, texts, labels) -> None:
        x = self.vectorizer.fit_transform(texts)
        self.classifier.fit(x, labels)

    def predict_proba(self, texts) -> np.ndarray:
        x = self.vectorizer.transform(texts)
        return self.classifier.predict_proba(x)


if __name__ == "__main__":
    main()
