# -*- coding: utf-8 -*-
"""
动态门控融合 v2
支持：
1) 更大的 gate scale 搜索范围
2) 多随机种子
3) 消融实验
4) 更完整的输出

示例：
python src\train_dynamic_gated_fusion_v2.py ^
  --data_path "D:\project_gujia\dataset_2025_base.csv" ^
  --price_pred_dir outputs\b1 ^
  --text_pred_dir outputs\a6_evidence ^
  --output_dir outputs\c2_dynamic_gate_seed42 ^
  --seed 42 ^
  --feature_mode full ^
  --scale_max 3.0 ^
  --scale_step 0.1
"""

import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


LABEL2ID = {"down": 0, "neutral": 1, "up": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
LABEL_ORDER = ["down", "neutral", "up"]
KEY_COLS = ["stock_id", "trade_date"]

FINANCE_KEYWORDS = [
    "回购", "增持", "减持", "分红", "派息", "业绩预增", "业绩预减", "业绩预亏", "扭亏", "亏损", "盈利",
    "重组", "并购", "收购", "投资", "中标", "合同", "诉讼", "仲裁", "处罚", "停牌", "复牌", "质押",
    "解除质押", "担保", "违规", "问询函", "年报", "半年报", "三季报", "一季报", "股权激励", "回售",
]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)


def ensure_dir(path: str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj: Dict, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def count_finance_keywords(text: str) -> int:
    text = str(text or "")
    return sum(text.count(k) for k in FINANCE_KEYWORDS)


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
    df["keyword_hits"] = df["disclosure_fulltext"].apply(count_finance_keywords)
    df["label_id"] = df["label_3c"].map(LABEL2ID).astype(int)
    df["log_volume"] = np.log1p(df["volume"])
    df["log_amount"] = np.log1p(df["amount"])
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
    return splits


def build_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    return {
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


def report_text(metrics: Dict[str, object]) -> str:
    report = metrics["classification_report"]
    lines = []
    header = f"{'label':<12}{'precision':>10}{'recall':>10}{'f1-score':>10}{'support':>10}"
    lines.append(header)
    lines.append("-" * len(header))
    for label in LABEL_ORDER + ["macro avg", "weighted avg"]:
        if label not in report:
            continue
        row = report[label]
        lines.append(
            f"{label:<12}{row.get('precision', 0):>10.4f}{row.get('recall', 0):>10.4f}{row.get('f1-score', 0):>10.4f}{int(row.get('support', 0)):>10}"
        )
    lines.append("")
    lines.append(f"accuracy={metrics['accuracy']:.4f}")
    lines.append(f"macro_f1={metrics['macro_f1']:.4f}")
    lines.append(f"balanced_accuracy={metrics['balanced_accuracy']:.4f}")
    return "\n".join(lines)


def save_report(metrics: Dict[str, object], path_txt: Path) -> None:
    with open(path_txt, "w", encoding="utf-8") as f:
        f.write(report_text(metrics))


def entropy_from_probs(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    probs = np.clip(probs, eps, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    return -(probs * np.log(probs)).sum(axis=1)


def detect_prob_cols(df: pd.DataFrame) -> List[str]:
    candidates = [
        ["p_down", "p_neutral", "p_up"],
        ["prob_down", "prob_neutral", "prob_up"],
    ]
    for cols in candidates:
        if all(c in df.columns for c in cols):
            return cols
    raise ValueError(f"未识别到概率列，当前列为: {df.columns.tolist()}")


def load_pred_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"找不到预测文件: {path}")
    df = pd.read_csv(path)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df


def standardize_pred_df(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    prob_cols = detect_prob_cols(df)
    rename_map = {
        prob_cols[0]: f"p_down_{prefix}",
        prob_cols[1]: f"p_neutral_{prefix}",
        prob_cols[2]: f"p_up_{prefix}",
    }
    out = df[KEY_COLS + list(rename_map.keys())].copy().rename(columns=rename_map)
    return out


def merge_preds(raw_df: pd.DataFrame, price_df: pd.DataFrame, text_df: pd.DataFrame) -> pd.DataFrame:
    base_cols = [
        "stock_id", "trade_date", "label_id", "label_3c", "has_text", "text_len", "keyword_hits",
        "pdf_count", "need_ocr_count", "ocr_ratio", "open", "high", "low", "close", "volume",
        "amount", "log_volume", "log_amount",
    ]
    base = raw_df[base_cols].copy()
    price_tmp = standardize_pred_df(price_df, "price")
    text_tmp = standardize_pred_df(text_df, "text")

    out = base.merge(price_tmp, on=KEY_COLS, how="inner")
    out = out.merge(text_tmp, on=KEY_COLS, how="left")

    for c in ["p_down_text", "p_neutral_text", "p_up_text"]:
        if c not in out.columns:
            out[c] = np.nan
        out[c] = out[c].fillna(1.0 / 3.0)

    return out


def add_meta_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    price_probs = out[["p_down_price", "p_neutral_price", "p_up_price"]].values
    text_probs = out[["p_down_text", "p_neutral_text", "p_up_text"]].values

    out["pred_price"] = price_probs.argmax(axis=1)
    out["pred_text"] = text_probs.argmax(axis=1)

    out["price_conf"] = price_probs.max(axis=1)
    out["text_conf"] = text_probs.max(axis=1)
    out["price_entropy"] = entropy_from_probs(price_probs)
    out["text_entropy"] = entropy_from_probs(text_probs)

    out["conf_gap"] = out["text_conf"] - out["price_conf"]
    out["entropy_gap"] = out["price_entropy"] - out["text_entropy"]
    out["prob_gap_down"] = out["p_down_text"] - out["p_down_price"]
    out["prob_gap_neutral"] = out["p_neutral_text"] - out["p_neutral_price"]
    out["prob_gap_up"] = out["p_up_text"] - out["p_up_price"]
    out["log_text_len"] = np.log1p(out["text_len"])

    return out


def build_gate_training_set(df_val: pd.DataFrame) -> pd.DataFrame:
    sub = df_val[(df_val["has_text"] == 1) & (df_val["pred_price"] != df_val["pred_text"])].copy()

    sub["gate_label"] = np.where(
        (sub["pred_text"] == sub["label_id"]) & (sub["pred_price"] != sub["label_id"]),
        1,
        np.where(
            (sub["pred_price"] == sub["label_id"]) & (sub["pred_text"] != sub["label_id"]),
            0,
            np.nan,
        ),
    )
    sub = sub.dropna(subset=["gate_label"]).copy()
    if len(sub) == 0:
        raise ValueError("验证集上没有足够的 gate 训练样本，请检查 price/text 预测文件。")
    sub["gate_label"] = sub["gate_label"].astype(int)
    return sub


def get_feature_cols(feature_mode: str) -> List[str]:
    all_cols = [
        "has_text", "text_len", "log_text_len", "keyword_hits", "pdf_count", "need_ocr_count", "ocr_ratio",
        "price_conf", "text_conf", "price_entropy", "text_entropy", "conf_gap", "entropy_gap",
        "prob_gap_down", "prob_gap_neutral", "prob_gap_up",
        "open", "high", "low", "close", "log_volume", "log_amount",
        "p_down_price", "p_neutral_price", "p_up_price",
        "p_down_text", "p_neutral_text", "p_up_text",
    ]

    if feature_mode == "full":
        return all_cols

    if feature_mode == "prob_only":
        return [
            "price_conf", "text_conf", "price_entropy", "text_entropy", "conf_gap", "entropy_gap",
            "prob_gap_down", "prob_gap_neutral", "prob_gap_up",
            "p_down_price", "p_neutral_price", "p_up_price",
            "p_down_text", "p_neutral_text", "p_up_text",
        ]

    if feature_mode == "no_text_quality":
        remove_cols = {"text_len", "log_text_len", "keyword_hits", "pdf_count", "need_ocr_count", "ocr_ratio"}
        return [c for c in all_cols if c not in remove_cols]

    if feature_mode == "no_uncertainty":
        remove_cols = {"price_conf", "text_conf", "price_entropy", "text_entropy", "conf_gap", "entropy_gap"}
        return [c for c in all_cols if c not in remove_cols]

    raise ValueError(f"未知 feature_mode: {feature_mode}")


def train_gate_model(df_gate_train: pd.DataFrame, feature_cols: List[str], seed: int = 42) -> Pipeline:
    if df_gate_train["gate_label"].nunique() < 2:
        raise ValueError("gate 训练集只有单一类别，无法训练二分类 gate。")

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=seed,
                    solver="lbfgs",
                ),
            ),
        ]
    )
    model.fit(df_gate_train[feature_cols], df_gate_train["gate_label"])
    return model


def predict_gate_prob(df: pd.DataFrame, gate_model: Pipeline, feature_cols: List[str]) -> np.ndarray:
    g = gate_model.predict_proba(df[feature_cols])[:, 1]
    g = np.where(df["has_text"].values == 1, g, 0.0)
    return g


def fuse_with_gate(df: pd.DataFrame, gate_prob: np.ndarray, gate_scale: float = 1.0) -> np.ndarray:
    price_probs = df[["p_down_price", "p_neutral_price", "p_up_price"]].values
    text_probs = df[["p_down_text", "p_neutral_text", "p_up_text"]].values

    g = np.clip(gate_prob * gate_scale, 0.0, 1.0).reshape(-1, 1)
    probs = (1.0 - g) * price_probs + g * text_probs
    probs = probs / probs.sum(axis=1, keepdims=True)
    return probs


def save_predictions(df_sub: pd.DataFrame, probs: np.ndarray, gate_prob: np.ndarray, out_path: Path) -> None:
    pred = probs.argmax(axis=1)
    out = pd.DataFrame(
        {
            "stock_id": df_sub["stock_id"].values,
            "trade_date": df_sub["trade_date"].dt.strftime("%Y-%m-%d").values,
            "label_true": df_sub["label_id"].values,
            "label_pred": pred,
            "gate_prob": gate_prob,
            "p_down": probs[:, 0],
            "p_neutral": probs[:, 1],
            "p_up": probs[:, 2],
            "price_conf": df_sub["price_conf"].values,
            "text_conf": df_sub["text_conf"].values,
            "has_text": df_sub["has_text"].values,
            "text_len": df_sub["text_len"].values,
            "keyword_hits": df_sub["keyword_hits"].values,
            "ocr_ratio": df_sub["ocr_ratio"].values,
        }
    )
    out.to_csv(out_path, index=False, encoding="utf-8-sig")


def save_gate_importance(gate_model: Pipeline, feature_cols: List[str], out_path: Path) -> None:
    clf = gate_model.named_steps["clf"]
    coef = clf.coef_[0]
    imp = pd.DataFrame(
        {
            "feature": feature_cols,
            "coef": coef,
            "abs_coef": np.abs(coef),
        }
    ).sort_values("abs_coef", ascending=False)
    imp.to_csv(out_path, index=False, encoding="utf-8-sig")


def search_best_scale(
    df_val: pd.DataFrame,
    gate_prob: np.ndarray,
    scale_min: float,
    scale_max: float,
    scale_step: float
):
    best_scale = None
    best_val_f1 = -1.0
    rows = []

    scales = np.arange(scale_min, scale_max + 1e-12, scale_step)
    for scale in scales:
        scale = float(round(scale, 10))
        val_probs = fuse_with_gate(df_val, gate_prob, gate_scale=scale)
        val_pred = val_probs.argmax(axis=1)
        val_metrics = build_metrics(df_val["label_id"].values, val_pred)
        rows.append(
            {
                "scale": scale,
                "macro_f1": val_metrics["macro_f1"],
                "accuracy": val_metrics["accuracy"],
                "balanced_accuracy": val_metrics["balanced_accuracy"],
            }
        )
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_scale = scale

    return best_scale, best_val_f1, pd.DataFrame(rows)


def summarize_gate_distribution(df: pd.DataFrame, gate_prob: np.ndarray) -> Dict[str, float]:
    out = {}
    out["mean_gate_all"] = float(np.mean(gate_prob))
    out["mean_gate_has_text_1"] = float(np.mean(gate_prob[df["has_text"].values == 1])) if (df["has_text"] == 1).any() else 0.0
    out["mean_gate_has_text_0"] = float(np.mean(gate_prob[df["has_text"].values == 0])) if (df["has_text"] == 0).any() else 0.0

    mask_kw_low = df["keyword_hits"].values == 0
    mask_kw_mid = (df["keyword_hits"].values >= 1) & (df["keyword_hits"].values <= 2)
    mask_kw_high = df["keyword_hits"].values >= 3

    out["mean_gate_kw_0"] = float(np.mean(gate_prob[mask_kw_low])) if mask_kw_low.any() else 0.0
    out["mean_gate_kw_1_2"] = float(np.mean(gate_prob[mask_kw_mid])) if mask_kw_mid.any() else 0.0
    out["mean_gate_kw_3plus"] = float(np.mean(gate_prob[mask_kw_high])) if mask_kw_high.any() else 0.0

    mask_ocr_high = df["ocr_ratio"].values >= 0.5
    mask_ocr_low = df["ocr_ratio"].values < 0.5
    out["mean_gate_ocr_low"] = float(np.mean(gate_prob[mask_ocr_low])) if mask_ocr_low.any() else 0.0
    out["mean_gate_ocr_high"] = float(np.mean(gate_prob[mask_ocr_high])) if mask_ocr_high.any() else 0.0

    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--price_pred_dir", type=str, required=True)
    parser.add_argument("--text_pred_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--feature_mode", type=str, default="full",
                        choices=["full", "prob_only", "no_text_quality", "no_uncertainty"])
    parser.add_argument("--scale_min", type=float, default=0.0)
    parser.add_argument("--scale_max", type=float, default=3.0)
    parser.add_argument("--scale_step", type=float, default=0.1)
    args = parser.parse_args()

    set_seed(args.seed)
    outdir = ensure_dir(args.output_dir)

    raw_df = load_dataset(args.data_path)
    splits = time_split_by_global_date(raw_df, args.train_ratio, args.val_ratio, args.test_ratio)
    raw_val = raw_df.loc[splits["val"]].copy()
    raw_test = raw_df.loc[splits["test"]].copy()

    price_val = load_pred_csv(Path(args.price_pred_dir) / "val_predictions.csv")
    price_test = load_pred_csv(Path(args.price_pred_dir) / "test_predictions.csv")
    text_val = load_pred_csv(Path(args.text_pred_dir) / "val_predictions.csv")
    text_test = load_pred_csv(Path(args.text_pred_dir) / "test_predictions.csv")

    val_df = add_meta_features(merge_preds(raw_val, price_val, text_val))
    test_df = add_meta_features(merge_preds(raw_test, price_test, text_test))

    feature_cols = get_feature_cols(args.feature_mode)
    gate_train_df = build_gate_training_set(val_df)
    gate_model = train_gate_model(gate_train_df, feature_cols, seed=args.seed)

    raw_val_gate_prob = predict_gate_prob(val_df, gate_model, feature_cols)
    raw_test_gate_prob = predict_gate_prob(test_df, gate_model, feature_cols)

    best_scale, best_val_f1, scale_df = search_best_scale(
        val_df,
        raw_val_gate_prob,
        scale_min=args.scale_min,
        scale_max=args.scale_max,
        scale_step=args.scale_step,
    )

    final_val_gate = np.clip(raw_val_gate_prob * best_scale, 0.0, 1.0)
    final_test_gate = np.clip(raw_test_gate_prob * best_scale, 0.0, 1.0)

    final_val_probs = fuse_with_gate(val_df, raw_val_gate_prob, gate_scale=best_scale)
    final_test_probs = fuse_with_gate(test_df, raw_test_gate_prob, gate_scale=best_scale)
    final_val_pred = final_val_probs.argmax(axis=1)
    final_test_pred = final_test_probs.argmax(axis=1)

    final_val_metrics = build_metrics(val_df["label_id"].values, final_val_pred)
    final_test_metrics = build_metrics(test_df["label_id"].values, final_test_pred)

    gate_summary_val = summarize_gate_distribution(val_df, final_val_gate)
    gate_summary_test = summarize_gate_distribution(test_df, final_test_gate)

    summary = {
        "model": "dynamic_gated_fusion_v2",
        "feature_mode": args.feature_mode,
        "seed": args.seed,
        "gate_train_samples": int(len(gate_train_df)),
        "gate_train_positive_ratio": float(gate_train_df["gate_label"].mean()),
        "best_gate_scale_on_val": best_scale,
        "scale_search_range": {
            "scale_min": args.scale_min,
            "scale_max": args.scale_max,
            "scale_step": args.scale_step,
        },
        "val_gate_summary": gate_summary_val,
        "test_gate_summary": gate_summary_test,
        "val": {k: v for k, v in final_val_metrics.items() if k != "classification_report"},
        "test": {k: v for k, v in final_test_metrics.items() if k != "classification_report"},
    }

    save_json(summary, Path(outdir) / "metrics.json")
    save_report(final_test_metrics, Path(outdir) / "classification_report_test.txt")
    save_report(final_val_metrics, Path(outdir) / "classification_report_val.txt")
    save_predictions(val_df, final_val_probs, final_val_gate, Path(outdir) / "val_predictions.csv")
    save_predictions(test_df, final_test_probs, final_test_gate, Path(outdir) / "test_predictions.csv")
    save_gate_importance(gate_model, feature_cols, Path(outdir) / "gate_feature_importance.csv")
    scale_df.to_csv(Path(outdir) / "scale_search.csv", index=False, encoding="utf-8-sig")

    print("[OK] 动态门控融合 v2 完成")
    print("feature_mode =", args.feature_mode)
    print("seed =", args.seed)
    print("best gate scale on val =", round(best_scale, 4))
    print("Val macro-F1:", round(final_val_metrics["macro_f1"], 4))
    print("Test macro-F1:", round(final_test_metrics["macro_f1"], 4))
    print("结果目录:", outdir)


if __name__ == "__main__":
    main()
