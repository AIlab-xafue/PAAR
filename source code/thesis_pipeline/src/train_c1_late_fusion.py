import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import build_metrics, ensure_dir, load_dataset, save_json, save_report


PROB_COLS = ["p_down", "p_neutral", "p_up"]
KEY_COLS = ["stock_id", "trade_date"]


def detect_prob_cols(df: pd.DataFrame):
    if all(col in df.columns for col in PROB_COLS):
        return PROB_COLS
    if all(col in df.columns for col in ["prob_down", "prob_neutral", "prob_up"]):
        return ["prob_down", "prob_neutral", "prob_up"]
    raise ValueError(f"未识别到概率列: {df.columns.tolist()}")


def load_pred_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    prob_cols = detect_prob_cols(df)
    out = df[KEY_COLS + prob_cols].copy()
    out.columns = KEY_COLS + PROB_COLS
    return out



def merge_preds(price_df: pd.DataFrame, text_df: pd.DataFrame, raw_df: pd.DataFrame) -> pd.DataFrame:
    base = raw_df[["stock_id", "trade_date", "label_id", "has_text"]].copy()
    base = base.merge(price_df[KEY_COLS + PROB_COLS], on=KEY_COLS, how="inner", suffixes=("", "_price"))
    base = base.rename(columns={c: f"{c}_price" for c in PROB_COLS})
    text_tmp = text_df[KEY_COLS + PROB_COLS].copy().rename(columns={c: f"{c}_text" for c in PROB_COLS})
    base = base.merge(text_tmp, on=KEY_COLS, how="left")
    for c in [f"{p}_text" for p in PROB_COLS]:
        if c not in base.columns:
            base[c] = np.nan
        base[c] = base[c].fillna(1.0 / 3.0)
    return base



def weighted_fusion(df: pd.DataFrame, alpha: float) -> np.ndarray:
    price_probs = df[[f"{p}_price" for p in PROB_COLS]].values
    text_probs = df[[f"{p}_text" for p in PROB_COLS]].values
    has_text = df["has_text"].values.reshape(-1, 1)
    final = (1 - alpha * has_text) * price_probs + (alpha * has_text) * text_probs
    final = final / final.sum(axis=1, keepdims=True)
    return final



def save_predictions(df_sub, probs, out_path):
    pred = probs.argmax(axis=1)
    out = pd.DataFrame(
        {
            "stock_id": df_sub["stock_id"].values,
            "trade_date": df_sub["trade_date"].dt.strftime("%Y-%m-%d").values,
            "label_true": df_sub["label_id"].values,
            "label_pred": pred,
            "p_down": probs[:, 0],
            "p_neutral": probs[:, 1],
            "p_up": probs[:, 2],
        }
    )
    out.to_csv(out_path, index=False, encoding="utf-8-sig")



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--price_pred_dir", type=str, required=True)
    parser.add_argument("--text_pred_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    outdir = ensure_dir(args.output_dir)
    raw_df = load_dataset(args.data_path)

    price_val = load_pred_csv(Path(args.price_pred_dir) / "val_predictions.csv")
    price_test = load_pred_csv(Path(args.price_pred_dir) / "test_predictions.csv")
    text_val = load_pred_csv(Path(args.text_pred_dir) / "val_predictions.csv")
    text_test = load_pred_csv(Path(args.text_pred_dir) / "test_predictions.csv")

    val_df = merge_preds(price_val, text_val, raw_df)
    test_df = merge_preds(price_test, text_test, raw_df)

    best_alpha = None
    best_val_f1 = -1
    for alpha in np.linspace(0.0, 1.0, 21):
        val_probs = weighted_fusion(val_df, alpha)
        val_pred = val_probs.argmax(axis=1)
        val_metrics = build_metrics(val_df["label_id"].values, val_pred)
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_alpha = float(alpha)

    val_probs = weighted_fusion(val_df, best_alpha)
    test_probs = weighted_fusion(test_df, best_alpha)
    val_metrics = build_metrics(val_df["label_id"].values, val_probs.argmax(axis=1))
    test_metrics = build_metrics(test_df["label_id"].values, test_probs.argmax(axis=1))

    summary = {
        "model": "C1_late_fusion",
        "best_alpha_on_val": best_alpha,
        "val": {k: v for k, v in val_metrics.items() if k != "classification_report"},
        "test": {k: v for k, v in test_metrics.items() if k != "classification_report"},
    }
    save_json(summary, str(Path(outdir) / "metrics.json"))
    save_report(test_metrics, str(Path(outdir) / "classification_report.txt"))
    save_predictions(val_df, val_probs, Path(outdir) / "val_predictions.csv")
    save_predictions(test_df, test_probs, Path(outdir) / "test_predictions.csv")

    print("[OK] C1 后融合完成")
    print(f"best alpha on val = {best_alpha:.2f}")
    print(f"Test macro-F1: {test_metrics['macro_f1']:.4f}")
    print(f"结果目录: {outdir}")


if __name__ == "__main__":
    main()
