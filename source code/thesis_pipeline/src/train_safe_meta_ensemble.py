import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import build_metrics, ensure_dir, load_dataset, save_json, save_report, time_split_by_global_date


KEY_COLS = ["stock_id", "trade_date"]
PROB_CANDIDATES = [0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0]
SAFE_CANDIDATES = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0]
WEIGHT_CANDIDATES = [round(x, 2) for x in np.arange(0.0, 1.0001, 0.05)]


def detect_prob_cols(df: pd.DataFrame) -> List[str]:
    if all(col in df.columns for col in ["p_down", "p_neutral", "p_up"]):
        return ["p_down", "p_neutral", "p_up"]
    if all(col in df.columns for col in ["prob_down", "prob_neutral", "prob_up"]):
        return ["prob_down", "prob_neutral", "prob_up"]
    raise ValueError(f"未识别到概率列: {df.columns.tolist()}")


def load_pred_csv(path: Path, prefix: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    prob_cols = detect_prob_cols(df)
    out = df[KEY_COLS + prob_cols].copy()
    out.columns = KEY_COLS + [f"p_down_{prefix}", f"p_neutral_{prefix}", f"p_up_{prefix}"]
    return out


def prepare_base_df(data_path: str) -> pd.DataFrame:
    df = load_dataset(data_path)
    df["log_volume"] = np.log1p(df["volume"])
    df["log_amount"] = np.log1p(df["amount"])
    return df


def add_branch_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for prefix in ["price", "head", "evid"]:
        arr = out[[f"p_down_{prefix}", f"p_neutral_{prefix}", f"p_up_{prefix}"]].values
        out[f"conf_{prefix}"] = arr.max(axis=1)
        probs = np.clip(arr, 1e-12, 1.0)
        probs = probs / probs.sum(axis=1, keepdims=True)
        out[f"entropy_{prefix}"] = -(probs * np.log(probs)).sum(axis=1)

    for cls in ["down", "neutral", "up"]:
        out[f"gap_head_price_{cls}"] = out[f"p_{cls}_head"] - out[f"p_{cls}_price"]
        out[f"gap_evid_price_{cls}"] = out[f"p_{cls}_evid"] - out[f"p_{cls}_price"]
        out[f"gap_evid_head_{cls}"] = out[f"p_{cls}_evid"] - out[f"p_{cls}_head"]
    return out


def build_inner_folds(df_val: pd.DataFrame, n_blocks: int = 4) -> List[Tuple[np.ndarray, np.ndarray]]:
    unique_dates = np.array(sorted(df_val["trade_date"].unique()))
    blocks = np.array_split(unique_dates, n_blocks)
    folds = []
    for i in range(1, n_blocks):
        train_dates = np.concatenate(blocks[:i])
        eval_dates = blocks[i]
        train_mask = df_val["trade_date"].isin(train_dates).values
        eval_mask = df_val["trade_date"].isin(eval_dates).values
        if train_mask.sum() == 0 or eval_mask.sum() == 0:
            continue
        folds.append((train_mask, eval_mask))
    if not folds:
        raise ValueError("验证集内部折构造失败。")
    return folds


def mean_metrics(metrics_list: List[Dict[str, float]]) -> Dict[str, float]:
    return {
        "accuracy": float(np.mean([m["accuracy"] for m in metrics_list])),
        "macro_f1": float(np.mean([m["macro_f1"] for m in metrics_list])),
        "balanced_accuracy": float(np.mean([m["balanced_accuracy"] for m in metrics_list])),
    }


def build_prob_model(prob_cols: List[str], c_value: float) -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), prob_cols)
        ]
    )
    return Pipeline(
        steps=[
            ("prep", pre),
            ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", C=c_value)),
        ]
    )


def build_safe_model(num_cols: List[str], cat_cols: List[str], c_value: float) -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
    return Pipeline(
        steps=[
            ("prep", pre),
            ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", C=c_value)),
        ]
    )


def search_best_c_prob(df_val: pd.DataFrame, folds: List[Tuple[np.ndarray, np.ndarray]], prob_cols: List[str]) -> Tuple[float, pd.DataFrame]:
    rows = []
    for c_value in PROB_CANDIDATES:
        fold_metrics = []
        for train_mask, eval_mask in folds:
            train_df = df_val.iloc[train_mask]
            eval_df = df_val.iloc[eval_mask]
            model = build_prob_model(prob_cols, c_value)
            model.fit(train_df[prob_cols], train_df["label_id"])
            pred = model.predict(eval_df[prob_cols])
            fold_metrics.append(build_metrics(eval_df["label_id"].values, pred))
        avg = mean_metrics(fold_metrics)
        rows.append({"c_value": c_value, **avg})
    res = pd.DataFrame(rows).sort_values(["macro_f1", "balanced_accuracy", "accuracy"], ascending=False)
    return float(res.iloc[0]["c_value"]), res


def search_best_c_safe(
    df_val: pd.DataFrame,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    num_cols: List[str],
    cat_cols: List[str],
) -> Tuple[float, pd.DataFrame]:
    rows = []
    feat_cols = num_cols + cat_cols
    for c_value in SAFE_CANDIDATES:
        fold_metrics = []
        for train_mask, eval_mask in folds:
            train_df = df_val.iloc[train_mask]
            eval_df = df_val.iloc[eval_mask]
            model = build_safe_model(num_cols, cat_cols, c_value)
            model.fit(train_df[feat_cols], train_df["label_id"])
            pred = model.predict(eval_df[feat_cols])
            fold_metrics.append(build_metrics(eval_df["label_id"].values, pred))
        avg = mean_metrics(fold_metrics)
        rows.append({"c_value": c_value, **avg})
    res = pd.DataFrame(rows).sort_values(["macro_f1", "balanced_accuracy", "accuracy"], ascending=False)
    return float(res.iloc[0]["c_value"]), res


def search_best_weight(
    df_val: pd.DataFrame,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    prob_cols: List[str],
    safe_num_cols: List[str],
    safe_cat_cols: List[str],
    c_prob: float,
    c_safe: float,
) -> Tuple[float, pd.DataFrame]:
    rows = []
    for weight_prob in WEIGHT_CANDIDATES:
        fold_metrics = []
        for train_mask, eval_mask in folds:
            train_df = df_val.iloc[train_mask]
            eval_df = df_val.iloc[eval_mask]

            model_prob = build_prob_model(prob_cols, c_prob)
            model_prob.fit(train_df[prob_cols], train_df["label_id"])
            prob_prob = model_prob.predict_proba(eval_df[prob_cols])

            model_safe = build_safe_model(safe_num_cols, safe_cat_cols, c_safe)
            model_safe.fit(train_df[safe_num_cols + safe_cat_cols], train_df["label_id"])
            prob_safe = model_safe.predict_proba(eval_df[safe_num_cols + safe_cat_cols])

            final_prob = weight_prob * prob_prob + (1.0 - weight_prob) * prob_safe
            pred = final_prob.argmax(axis=1)
            fold_metrics.append(build_metrics(eval_df["label_id"].values, pred))

        avg = mean_metrics(fold_metrics)
        rows.append({"weight_prob": weight_prob, **avg})
    res = pd.DataFrame(rows).sort_values(["macro_f1", "balanced_accuracy", "accuracy"], ascending=False)
    return float(res.iloc[0]["weight_prob"]), res


def build_oof_predictions(
    df_val: pd.DataFrame,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    prob_cols: List[str],
    safe_num_cols: List[str],
    safe_cat_cols: List[str],
    c_prob: float,
    c_safe: float,
    weight_prob: float,
) -> np.ndarray:
    oof_probs = np.zeros((len(df_val), 3), dtype=float)
    for train_mask, eval_mask in folds:
        train_df = df_val.iloc[train_mask]
        eval_df = df_val.iloc[eval_mask]

        model_prob = build_prob_model(prob_cols, c_prob)
        model_prob.fit(train_df[prob_cols], train_df["label_id"])
        prob_prob = model_prob.predict_proba(eval_df[prob_cols])

        model_safe = build_safe_model(safe_num_cols, safe_cat_cols, c_safe)
        model_safe.fit(train_df[safe_num_cols + safe_cat_cols], train_df["label_id"])
        prob_safe = model_safe.predict_proba(eval_df[safe_num_cols + safe_cat_cols])

        oof_probs[eval_mask] = weight_prob * prob_prob + (1.0 - weight_prob) * prob_safe
    return oof_probs


def save_predictions(df_sub: pd.DataFrame, probs: np.ndarray, out_path: Path) -> None:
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
    parser.add_argument("--head_pred_dir", type=str, required=True)
    parser.add_argument("--evid_pred_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.2)
    args = parser.parse_args()

    outdir = ensure_dir(args.output_dir)
    df = prepare_base_df(args.data_path)
    splits = time_split_by_global_date(df, args.train_ratio, args.val_ratio, args.test_ratio)
    val_df = df.loc[splits["val"]].copy()
    test_df = df.loc[splits["test"]].copy()

    pred_dirs = {
        "price": Path(args.price_pred_dir),
        "head": Path(args.head_pred_dir),
        "evid": Path(args.evid_pred_dir),
    }
    for prefix, pred_dir in pred_dirs.items():
        val_df = val_df.merge(load_pred_csv(pred_dir / "val_predictions.csv", prefix), on=KEY_COLS, how="inner")
        test_df = test_df.merge(load_pred_csv(pred_dir / "test_predictions.csv", prefix), on=KEY_COLS, how="inner")

    val_df = add_branch_features(val_df)
    test_df = add_branch_features(test_df)

    prob_cols = [
        "p_down_price", "p_neutral_price", "p_up_price",
        "p_down_head", "p_neutral_head", "p_up_head",
        "p_down_evid", "p_neutral_evid", "p_up_evid",
        "conf_price", "conf_head", "conf_evid",
        "entropy_price", "entropy_head", "entropy_evid",
    ]
    safe_num_cols = [
        "has_text", "text_len", "keyword_hits", "pdf_count", "need_ocr_count", "ocr_ratio",
        "open", "high", "low", "close", "log_volume", "log_amount",
        "p_down_price", "p_neutral_price", "p_up_price",
        "p_down_head", "p_neutral_head", "p_up_head",
        "p_down_evid", "p_neutral_evid", "p_up_evid",
        "conf_price", "conf_head", "conf_evid",
        "entropy_price", "entropy_head", "entropy_evid",
        "gap_head_price_down", "gap_head_price_neutral", "gap_head_price_up",
        "gap_evid_price_down", "gap_evid_price_neutral", "gap_evid_price_up",
        "gap_evid_head_down", "gap_evid_head_neutral", "gap_evid_head_up",
    ]
    safe_cat_cols = ["stock_id"]

    folds = build_inner_folds(val_df, n_blocks=4)
    best_c_prob, prob_search = search_best_c_prob(val_df, folds, prob_cols)
    best_c_safe, safe_search = search_best_c_safe(val_df, folds, safe_num_cols, safe_cat_cols)
    best_weight_prob, weight_search = search_best_weight(
        val_df, folds, prob_cols, safe_num_cols, safe_cat_cols, best_c_prob, best_c_safe
    )

    prob_search.to_csv(Path(outdir) / "cv_search_prob.csv", index=False, encoding="utf-8-sig")
    safe_search.to_csv(Path(outdir) / "cv_search_safe.csv", index=False, encoding="utf-8-sig")
    weight_search.to_csv(Path(outdir) / "cv_search_weight.csv", index=False, encoding="utf-8-sig")

    oof_probs = build_oof_predictions(
        val_df, folds, prob_cols, safe_num_cols, safe_cat_cols, best_c_prob, best_c_safe, best_weight_prob
    )
    val_pred = oof_probs.argmax(axis=1)
    val_metrics = build_metrics(val_df["label_id"].values, val_pred)
    save_predictions(val_df, oof_probs, Path(outdir) / "val_predictions.csv")
    save_report(val_metrics, str(Path(outdir) / "classification_report_val.txt"))

    model_prob = build_prob_model(prob_cols, best_c_prob)
    model_prob.fit(val_df[prob_cols], val_df["label_id"])
    test_prob_prob = model_prob.predict_proba(test_df[prob_cols])

    model_safe = build_safe_model(safe_num_cols, safe_cat_cols, best_c_safe)
    model_safe.fit(val_df[safe_num_cols + safe_cat_cols], val_df["label_id"])
    test_prob_safe = model_safe.predict_proba(test_df[safe_num_cols + safe_cat_cols])

    test_probs = best_weight_prob * test_prob_prob + (1.0 - best_weight_prob) * test_prob_safe
    test_pred = test_probs.argmax(axis=1)
    test_metrics = build_metrics(test_df["label_id"].values, test_pred)
    save_predictions(test_df, test_probs, Path(outdir) / "test_predictions.csv")
    save_report(test_metrics, str(Path(outdir) / "classification_report_test.txt"))

    summary = {
        "model": "safe_meta_ensemble",
        "meta_train_split": "validation_window_only",
        "inner_cv_blocks": 4,
        "best_prob_c": best_c_prob,
        "best_safe_c": best_c_safe,
        "best_weight_prob": best_weight_prob,
        "best_weight_safe": 1.0 - best_weight_prob,
        "prob_feature_cols": prob_cols,
        "safe_num_feature_cols": safe_num_cols,
        "safe_cat_feature_cols": safe_cat_cols,
        "val_oof": {k: v for k, v in val_metrics.items() if k != "classification_report"},
        "test": {k: v for k, v in test_metrics.items() if k != "classification_report"},
    }
    save_json(summary, str(Path(outdir) / "metrics.json"))

    print("[OK] safe meta ensemble 完成")
    print(f"best_prob_c = {best_c_prob}")
    print(f"best_safe_c = {best_c_safe}")
    print(f"best_weight_prob = {best_weight_prob:.2f}")
    print(f"Test accuracy = {test_metrics['accuracy']:.4f}")
    print(f"Test macro-F1 = {test_metrics['macro_f1']:.4f}")
    print(f"Test balanced_accuracy = {test_metrics['balanced_accuracy']:.4f}")
    print(f"结果目录: {outdir}")


if __name__ == "__main__":
    main()
