from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import build_metrics, ensure_dir, save_json, save_report


PROB_COLS = ["p_down", "p_neutral", "p_up"]
KEY_COLS = ["stock_id", "trade_date"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_pred_dir", type=str, required=True)
    parser.add_argument("--llm_run_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    return parser.parse_args()


def load_pred_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    out = df[KEY_COLS + ["label_true"] + PROB_COLS].copy()
    out["base_pred"] = out[PROB_COLS].to_numpy(dtype=np.float64).argmax(axis=1)
    out["base_conf"] = out[PROB_COLS].max(axis=1)
    out["base_margin"] = np.sort(out[PROB_COLS].to_numpy(dtype=np.float64), axis=1)[:, -1] - np.sort(
        out[PROB_COLS].to_numpy(dtype=np.float64), axis=1
    )[:, -2]
    return out


def load_llm_cache(run_dir: Path) -> pd.DataFrame:
    cache_path = run_dir / "llm_cache.jsonl"
    if not cache_path.exists():
        raise FileNotFoundError(f"LLM cache not found: {cache_path}")
    df = pd.read_json(cache_path, lines=True)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    for col in ["confidence", "materiality", "p_down", "p_neutral", "p_up"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["action"] = df["action"].fillna("keep").astype(str).str.lower()
    df["label_llm"] = df["label_llm"].fillna("neutral").astype(str).str.lower()
    df["event_type"] = df["event_type"].fillna("").astype(str).str.lower()
    df["routine_flag"] = df["routine_flag"].astype("boolean").fillna(False).astype(int)
    return df


def prepare_split(base_df: pd.DataFrame, llm_df: pd.DataFrame) -> pd.DataFrame:
    llm_part = llm_df[
        KEY_COLS + ["action", "label_llm", "confidence", "materiality", "routine_flag", "event_type"] + PROB_COLS
    ].copy()
    llm_part = llm_part.rename(columns={c: f"{c}_llm" for c in PROB_COLS})
    out = base_df.merge(llm_part, on=KEY_COLS, how="left")

    for c in [f"{p}_llm" for p in PROB_COLS]:
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(1.0 / 3.0)
    out["confidence"] = pd.to_numeric(out["confidence"], errors="coerce").fillna(0.0)
    out["materiality"] = pd.to_numeric(out["materiality"], errors="coerce").fillna(0.0)
    out["routine_flag"] = pd.to_numeric(out["routine_flag"], errors="coerce").fillna(0).astype(int)
    out["action"] = out["action"].fillna("keep").astype(str).str.lower()
    out["label_llm"] = out["label_llm"].fillna("neutral").astype(str).str.lower()
    out["event_type"] = out["event_type"].fillna("").astype(str).str.lower()
    out["has_llm"] = ((out["confidence"] > 0) | out["action"].eq("override")).astype(int)
    out["llm_pred"] = out[[f"{p}_llm" for p in PROB_COLS]].to_numpy(dtype=np.float64).argmax(axis=1)
    out["llm_conf"] = out[[f"{p}_llm" for p in PROB_COLS]].max(axis=1)
    out["llm_margin"] = np.sort(out[[f"{p}_llm" for p in PROB_COLS]].to_numpy(dtype=np.float64), axis=1)[:, -1] - np.sort(
        out[[f"{p}_llm" for p in PROB_COLS]].to_numpy(dtype=np.float64), axis=1
    )[:, -2]
    out["delta_down"] = out["p_down_llm"] - out["p_down"]
    out["delta_neutral"] = out["p_neutral_llm"] - out["p_neutral"]
    out["delta_up"] = out["p_up_llm"] - out["p_up"]
    out["override_flag"] = out["action"].eq("override").astype(int)
    return out.sort_values(["trade_date", "stock_id"]).reset_index(drop=True)


def build_feature_sets(df: pd.DataFrame) -> tuple[pd.DataFrame, List[str], List[str]]:
    feature_cols_num = [
        "p_down",
        "p_neutral",
        "p_up",
        "base_conf",
        "base_margin",
        "p_down_llm",
        "p_neutral_llm",
        "p_up_llm",
        "llm_conf",
        "llm_margin",
        "confidence",
        "materiality",
        "delta_down",
        "delta_neutral",
        "delta_up",
        "has_llm",
        "override_flag",
        "routine_flag",
    ]
    feature_cols_cat = ["action", "label_llm", "event_type", "base_pred", "llm_pred"]
    return df[feature_cols_num + feature_cols_cat].copy(), feature_cols_num, feature_cols_cat


def make_pipeline(num_cols: List[str], cat_cols: List[str], c_value: float, balanced: bool) -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value=0.0)), ("scaler", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
        ]
    )
    clf = LogisticRegression(
        C=c_value,
        max_iter=2000,
        solver="lbfgs",
        class_weight="balanced" if balanced else None,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


def time_cv_score(x_df: pd.DataFrame, y: np.ndarray, num_cols: List[str], cat_cols: List[str], c_value: float, balanced: bool) -> float:
    splitter = TimeSeriesSplit(n_splits=4)
    scores: List[float] = []
    for train_idx, valid_idx in splitter.split(x_df):
        model = make_pipeline(num_cols, cat_cols, c_value, balanced)
        model.fit(x_df.iloc[train_idx], y[train_idx])
        pred = model.predict(x_df.iloc[valid_idx])
        scores.append(f1_score(y[valid_idx], pred, average="macro"))
    return float(np.mean(scores))


def save_predictions(df: pd.DataFrame, probs: np.ndarray, out_path: Path) -> None:
    pred = probs.argmax(axis=1)
    out = pd.DataFrame(
        {
            "stock_id": df["stock_id"].values,
            "trade_date": pd.to_datetime(df["trade_date"]).dt.strftime("%Y-%m-%d").values,
            "label_true": df["label_true"].values,
            "label_pred": pred,
            "p_down": probs[:, 0],
            "p_neutral": probs[:, 1],
            "p_up": probs[:, 2],
        }
    )
    out.to_csv(out_path, index=False, encoding="utf-8-sig")


def main() -> None:
    args = parse_args()
    outdir = ensure_dir(args.output_dir)

    base_val = load_pred_csv(Path(args.base_pred_dir) / "val_predictions.csv")
    base_test = load_pred_csv(Path(args.base_pred_dir) / "test_predictions.csv")
    llm_cache = load_llm_cache(Path(args.llm_run_dir))
    llm_val = llm_cache[llm_cache["split"] == "val"].copy()
    llm_test = llm_cache[llm_cache["split"] == "test"].copy()

    val_df = prepare_split(base_val, llm_val)
    test_df = prepare_split(base_test, llm_test)

    x_val, num_cols, cat_cols = build_feature_sets(val_df)
    x_test, _, _ = build_feature_sets(test_df)
    y_val = val_df["label_true"].to_numpy(dtype=np.int64)
    y_test = test_df["label_true"].to_numpy(dtype=np.int64)

    search_rows: List[Dict[str, object]] = []
    best = None
    for c_value in [0.05, 0.1, 0.3, 1.0, 3.0, 10.0]:
        for balanced in [False, True]:
            cv_macro_f1 = time_cv_score(x_val, y_val, num_cols, cat_cols, c_value, balanced)
            row = {"C": c_value, "class_weight_balanced": int(balanced), "cv_macro_f1": cv_macro_f1}
            search_rows.append(row)
            if best is None or cv_macro_f1 > best["cv_macro_f1"]:
                best = row

    if best is None:
        raise RuntimeError("No valid meta settings found.")

    model = make_pipeline(num_cols, cat_cols, best["C"], bool(best["class_weight_balanced"]))
    model.fit(x_val, y_val)
    val_probs = model.predict_proba(x_val)
    test_probs = model.predict_proba(x_test)
    val_pred = val_probs.argmax(axis=1)
    test_pred = test_probs.argmax(axis=1)
    val_metrics = build_metrics(y_val, val_pred)
    test_metrics = build_metrics(y_test, test_pred)

    pd.DataFrame(search_rows).sort_values(["cv_macro_f1"], ascending=False).to_csv(
        Path(outdir) / "search_results.csv", index=False, encoding="utf-8-sig"
    )
    save_predictions(val_df, val_probs, Path(outdir) / "val_predictions.csv")
    save_predictions(test_df, test_probs, Path(outdir) / "test_predictions.csv")
    save_report(test_metrics, str(Path(outdir) / "classification_report.txt"))

    summary = {
        "model": "llm_refiner_meta_logreg",
        "base_pred_dir": args.base_pred_dir,
        "llm_run_dir": args.llm_run_dir,
        "best_C_on_val_cv": best["C"],
        "best_class_weight_balanced_on_val_cv": bool(best["class_weight_balanced"]),
        "best_cv_macro_f1": best["cv_macro_f1"],
        "val": {k: v for k, v in val_metrics.items() if k != "classification_report"},
        "test": {k: v for k, v in test_metrics.items() if k != "classification_report"},
    }
    save_json(summary, str(Path(outdir) / "metrics.json"))

    lines = [
        "# LLM Refiner Meta",
        "",
        f"- base_pred_dir: `{args.base_pred_dir}`",
        f"- llm_run_dir: `{args.llm_run_dir}`",
        f"- best C on val CV: `{best['C']}`",
        f"- best class_weight_balanced: `{bool(best['class_weight_balanced'])}`",
        f"- best val CV macro-F1: `{best['cv_macro_f1']:.4f}`",
        "",
        f"- test accuracy: `{test_metrics['accuracy']:.4f}`",
        f"- test macro-F1: `{test_metrics['macro_f1']:.4f}`",
        f"- test balanced_accuracy: `{test_metrics['balanced_accuracy']:.4f}`",
    ]
    Path(outdir, "summary.md").write_text("\n".join(lines), encoding="utf-8")

    print("[OK] LLM refiner meta complete")
    print(f"best C on val CV = {best['C']}")
    print(f"best class_weight_balanced = {bool(best['class_weight_balanced'])}")
    print(f"Test macro-F1: {test_metrics['macro_f1']:.4f}")
    print(f"Output dir: {outdir}")


if __name__ == "__main__":
    main()
