# baseline_b1_tabular.py
# Baseline B1: tabular price/volume features (OHLCV + rolling stats) -> label_3c
# - CPU-only, sklearn
# - Avoid leakage: NEVER use close_t1 / ret_t1 as features
# - Time split by trade_date (global sort) to match your A1/A2/A3 setup
#
# Outputs:
# - *_metrics.json, *_cm.csv, *_preds.csv, *_feature_importance.csv

import argparse
import json
import os
from datetime import datetime
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV


def read_csv_with_fallback(path: str) -> pd.DataFrame:
    encodings = ["utf-8", "utf-8-sig", "gb18030"]
    last_err = None
    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception as e:
            last_err = e
    raise last_err


def counts_dict(labels_list) -> Dict[str, int]:
    d = pd.Series(labels_list).value_counts().to_dict()
    return {str(k): int(v) for k, v in d.items()}


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(x) for x in obj]
    return obj


def time_split(df: pd.DataFrame, date_col: str, test_size: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    d = df.copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    d = d.sort_values(date_col, kind="mergesort").reset_index(drop=True)
    split_idx = int(len(d) * (1 - test_size))
    return d.iloc[:split_idx].copy(), d.iloc[split_idx:].copy()


def add_group_features(
    df: pd.DataFrame,
    id_col: str,
    date_col: str,
    lags: List[int],
    ma_windows: List[int],
    vol_windows: List[int],
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Build lag/rolling features per stock_id.
    Features only use information available at (t) or earlier via shift/rolling.
    """
    d = df.copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    d = d.sort_values([id_col, date_col], kind="mergesort").reset_index(drop=True)

    # Basic derived daily features (at time t)
    d["hl_range"] = (d["high"] - d["low"]) / (d["close"].replace(0, np.nan))
    d["oc_return"] = (d["close"] - d["open"]) / (d["open"].replace(0, np.nan))
    d["log_volume"] = np.log1p(d["volume"].clip(lower=0))
    d["log_amount"] = np.log1p(d["amount"].clip(lower=0))

    # Per-stock close return series
    g = d.groupby(id_col, group_keys=False)
    d["ret1"] = g["close"].pct_change()  # uses (t-1)->t, ok

    feat_cols = ["hl_range", "oc_return", "log_volume", "log_amount"]

    # Lags of returns, volume, range etc. (shift so they only use past)
    for k in lags:
        d[f"ret1_lag{k}"] = g["ret1"].shift(k)
        d[f"vol_lag{k}"] = g["log_volume"].shift(k)
        d[f"amt_lag{k}"] = g["log_amount"].shift(k)
        d[f"range_lag{k}"] = g["hl_range"].shift(k)
        d[f"ocr_lag{k}"] = g["oc_return"].shift(k)
        feat_cols += [f"ret1_lag{k}", f"vol_lag{k}", f"amt_lag{k}", f"range_lag{k}", f"ocr_lag{k}"]

    # Moving averages of close (shifted by 1 day to avoid peeking at today's close)
    for w in ma_windows:
        d[f"close_ma{w}"] = g["close"].shift(1).rolling(window=w, min_periods=w).mean()
        d[f"close_ma{w}_ratio"] = d["close"] / (d[f"close_ma{w}"].replace(0, np.nan))
        feat_cols += [f"close_ma{w}", f"close_ma{w}_ratio"]

    # Volatility (std) on past returns (shifted)
    for w in vol_windows:
        d[f"ret_vol{w}"] = g["ret1"].shift(1).rolling(window=w, min_periods=w).std()
        feat_cols += [f"ret_vol{w}"]

    # Volume change momentum
    d["vol_chg1"] = g["log_volume"].diff()
    d["amt_chg1"] = g["log_amount"].diff()
    feat_cols += ["vol_chg1", "amt_chg1"]

    return d, feat_cols


def majority_baseline(y_true: List[str]) -> Dict[str, float]:
    vals, counts = np.unique(np.array(y_true), return_counts=True)
    maj = vals[int(np.argmax(counts))]
    y_pred = [maj] * len(y_true)
    acc = accuracy_score(y_true, y_pred)
    macro = f1_score(y_true, y_pred, average="macro")
    return {"majority_label": str(maj), "accuracy": float(acc), "macro_f1": float(macro)}


def main():
    p = argparse.ArgumentParser("Baseline B1: Tabular OHLCV features -> label_3c (CPU)")

    p.add_argument("--csv", default="data/final/dataset_2025_base.csv")
    p.add_argument("--id_col", default="stock_id")
    p.add_argument("--date_col", default="trade_date")
    p.add_argument("--label_col", default="label_3c")

    p.add_argument("--split", choices=["time"], default="time")
    p.add_argument("--test_size", type=float, default=0.2)

    # feature config
    p.add_argument("--lags", type=str, default="1,2,3,5")
    p.add_argument("--ma_windows", type=str, default="5,10,20")
    p.add_argument("--vol_windows", type=str, default="5,10,20")

    # model config
    p.add_argument("--model", choices=["logreg", "linearsvc"], default="logreg")
    p.add_argument("--class_weight", choices=["none", "balanced"], default="balanced")
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--max_iter", type=int, default=2000)

    p.add_argument("--output_dir", default="results/main_pipeline/b1_tabular")

    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    df = read_csv_with_fallback(args.csv)

    # Required columns check
    must = [args.id_col, args.date_col, "open", "high", "low", "close", "volume", "amount", args.label_col]
    missing = [c for c in must if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}. Available: {list(df.columns)}")

    # Ensure proper types
    df[args.label_col] = df[args.label_col].astype(str)
    df[args.date_col] = pd.to_datetime(df[args.date_col], errors="coerce")

    # Build features (no leakage)
    lags = [int(x) for x in args.lags.split(",") if x.strip()]
    ma_windows = [int(x) for x in args.ma_windows.split(",") if x.strip()]
    vol_windows = [int(x) for x in args.vol_windows.split(",") if x.strip()]

    d, feat_cols = add_group_features(
        df,
        id_col=args.id_col,
        date_col=args.date_col,
        lags=lags,
        ma_windows=ma_windows,
        vol_windows=vol_windows,
    )

    # Drop rows without enough history (features have NaN)
    d = d.dropna(subset=feat_cols + [args.label_col, args.date_col]).copy()

    # Time split (global by date)
    train_df, test_df = time_split(d, args.date_col, args.test_size)

    labels_all = sorted(list(set(train_df[args.label_col]) | set(test_df[args.label_col])))
    print(f"train={len(train_df)}  test={len(test_df)}  labels={labels_all}")
    print("test label distribution:", counts_dict(test_df[args.label_col].tolist()))

    # Majority baseline on test
    maj = majority_baseline(test_df[args.label_col].tolist())
    print(f"[MAJORITY baseline] predict='{maj['majority_label']}'  accuracy={maj['accuracy']:.4f}  macro_f1={maj['macro_f1']:.4f}")

    X_train = train_df[feat_cols].values.astype(np.float32)
    y_train = train_df[args.label_col].astype(str).tolist()
    X_test = test_df[feat_cols].values.astype(np.float32)
    y_test = test_df[args.label_col].astype(str).tolist()

    cw = None if args.class_weight == "none" else "balanced"

    # Build model
    if args.model == "logreg":
        clf = LogisticRegression(
            C=args.C,
            max_iter=args.max_iter,
            class_weight=cw,
            solver="lbfgs",
            multi_class="auto",
            n_jobs=1,
        )
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
        is_prob = True
    else:
        # LinearSVC doesn't output proba; we calibrate it for probabilities (still CPU-friendly)
        base = LinearSVC(C=args.C, class_weight=cw)
        calibrated = CalibratedClassifierCV(base, method="sigmoid", cv=3)
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", calibrated)])
        is_prob = True

    print(f"[MODEL] {args.model}  class_weight={args.class_weight}  C={args.C}")
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    weighted_f1 = f1_score(y_test, y_pred, average="weighted")
    print(f"accuracy={acc:.4f}  macro_f1={macro_f1:.4f}  weighted_f1={weighted_f1:.4f}\n")
    print(classification_report(y_test, y_pred, target_names=labels_all, digits=4))

    cm = confusion_matrix(y_test, y_pred, labels=labels_all)
    print("confusion_matrix (labels order):", labels_all)
    print(cm)

    # Probabilities (if available)
    proba = None
    if is_prob and hasattr(pipe, "predict_proba"):
        try:
            proba = pipe.predict_proba(X_test)
        except Exception:
            proba = None

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"b1_{args.split}_{args.model}_cw{args.class_weight}_C{args.C}_lags{args.lags}_ma{args.ma_windows}_vol{args.vol_windows}_{run_id}"
    out_prefix = os.path.join(args.output_dir, base)

    # Save confusion matrix
    pd.DataFrame(
        cm,
        index=[f"true_{lab}" for lab in labels_all],
        columns=[f"pred_{lab}" for lab in labels_all],
    ).to_csv(out_prefix + "_cm.csv", encoding="utf-8-sig", index=True)

    # Save predictions
    preds_df = pd.DataFrame({"y_true": y_test, "y_pred": y_pred})
    if proba is not None:
        for j, lab in enumerate(pipe.classes_):
            preds_df[f"p_{lab}"] = proba[:, j]
        preds_df["p_pred"] = preds_df[[f"p_{lab}" for lab in pipe.classes_]].max(axis=1)
    preds_df.to_csv(out_prefix + "_preds.csv", encoding="utf-8-sig", index=False)

    # Feature importance (LogReg coefficients)
    fi_path = out_prefix + "_feature_importance.csv"
    try:
        if args.model == "logreg":
            clf2 = pipe.named_steps["clf"]
            # coef_: (n_classes, n_features) in multiclass
            coefs = clf2.coef_
            fi_rows = []
            for ci, lab in enumerate(clf2.classes_):
                w = coefs[ci]
                order = np.argsort(np.abs(w))[::-1]
                topk = min(60, len(order))
                for k in range(topk):
                    idx = int(order[k])
                    fi_rows.append(
                        {"class": str(lab), "feature": feat_cols[idx], "weight": float(w[idx]), "abs_weight": float(abs(w[idx]))}
                    )
            pd.DataFrame(fi_rows).to_csv(fi_path, encoding="utf-8-sig", index=False)
        else:
            # Calibrated SVC doesn't expose clean coefs after calibration; save "NA"
            pd.DataFrame([{"info": "feature importance not available for calibrated LinearSVC"}]).to_csv(
                fi_path, encoding="utf-8-sig", index=False
            )
    except Exception as e:
        pd.DataFrame([{"error": str(e)}]).to_csv(fi_path, encoding="utf-8-sig", index=False)

    payload = {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "labels_order": labels_all,
        "train_label_counts": counts_dict(train_df[args.label_col].tolist()),
        "test_label_counts": counts_dict(test_df[args.label_col].tolist()),
        "majority_baseline": maj,
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "n_features": int(len(feat_cols)),
        "feature_cols": feat_cols,
        "config": vars(args),
    }
    with open(out_prefix + "_metrics.json", "w", encoding="utf-8") as f:
        json.dump(to_jsonable(payload), f, ensure_ascii=False, indent=2)

    print("Saved outputs:")
    print(" metrics:", out_prefix + "_metrics.json")
    print(" cm     :", out_prefix + "_cm.csv")
    print(" preds  :", out_prefix + "_preds.csv")
    print(" featimp:", fi_path)


if __name__ == "__main__":
    main()

#python baseline_b1_tabular.py --csv dataset_2025_base.csv --id_col stock_id --date_col trade_date --label_col label_3c --split time --test_size 0.2 --lags 1,2,3,5 --ma_windows 5,10,20 --vol_windows 5,10,20 --model logreg --class_weight balanced --C 1.0 --max_iter 2000 --output_dir "outputs\b1_tabular"
