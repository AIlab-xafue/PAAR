# baseline_b2_fusion.py
# Baseline B2: late fusion of
# - B1 tabular model probabilities (from B1 preds.csv)
# - A3 text model probabilities (from saved HF model directory)
#
# Key point: B1 preds.csv has no keys, so we RECONSTRUCT the same B1 test set
# (feature build + dropna + time split) to obtain the same test row order, then align by position.
#
# Outputs:
# - *_metrics.json, *_cm.csv, *_preds.csv (includes b1/text/fused probabilities)

import argparse
import json
import os
import re
from datetime import datetime
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from tqdm import tqdm

from transformers import AutoTokenizer, AutoModelForSequenceClassification


# -----------------------
# Utils
# -----------------------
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


def normalize_text(s: Any) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    s = str(s)
    s = s.replace("\r", "\n")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def head_tail(s: Any, head_chars: int, tail_chars: int) -> str:
    s = normalize_text(s)
    if not s:
        return "[EMPTY]"
    if head_chars <= 0 and tail_chars <= 0:
        return s
    if head_chars <= 0:
        return s[-tail_chars:]
    if tail_chars <= 0:
        return s[:head_chars]
    if len(s) <= head_chars + tail_chars:
        return s
    return s[:head_chars] + "\n...\n" + s[-tail_chars:]


def time_split(df: pd.DataFrame, date_col: str, test_size: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    d = df.copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    d = d.sort_values(date_col, kind="mergesort").reset_index(drop=True)
    split_idx = int(len(d) * (1 - test_size))
    return d.iloc[:split_idx].copy(), d.iloc[split_idx:].copy()


# -----------------------
# Reconstruct B1 test set
# -----------------------
def add_group_features(
    df: pd.DataFrame,
    id_col: str,
    date_col: str,
    lags: List[int],
    ma_windows: List[int],
    vol_windows: List[int],
) -> Tuple[pd.DataFrame, List[str]]:
    """
    SAME feature logic as baseline_b1_tabular.py
    """
    d = df.copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    d = d.sort_values([id_col, date_col], kind="mergesort").reset_index(drop=True)

    d["hl_range"] = (d["high"] - d["low"]) / (d["close"].replace(0, np.nan))
    d["oc_return"] = (d["close"] - d["open"]) / (d["open"].replace(0, np.nan))
    d["log_volume"] = np.log1p(d["volume"].clip(lower=0))
    d["log_amount"] = np.log1p(d["amount"].clip(lower=0))

    g = d.groupby(id_col, group_keys=False)
    d["ret1"] = g["close"].pct_change()

    feat_cols = ["hl_range", "oc_return", "log_volume", "log_amount"]

    for k in lags:
        d[f"ret1_lag{k}"] = g["ret1"].shift(k)
        d[f"vol_lag{k}"] = g["log_volume"].shift(k)
        d[f"amt_lag{k}"] = g["log_amount"].shift(k)
        d[f"range_lag{k}"] = g["hl_range"].shift(k)
        d[f"ocr_lag{k}"] = g["oc_return"].shift(k)
        feat_cols += [f"ret1_lag{k}", f"vol_lag{k}", f"amt_lag{k}", f"range_lag{k}", f"ocr_lag{k}"]

    for w in ma_windows:
        d[f"close_ma{w}"] = g["close"].shift(1).rolling(window=w, min_periods=w).mean()
        d[f"close_ma{w}_ratio"] = d["close"] / (d[f"close_ma{w}"].replace(0, np.nan))
        feat_cols += [f"close_ma{w}", f"close_ma{w}_ratio"]

    for w in vol_windows:
        d[f"ret_vol{w}"] = g["ret1"].shift(1).rolling(window=w, min_periods=w).std()
        feat_cols += [f"ret_vol{w}"]

    d["vol_chg1"] = g["log_volume"].diff()
    d["amt_chg1"] = g["log_amount"].diff()
    feat_cols += ["vol_chg1", "amt_chg1"]

    return d, feat_cols


def reconstruct_b1_test_df(
    csv_path: str,
    id_col: str,
    date_col: str,
    label_col: str,
    test_size: float,
    lags: List[int],
    ma_windows: List[int],
    vol_windows: List[int],
) -> pd.DataFrame:
    df = read_csv_with_fallback(csv_path)
    must = [id_col, date_col, "open", "high", "low", "close", "volume", "amount", label_col]
    missing = [c for c in must if c not in df.columns]
    if missing:
        raise ValueError(f"[B2] Missing columns: {missing}. Available: {list(df.columns)}")

    df[label_col] = df[label_col].astype(str)
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    d, feat_cols = add_group_features(df, id_col=id_col, date_col=date_col, lags=lags, ma_windows=ma_windows, vol_windows=vol_windows)
    d = d.dropna(subset=feat_cols + [label_col, date_col]).copy()

    _, test_df = time_split(d, date_col, test_size)
    return test_df.reset_index(drop=True)


# -----------------------
# A3 inference on B1 test rows
# -----------------------
@torch.inference_mode()
def infer_text_probs(
    model_dir_or_file: str,
    texts: List[str],
    max_length: int,
    batch_size: int,
) -> Tuple[List[str], np.ndarray]:
    """
    Returns:
      - label order list[str] from model config id2label
      - probs: (N, C) numpy float
    """
    # Allow passing either model dir or model file path (e.g., .../model.safetensors)
    model_path = model_dir_or_file
    if os.path.isfile(model_path):
        model_path = os.path.dirname(model_path)

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()
    model.to("cpu")

    # label order from config
    id2label = model.config.id2label
    # Ensure sorted by id 0..C-1
    labels_order = [id2label[i] for i in range(len(id2label))]

    all_probs = []
    for i in tqdm(range(0, len(texts), batch_size), desc="A3 inference", unit="batch"):
        batch = texts[i : i + batch_size]
        enc = tokenizer(
            batch,
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        logits = model(**enc).logits  # (B, C)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)

    probs = np.vstack(all_probs) if all_probs else np.zeros((0, len(labels_order)), dtype=np.float32)
    return labels_order, probs


def main():
    p = argparse.ArgumentParser("Baseline B2: Fusion (B1 tabular probs + A3 text probs)")

    p.add_argument("--csv", default="data/final/dataset_2025_base.csv")
    p.add_argument("--b1_preds", required=True)
    p.add_argument("--a3_model", required=True)  # dir or model.safetensors path

    p.add_argument("--id_col", default="stock_id")
    p.add_argument("--date_col", default="trade_date")
    p.add_argument("--label_col", default="label_3c")
    p.add_argument("--text_col", default="disclosure_fulltext")

    p.add_argument("--test_size", type=float, default=0.2)

    # Must match B1 feature config used to generate the preds
    p.add_argument("--lags", type=str, default="1,2,3,5")
    p.add_argument("--ma_windows", type=str, default="5,10,20")
    p.add_argument("--vol_windows", type=str, default="5,10,20")

    # Text processing (match your A3)
    p.add_argument("--head_chars", type=int, default=4000)
    p.add_argument("--tail_chars", type=int, default=4000)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=8)

    # Fusion weight: alpha for B1, (1-alpha) for A3
    p.add_argument("--alpha", type=float, default=0.65)

    p.add_argument("--output_dir", default="results/main_pipeline/b2_fusion")

    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    lags = [int(x) for x in args.lags.split(",") if x.strip()]
    ma_windows = [int(x) for x in args.ma_windows.split(",") if x.strip()]
    vol_windows = [int(x) for x in args.vol_windows.split(",") if x.strip()]

    # Load B1 preds (prob columns must exist)
    b1 = read_csv_with_fallback(args.b1_preds)
    needed = ["y_true", "y_pred", "p_down", "p_neutral", "p_up"]
    miss = [c for c in needed if c not in b1.columns]
    if miss:
        raise ValueError(f"[B2] B1 preds missing columns: {miss}. Found: {list(b1.columns)}")
    y_true = b1["y_true"].astype(str).tolist()
    b1_probs = b1[["p_down", "p_neutral", "p_up"]].values.astype(np.float32)

    # Reconstruct B1 test_df to get the same test size/order and fetch texts
    test_df = reconstruct_b1_test_df(
        args.csv,
        id_col=args.id_col,
        date_col=args.date_col,
        label_col=args.label_col,
        test_size=args.test_size,
        lags=lags,
        ma_windows=ma_windows,
        vol_windows=vol_windows,
    )

    if len(test_df) != len(b1):
        raise ValueError(
            f"[B2] Alignment failed: reconstructed test_df has {len(test_df)} rows, "
            f"but B1 preds has {len(b1)} rows. "
            f"Check that --lags/--ma_windows/--vol_windows/--test_size match the B1 run."
        )

    # Build text inputs from the reconstructed test_df
    if args.text_col not in test_df.columns:
        # If text column isn't present in this file, create empty (still works)
        texts = ["[EMPTY]"] * len(test_df)
    else:
        texts = [head_tail(x, args.head_chars, args.tail_chars) for x in test_df[args.text_col].tolist()]

    # A3 inference
    labels_order_text, text_probs_raw = infer_text_probs(
        args.a3_model,
        texts=texts,
        max_length=args.max_length,
        batch_size=args.batch_size,
    )

    # We need to map A3 probs into [down, neutral, up] order
    target_order = ["down", "neutral", "up"]
    idx_map = []
    for lab in target_order:
        if lab not in labels_order_text:
            raise ValueError(f"[B2] A3 model labels {labels_order_text} do not contain '{lab}'.")
        idx_map.append(labels_order_text.index(lab))
    text_probs = text_probs_raw[:, idx_map].astype(np.float32)

    # Fusion
    alpha = float(args.alpha)
    fused_probs = alpha * b1_probs + (1.0 - alpha) * text_probs
    fused_pred_idx = np.argmax(fused_probs, axis=1)
    fused_pred = [target_order[i] for i in fused_pred_idx]

    # Metrics
    acc = accuracy_score(y_true, fused_pred)
    macro_f1 = f1_score(y_true, fused_pred, average="macro")
    weighted_f1 = f1_score(y_true, fused_pred, average="weighted")

    print(f"[B2 FUSION] alpha(B1)={alpha:.2f}  (1-alpha)(A3)={1-alpha:.2f}")
    print(f"accuracy={acc:.4f}  macro_f1={macro_f1:.4f}  weighted_f1={weighted_f1:.4f}\n")
    print(classification_report(y_true, fused_pred, target_names=target_order, digits=4))

    cm = confusion_matrix(y_true, fused_pred, labels=target_order)
    print("confusion_matrix (labels order):", target_order)
    print(cm)

    # Save outputs
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"b2_time_fusion_alpha{alpha:.2f}_maxlen{args.max_length}_{run_id}"
    out_prefix = os.path.join(args.output_dir, base)

    pd.DataFrame(
        cm,
        index=[f"true_{lab}" for lab in target_order],
        columns=[f"pred_{lab}" for lab in target_order],
    ).to_csv(out_prefix + "_cm.csv", encoding="utf-8-sig", index=True)

    out_df = pd.DataFrame({
        "y_true": y_true,
        "y_pred_b1": b1["y_pred"].astype(str).tolist(),
        "y_pred_fused": fused_pred,
        "p_b1_down": b1_probs[:, 0],
        "p_b1_neutral": b1_probs[:, 1],
        "p_b1_up": b1_probs[:, 2],
        "p_text_down": text_probs[:, 0],
        "p_text_neutral": text_probs[:, 1],
        "p_text_up": text_probs[:, 2],
        "p_fused_down": fused_probs[:, 0],
        "p_fused_neutral": fused_probs[:, 1],
        "p_fused_up": fused_probs[:, 2],
        "p_fused_pred": fused_probs.max(axis=1),
    })
    out_df.to_csv(out_prefix + "_preds.csv", encoding="utf-8-sig", index=False)

    payload = {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "labels_order": target_order,
        "test_label_counts": counts_dict(y_true),
        "alpha_b1": alpha,
        "a3_labels_order": labels_order_text,
        "config": vars(args),
        "inputs": {
            "b1_preds": args.b1_preds,
            "a3_model": args.a3_model,
        },
    }
    with open(out_prefix + "_metrics.json", "w", encoding="utf-8") as f:
        json.dump(to_jsonable(payload), f, ensure_ascii=False, indent=2)

    print("Saved outputs:")
    print(" metrics:", out_prefix + "_metrics.json")
    print(" cm     :", out_prefix + "_cm.csv")
    print(" preds  :", out_prefix + "_preds.csv")


if __name__ == "__main__":
    main()


#默认更偏向 B1 的权重（alpha=0.65）：python baseline_b2_fusion.py --csv dataset_2025_base.csv --b1_preds "outputs\b1_tabular\b1_time_logreg_cwbalanced_C1.0_lags1,2,3,5_ma5,10,20_vol5,10,20_20260209_125410_preds.csv" --a3_model "outputs\a3_bert\a3_time_bert_maxlen128_ep2.0_bs4_ga4_lr1e-05_20260209_112717_model" --id_col stock_id --date_col trade_date --label_col label_3c --text_col disclosure_fulltext --test_size 0.2 --lags 1,2,3,5 --ma_windows 5,10,20 --vol_windows 5,10,20 --head_chars 4000 --tail_chars 4000 --max_length 128 --batch_size 8 --alpha 0.65 --output_dir "outputs\b2_fusion"
#以下为改α：
#python baseline_b2_fusion.py --csv dataset_2025_base.csv --b1_preds "outputs\b1_tabular\b1_time_logreg_cwbalanced_C1.0_lags1,2,3,5_ma5,10,20_vol5,10,20_20260209_125410_preds.csv" --a3_model "outputs\a3_bert\a3_time_bert_maxlen128_ep2.0_bs4_ga4_lr1e-05_20260209_112717_model" --id_col stock_id --date_col trade_date --label_col label_3c --text_col disclosure_fulltext --test_size 0.2 --lags 1,2,3,5 --ma_windows 5,10,20 --vol_windows 5,10,20 --head_chars 4000 --tail_chars 4000 --max_length 128 --batch_size 8 --alpha 0.90 --output_dir "outputs\b2_fusion"
#python baseline_b2_fusion.py --csv dataset_2025_base.csv --b1_preds "outputs\b1_tabular\b1_time_logreg_cwbalanced_C1.0_lags1,2,3,5_ma5,10,20_vol5,10,20_20260209_125410_preds.csv" --a3_model "outputs\a3_bert\a3_time_bert_maxlen128_ep2.0_bs4_ga4_lr1e-05_20260209_112717_model" --id_col stock_id --date_col trade_date --label_col label_3c --text_col disclosure_fulltext --test_size 0.2 --lags 1,2,3,5 --ma_windows 5,10,20 --vol_windows 5,10,20 --head_chars 4000 --tail_chars 4000 --max_length 128 --batch_size 8 --alpha 0.80 --output_dir "outputs\b2_fusion"
#python baseline_b2_fusion.py --csv dataset_2025_base.csv --b1_preds "outputs\b1_tabular\b1_time_logreg_cwbalanced_C1.0_lags1,2,3,5_ma5,10,20_vol5,10,20_20260209_125410_preds.csv" --a3_model "outputs\a3_bert\a3_time_bert_maxlen128_ep2.0_bs4_ga4_lr1e-05_20260209_112717_model" --id_col stock_id --date_col trade_date --label_col label_3c --text_col disclosure_fulltext --test_size 0.2 --lags 1,2,3,5 --ma_windows 5,10,20 --vol_windows 5,10,20 --head_chars 4000 --tail_chars 4000 --max_length 128 --batch_size 8 --alpha 0.70 --output_dir "outputs\b2_fusion"
#python baseline_b2_fusion.py --csv dataset_2025_base.csv --b1_preds "outputs\b1_tabular\b1_time_logreg_cwbalanced_C1.0_lags1,2,3,5_ma5,10,20_vol5,10,20_20260209_125410_preds.csv" --a3_model "outputs\a3_bert\a3_time_bert_maxlen128_ep2.0_bs4_ga4_lr1e-05_20260209_112717_model" --id_col stock_id --date_col trade_date --label_col label_3c --text_col disclosure_fulltext --test_size 0.2 --lags 1,2,3,5 --ma_windows 5,10,20 --vol_windows 5,10,20 --head_chars 4000 --tail_chars 4000 --max_length 128 --batch_size 8 --alpha 0.50 --output_dir "outputs\b2_fusion"
