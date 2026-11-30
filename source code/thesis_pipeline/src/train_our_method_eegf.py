import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import (
    build_metrics,
    clean_text,
    ensure_dir,
    entropy_from_probs,
    evidence_select,
    load_dataset,
    maybe_get_title_col,
    save_json,
    save_report,
)
from train_text_bert import main as train_text_main


PROB_COLS = ["p_down", "p_neutral", "p_up"]
KEY_COLS = ["stock_id", "trade_date"]



def load_pred_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df



def normalize_pred_columns(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    rename_map = {}
    if all(col in df.columns for col in PROB_COLS):
        rename_map.update({col: f"{col}_{prefix}" for col in PROB_COLS})
    elif all(col in df.columns for col in ["prob_down", "prob_neutral", "prob_up"]):
        rename_map.update(
            {
                "prob_down": f"p_down_{prefix}",
                "prob_neutral": f"p_neutral_{prefix}",
                "prob_up": f"p_up_{prefix}",
            }
        )
    else:
        raise ValueError(
            f"未识别到 {prefix} 预测概率列，可用列为: {df.columns.tolist()}"
        )

    out_cols = KEY_COLS + list(rename_map.keys())
    for cand in ["label_true", "label_pred", "pred_label_id"]:
        if cand in df.columns:
            rename_map[cand] = cand
            out_cols.append(cand)
    return df[out_cols].copy().rename(columns=rename_map)



def prepare_meta_features(raw_df: pd.DataFrame, top_k_blocks: int) -> pd.DataFrame:
    df = raw_df.copy()
    title_col = maybe_get_title_col(df)
    if title_col:
        df["title_text"] = df[title_col].fillna("").astype(str)
        df["title_len"] = df["title_text"].str.len()
    else:
        df["title_text"] = ""
        df["title_len"] = 0

    evidence_texts = []
    evidence_len = []
    evidence_kw = []
    for _, row in df.iterrows():
        selected = evidence_select(
            row["disclosure_fulltext"],
            top_k_blocks=top_k_blocks,
            prefer_title=row["title_text"],
        )
        selected = clean_text(selected)
        evidence_texts.append(selected)
        evidence_len.append(len(selected))
        evidence_kw.append(sum(selected.count(k) for k in ["回购", "增持", "减持", "分红", "业绩", "处罚", "停牌", "合同", "重组", "诉讼"]))
    df["evidence_text"] = evidence_texts
    df["evidence_len"] = evidence_len
    df["evidence_kw_hits"] = evidence_kw
    return df



def merge_all(raw_df: pd.DataFrame, price_df: pd.DataFrame, text_df: pd.DataFrame) -> pd.DataFrame:
    price_tmp = normalize_pred_columns(price_df, "price")
    text_tmp = normalize_pred_columns(text_df, "text")

    base = raw_df.merge(
        price_tmp[KEY_COLS + [f"{c}_price" for c in PROB_COLS]],
        on=KEY_COLS,
        how="inner",
    )
    text_cols = KEY_COLS + [f"{c}_text" for c in PROB_COLS]
    if "label_pred" in text_tmp.columns:
        text_cols.append("label_pred")
    elif "pred_label_id" in text_tmp.columns:
        text_cols.append("pred_label_id")
    base = base.merge(text_tmp, on=KEY_COLS, how="left")
    if "label_pred" in base.columns:
        base = base.rename(columns={"label_pred": "label_pred_text"})
    if "pred_label_id" in base.columns:
        base = base.rename(columns={"pred_label_id": "label_pred_text"})
    for c in ["p_down_text", "p_neutral_text", "p_up_text"]:
        base[c] = base[c].fillna(1.0 / 3.0)
    return base



def build_gate_features(df: pd.DataFrame) -> pd.DataFrame:
    price_probs = df[["p_down_price", "p_neutral_price", "p_up_price"]].values
    text_probs = df[["p_down_text", "p_neutral_text", "p_up_text"]].values
    true_labels = df["label_id"].values

    price_true_prob = price_probs[np.arange(len(df)), true_labels]
    text_true_prob = text_probs[np.arange(len(df)), true_labels]
    df["price_true_prob"] = price_true_prob
    df["text_true_prob"] = text_true_prob
    df["gate_target"] = (text_true_prob > price_true_prob).astype(int)
    df["price_max_prob"] = price_probs.max(axis=1)
    df["text_max_prob"] = text_probs.max(axis=1)
    df["price_entropy"] = entropy_from_probs(price_probs)
    df["text_entropy"] = entropy_from_probs(text_probs)
    df["pred_agree"] = (price_probs.argmax(axis=1) == text_probs.argmax(axis=1)).astype(int)
    df["text_advantage"] = text_true_prob - price_true_prob
    df["evidence_density"] = np.where(df["evidence_len"] > 0, df["evidence_kw_hits"] / np.maximum(df["evidence_len"], 1), 0.0)
    return df



def fit_gate_model(train_meta: pd.DataFrame):
    feat_cols = [
        "has_text", "pdf_count", "need_ocr_count", "ocr_ratio", "text_len", "keyword_hits",
        "title_len", "evidence_len", "evidence_kw_hits", "evidence_density",
        "price_max_prob", "text_max_prob", "price_entropy", "text_entropy", "pred_agree",
        "p_down_price", "p_neutral_price", "p_up_price", "p_down_text", "p_neutral_text", "p_up_text",
    ]
    pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )
    pipe.fit(train_meta[feat_cols], train_meta["gate_target"])
    return pipe, feat_cols



def apply_gate(df: pd.DataFrame, gate_model, feat_cols):
    g = gate_model.predict_proba(df[feat_cols])[:, 1]
    g = np.where(df["has_text"].values == 1, g, 0.0)
    price_probs = df[["p_down_price", "p_neutral_price", "p_up_price"]].values
    text_probs = df[["p_down_text", "p_neutral_text", "p_up_text"]].values
    final_probs = (1 - g.reshape(-1, 1)) * price_probs + g.reshape(-1, 1) * text_probs
    final_probs = final_probs / final_probs.sum(axis=1, keepdims=True)
    return g, final_probs



def save_predictions(df_sub, probs, gate_values, out_path):
    pred = probs.argmax(axis=1)
    out = pd.DataFrame(
        {
            "stock_id": df_sub["stock_id"].values,
            "trade_date": df_sub["trade_date"].dt.strftime("%Y-%m-%d").values,
            "label_true": df_sub["label_id"].values,
            "label_pred": pred,
            "gate": gate_values,
            "p_down": probs[:, 0],
            "p_neutral": probs[:, 1],
            "p_up": probs[:, 2],
            "price_max_prob": df_sub["price_max_prob"].values,
            "text_max_prob": df_sub["text_max_prob"].values,
            "text_len": df_sub["text_len"].values,
            "evidence_len": df_sub["evidence_len"].values,
            "keyword_hits": df_sub["keyword_hits"].values,
            "evidence_kw_hits": df_sub["evidence_kw_hits"].values,
            "ocr_ratio": df_sub["ocr_ratio"].values,
            "pred_agree": df_sub["pred_agree"].values,
        }
    )
    out.to_csv(out_path, index=False, encoding="utf-8-sig")



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--price_pred_dir", type=str, required=True)
    parser.add_argument("--text_model_name_or_path", type=str, default="hfl/chinese-roberta-wwm-ext")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--max_length", type=int, default=192)
    parser.add_argument("--num_train_epochs", type=float, default=2.0)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--per_device_train_batch_size", type=int, default=8)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=16)
    parser.add_argument("--top_k_blocks", type=int, default=6)
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true")
    args = parser.parse_args()

    outdir = ensure_dir(args.output_dir)
    raw_df = load_dataset(args.data_path)
    raw_df = prepare_meta_features(raw_df, top_k_blocks=args.top_k_blocks)

    evidence_text_dir = Path(outdir) / "text_evidence"
    evidence_text_dir.mkdir(parents=True, exist_ok=True)

    import sys
    old_argv = sys.argv[:]
    sys.argv = [
        old_argv[0],
        "--data_path", args.data_path,
        "--output_dir", str(evidence_text_dir),
        "--model_name_or_path", args.text_model_name_or_path,
        "--text_mode", "evidence",
        "--max_length", str(args.max_length),
        "--num_train_epochs", str(args.num_train_epochs),
        "--learning_rate", str(args.learning_rate),
        "--per_device_train_batch_size", str(args.per_device_train_batch_size),
        "--per_device_eval_batch_size", str(args.per_device_eval_batch_size),
        "--train_ratio", str(args.train_ratio),
        "--val_ratio", str(args.val_ratio),
        "--test_ratio", str(args.test_ratio),
        "--seed", str(args.seed),
        "--top_k_blocks", str(args.top_k_blocks),
    ] + (["--fp16"] if args.fp16 else [])
    train_text_main()
    sys.argv = old_argv

    price_val = load_pred_csv(Path(args.price_pred_dir) / "val_predictions.csv")
    price_test = load_pred_csv(Path(args.price_pred_dir) / "test_predictions.csv")
    text_val = load_pred_csv(evidence_text_dir / "val_predictions.csv")
    text_test = load_pred_csv(evidence_text_dir / "test_predictions.csv")

    raw_val = raw_df.merge(price_val[KEY_COLS], on=KEY_COLS, how="inner")
    raw_test = raw_df.merge(price_test[KEY_COLS], on=KEY_COLS, how="inner")
    val_df = merge_all(raw_val, price_val, text_val)
    test_df = merge_all(raw_test, price_test, text_test)

    val_df = build_gate_features(val_df)
    test_df = build_gate_features(test_df)

    gate_model, feat_cols = fit_gate_model(val_df)
    val_gate, val_probs = apply_gate(val_df, gate_model, feat_cols)
    test_gate, test_probs = apply_gate(test_df, gate_model, feat_cols)

    val_metrics = build_metrics(val_df["label_id"].values, val_probs.argmax(axis=1))
    test_metrics = build_metrics(test_df["label_id"].values, test_probs.argmax(axis=1))

    summary = {
        "model": "EEGF_current_runnable_version",
        "text_model_name_or_path": args.text_model_name_or_path,
        "top_k_blocks": args.top_k_blocks,
        "max_length": args.max_length,
        "num_train_epochs": args.num_train_epochs,
        "learning_rate": args.learning_rate,
        "gate_features": feat_cols,
        "val": {k: v for k, v in val_metrics.items() if k != "classification_report"},
        "test": {k: v for k, v in test_metrics.items() if k != "classification_report"},
    }
    save_json(summary, str(Path(outdir) / "metrics.json"))
    save_report(test_metrics, str(Path(outdir) / "classification_report.txt"))
    save_predictions(val_df, val_probs, val_gate, Path(outdir) / "val_predictions.csv")
    save_predictions(test_df, test_probs, test_gate, Path(outdir) / "test_predictions.csv")

    debug_cols = [
        "stock_id", "trade_date", "label_3c", "has_text", "text_len", "keyword_hits", "title_len",
        "evidence_len", "evidence_kw_hits", "price_max_prob", "text_max_prob", "price_entropy",
        "text_entropy", "pred_agree", "gate_target", "text_advantage", "evidence_text",
    ]
    val_df[debug_cols].assign(trade_date=val_df["trade_date"].dt.strftime("%Y-%m-%d")).to_csv(
        Path(outdir) / "val_with_gate_and_meta.csv", index=False, encoding="utf-8-sig"
    )
    test_df[debug_cols].assign(trade_date=test_df["trade_date"].dt.strftime("%Y-%m-%d")).to_csv(
        Path(outdir) / "test_with_gate_and_meta.csv", index=False, encoding="utf-8-sig"
    )

    print("[OK] EEGF 训练完成")
    print(f"Test macro-F1: {test_metrics['macro_f1']:.4f}")
    print(f"结果目录: {outdir}")


if __name__ == "__main__":
    main()
