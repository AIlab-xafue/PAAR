# Baseline A1: TF-IDF + LinearSVC/LogReg with head+tail truncation (CPU friendly)
#权威性：经典文本分类强基线，学术界/工业界都默认要有。
#改动1：class_weight='balanced'（SVM/LogReg 都有）#改动2：限制输入长度：统一把 disclosure_fulltext 变成“头+尾”的短文本（例如各取 2000～4000 字符），否则 TF-IDF 会被巨长正文模板淹没
# 修复: JSON serialization for numpy/pandas numeric types on Windows.

import argparse
import json
import os
import re
from datetime import datetime
from typing import Tuple, Dict, Any

import numpy as np
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.svm import LinearSVC


def read_csv_with_fallback(path: str) -> pd.DataFrame:
    """Try common encodings for Chinese datasets."""
    encodings = ["utf-8", "utf-8-sig", "gb18030"]
    last_err = None
    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception as e:
            last_err = e
    raise last_err


def normalize_text(s: Any) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    s = str(s)
    s = s.replace("\r", "\n")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def head_tail(s: Any, head_chars: int, tail_chars: int) -> str:
    """Long-document trick: keep head + tail, replace empty with [EMPTY]."""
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


def split_time(df: pd.DataFrame, date_col: str, test_size: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    d = df.copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    d = d.sort_values(date_col, kind="mergesort")  # stable sort
    split_idx = int(len(d) * (1 - test_size))
    return d.iloc[:split_idx], d.iloc[split_idx:]


def split_random(df: pd.DataFrame, test_size: float, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    d = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    split_idx = int(len(d) * (1 - test_size))
    return d.iloc[:split_idx], d.iloc[split_idx:]


def make_vectorizer(
    analyzer: str,
    ngram_min: int,
    ngram_max: int,
    min_df: int,
    max_df: float,
    max_features: int,
) -> TfidfVectorizer:
    """
    For Chinese, char n-grams are a very strong segmentation-free baseline.
    """
    if analyzer not in {"word", "char"}:
        raise ValueError("analyzer must be 'word' or 'char'")
    return TfidfVectorizer(
        analyzer=analyzer,
        ngram_range=(ngram_min, ngram_max),
        min_df=min_df,
        max_df=max_df,
        max_features=max_features if max_features > 0 else None,
        sublinear_tf=True,
        norm="l2",
    )


def make_model(model_name: str, class_weight: str, C: float, seed: int):
    cw = None if class_weight == "none" else "balanced"

    if model_name == "linearsvc":
        return LinearSVC(C=C, class_weight=cw, random_state=seed)

    if model_name == "logreg":
        return LogisticRegression(
            C=C,
            class_weight=cw,
            solver="saga",
            penalty="l2",
            max_iter=3000,
            n_jobs=-1,
            multi_class="multinomial",
            random_state=seed,
        )

    raise ValueError("model must be 'linearsvc' or 'logreg'")


def to_jsonable(obj: Any) -> Any:
    """Convert numpy/pandas types to JSON-serializable Python types."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(x) for x in obj]
    return obj


def counts_dict(labels_list) -> Dict[str, int]:
    d = pd.Series(labels_list).value_counts().to_dict()
    return {str(k): int(v) for k, v in d.items()}


def main():
    p = argparse.ArgumentParser("Baseline A1: TF-IDF + LinearSVC/LogReg (CPU)")

    # data
    p.add_argument("--csv", default="data/final/dataset_2025_base.csv")
    p.add_argument("--text_col", default="disclosure_fulltext")
    p.add_argument("--label_col", default="label_3c")
    p.add_argument("--date_col", default="trade_date")
    p.add_argument("--split", choices=["time", "random"], default="time")
    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--only_nonempty", type=int, default=1)

    # long text handling
    p.add_argument("--head_chars", type=int, default=4000)
    p.add_argument("--tail_chars", type=int, default=4000)

    # tfidf
    p.add_argument("--analyzer", choices=["word", "char"], default="char")
    p.add_argument("--ngram_min", type=int, default=2)
    p.add_argument("--ngram_max", type=int, default=4)
    p.add_argument("--min_df", type=int, default=2)
    p.add_argument("--max_df", type=float, default=0.95)
    p.add_argument("--max_features", type=int, default=200000)

    # model
    p.add_argument("--model", choices=["linearsvc", "logreg"], default="linearsvc")
    p.add_argument("--class_weight", choices=["none", "balanced"], default="balanced")
    p.add_argument("--C", type=float, default=1.0)

    # outputs
    p.add_argument("--topn", type=int, default=30)
    p.add_argument("--output_dir", default="results/main_pipeline/a1_tfidf")

    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    df = read_csv_with_fallback(args.csv)

    for c in [args.text_col, args.label_col, args.date_col]:
        if c not in df.columns:
            raise ValueError(f"Missing column: {c}. Available columns: {list(df.columns)}")

    # normalize
    df[args.label_col] = df[args.label_col].astype(str)
    df["_text"] = df[args.text_col].apply(lambda x: head_tail(x, args.head_chars, args.tail_chars))

    if args.only_nonempty:
        df = df[df["_text"] != "[EMPTY]"].copy()

    # split
    if args.split == "time":
        train_df, test_df = split_time(df, args.date_col, args.test_size)
    else:
        train_df, test_df = split_random(df, args.test_size, args.seed)

    X_train_raw = train_df["_text"].tolist()
    y_train = train_df[args.label_col].tolist()
    X_test_raw = test_df["_text"].tolist()
    y_test = test_df[args.label_col].tolist()

    all_labels = sorted(list(set(y_train) | set(y_test)))

    print(f"train={len(y_train)}  test={len(y_test)}  labels={all_labels}")
    print("test label distribution:", counts_dict(y_test))

    # Majority baseline (use TRAIN majority)
    majority = pd.Series(y_train).value_counts().idxmax()
    y_pred_maj = [majority] * len(y_test)
    maj_acc = accuracy_score(y_test, y_pred_maj)
    maj_mf1 = f1_score(y_test, y_pred_maj, average="macro")
    print(f"[MAJORITY baseline] predict='{majority}'  accuracy={maj_acc:.4f}  macro_f1={maj_mf1:.4f}")

    # TF-IDF
    vectorizer = make_vectorizer(
        analyzer=args.analyzer,
        ngram_min=args.ngram_min,
        ngram_max=args.ngram_max,
        min_df=args.min_df,
        max_df=args.max_df,
        max_features=args.max_features,
    )
    X_train = vectorizer.fit_transform(X_train_raw)
    X_test = vectorizer.transform(X_test_raw)

    # Model
    model = make_model(args.model, args.class_weight, args.C, args.seed)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Use model's internal class order for consistent reporting
    label_order = list(model.classes_)

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    weighted_f1 = f1_score(y_test, y_pred, average="weighted")

    print(f"[MODEL] {args.model}  analyzer={args.analyzer} ngram={args.ngram_min}-{args.ngram_max}  C={args.C}  class_weight={args.class_weight}")
    print(f"accuracy={acc:.4f}  macro_f1={macro_f1:.4f}  weighted_f1={weighted_f1:.4f}\n")
    print(classification_report(y_test, y_pred, digits=4))

    cm = confusion_matrix(y_test, y_pred, labels=label_order)
    print("confusion_matrix (labels order):", label_order)
    print(cm)

    # Save artifacts
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = (
        f"a1_{args.split}_{args.model}_{args.analyzer}_{args.ngram_min}-{args.ngram_max}"
        f"_h{args.head_chars}_t{args.tail_chars}_cw{args.class_weight}_C{args.C}_{run_id}"
    )
    out_prefix = os.path.join(args.output_dir, base)

    joblib.dump(
        {"vectorizer": vectorizer, "model": model, "labels_order": label_order, "config": vars(args)},
        out_prefix + ".joblib",
    )

    pd.DataFrame(
        cm,
        index=[f"true_{l}" for l in label_order],
        columns=[f"pred_{l}" for l in label_order],
    ).to_csv(out_prefix + "_cm.csv", encoding="utf-8-sig", index=True)

    metrics_payload = {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "majority_label": str(majority),
        "majority_accuracy": float(maj_acc),
        "majority_macro_f1": float(maj_mf1),
        "labels_order": label_order,
        "test_label_counts": counts_dict(y_test),
        "train_label_counts": counts_dict(y_train),
        "config": vars(args),
    }

    with open(out_prefix + "_metrics.json", "w", encoding="utf-8") as f:
        json.dump(to_jsonable(metrics_payload), f, ensure_ascii=False, indent=2)

    # Top features (global interpretability)
    try:
        feature_names = np.array(vectorizer.get_feature_names_out())
        coef = getattr(model, "coef_", None)

        if coef is not None:
            # coef rows correspond to model.classes_ order
            with open(out_prefix + "_top_features.txt", "w", encoding="utf-8") as f:
                f.write(f"labels order: {label_order}\n")
                f.write(f"model: {args.model}\n")
                f.write(f"vectorizer: analyzer={args.analyzer}, ngram={args.ngram_min}-{args.ngram_max}\n\n")

                # Binary case: coef shape (1, n_features). We can still show "positive class vs negative class"
                if coef.shape[0] == 1 and len(label_order) == 2:
                    w = coef[0]
                    pos_lab = label_order[1]
                    neg_lab = label_order[0]

                    top_pos = np.argsort(w)[-args.topn:][::-1]
                    top_neg = np.argsort(w)[: args.topn]

                    f.write(f"== {pos_lab} vs {neg_lab} : top +weights (towards {pos_lab}) ==\n")
                    for idx in top_pos:
                        f.write(f"{w[idx]: .6f}\t{feature_names[idx]}\n")

                    f.write(f"\n== {pos_lab} vs {neg_lab} : top -weights (towards {neg_lab}) ==\n")
                    for idx in top_neg:
                        f.write(f"{w[idx]: .6f}\t{feature_names[idx]}\n")
                    f.write("\n")
                else:
                    for i, lab in enumerate(label_order):
                        w = coef[i]
                        top_pos = np.argsort(w)[-args.topn:][::-1]
                        top_neg = np.argsort(w)[: args.topn]

                        f.write(f"== {lab} : top +weights ==\n")
                        for idx in top_pos:
                            f.write(f"{w[idx]: .6f}\t{feature_names[idx]}\n")

                        f.write(f"\n== {lab} : top -weights ==\n")
                        for idx in top_neg:
                            f.write(f"{w[idx]: .6f}\t{feature_names[idx]}\n")
                        f.write("\n\n")

            print(f"Saved top features to: {out_prefix}_top_features.txt")
    except Exception as e:
        print("Skip top features due to error:", e)

    print(f"Saved model + metrics to: {out_prefix}.*")


if __name__ == "__main__":
    main()

#python baseline_a1_tfidf_svm.py --csv dataset_2025_base.csv --text_col disclosure_fulltext --label_col label_3c --date_col trade_date --split time --only_nonempty 1 --head_chars 4000 --tail_chars 4000 --analyzer char --ngram_min 2 --ngram_max 4 --min_df 2 --max_df 0.95 --max_features 200000 --model linearsvc --class_weight balanced --C 1.0 --output_dir "outputs\a1_tfidf"
