# baseline_a2_fasttext.py
# Baseline A2: fastText supervised (CPU)
# Windows + NumPy 2.0 compatibility:
# - DO NOT call model.predict() (fastText python wrapper triggers np.array(..., copy=False))
# - Use underlying pybind: model.f.predict(text, k, threshold, on_unicode_error)
#   which returns List[Tuple[float, str]] (prob, label)

import argparse
import json
import os
import re
from datetime import datetime
from typing import Any, Tuple, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

try:
    import fasttext  # fasttext / fasttext-wheel
except Exception as e:
    fasttext = None
    _FASTTEXT_IMPORT_ERROR = e


def read_csv_with_fallback(path: str) -> pd.DataFrame:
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


def tokenize_char_level(s: str) -> str:
    """
    fastText needs whitespace-separated tokens.
    For Chinese, a strong baseline is: remove whitespace, then split into characters.
    """
    s = normalize_text(s)
    s = re.sub(r"\s+", "", s)
    if not s:
        return ""
    # NOTE: keep every char (including digits/punct) as a token
    return " ".join(list(s))


def write_fasttext_file(path: str, texts: List[str], labels: List[str]):
    with open(path, "w", encoding="utf-8") as f:
        for y, x in zip(labels, texts):
            f.write(f"__label__{y} {x}\n")


def parse_fasttext_line(line: str) -> Tuple[str, str]:
    line = line.strip()
    if not line:
        return "", ""
    parts = line.split(" ", 1)
    if len(parts) == 1:
        return parts[0], ""
    return parts[0], parts[1]


def strip_label_prefix(ft_label: str) -> str:
    if ft_label.startswith("__label__"):
        return ft_label[len("__label__") :]
    return ft_label


def fasttext_predict_safe(model, tokenized_text: str, k: int = 1, threshold: float = 0.0, on_unicode_error: str = "replace"):
    """
    Safe predict on Windows + NumPy 2.0:
    - Use model.f.predict(text, k, threshold, on_unicode_error) -> List[Tuple[float, str]]
    - Parse to (labels, probs) lists.
    """
    if not tokenized_text or not tokenized_text.strip():
        return [], []

    if hasattr(model, "f"):
        # Signature (from your error): predict(self, arg0: str, arg1: int, arg2: float, arg3: str) -> List[Tuple[float, str]]
        pairs = model.f.predict(tokenized_text, int(k), float(threshold), str(on_unicode_error))

        labels: List[str] = []
        probs: List[float] = []

        for item in pairs:
            # item could be (prob, label) or (label, prob) depending on build; handle both
            if not isinstance(item, tuple) or len(item) != 2:
                continue
            a, b = item
            if isinstance(a, (float, int)) and isinstance(b, str):
                probs.append(float(a))
                labels.append(b)
            elif isinstance(b, (float, int)) and isinstance(a, str):
                probs.append(float(b))
                labels.append(a)
            else:
                # fallback stringify
                labels.append(str(b))
                try:
                    probs.append(float(a))
                except Exception:
                    probs.append(0.0)

        return labels, probs

    # Last resort (may crash on NumPy2 in some builds)
    return model.predict(tokenized_text, k=k)


def main():
    p = argparse.ArgumentParser("Baseline A2: fastText supervised (CPU)")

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

    # tokenization
    p.add_argument("--tokenize", choices=["char"], default="char")

    # fastText params
    p.add_argument("--lr", type=float, default=0.3)
    p.add_argument("--epoch", type=int, default=25)
    p.add_argument("--wordNgrams", type=int, default=2)
    p.add_argument("--dim", type=int, default=100)
    p.add_argument("--loss", choices=["softmax", "hs", "ova"], default="softmax")
    p.add_argument("--minCount", type=int, default=2)
    p.add_argument("--bucket", type=int, default=200000)
    p.add_argument("--thread", type=int, default=max(1, os.cpu_count() or 1))

    # predict settings
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--threshold", type=float, default=0.0)
    p.add_argument("--on_unicode_error", choices=["strict", "ignore", "replace"], default="replace")

    # outputs
    p.add_argument("--output_dir", default="results/main_pipeline/a2_fasttext")

    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    if fasttext is None:
        print("ERROR: fasttext import failed. Please install one of the following:")
        print("  python -m pip install -U fasttext-wheel")
        print("  or: python -m pip install -U fasttext")
        print("Import error:", _FASTTEXT_IMPORT_ERROR)
        return

    df = read_csv_with_fallback(args.csv)
    for c in [args.text_col, args.label_col, args.date_col]:
        if c not in df.columns:
            raise ValueError(f"Missing column: {c}. Available columns: {list(df.columns)}")

    df[args.label_col] = df[args.label_col].astype(str)
    df["_raw"] = df[args.text_col].apply(lambda x: head_tail(x, args.head_chars, args.tail_chars))

    if args.only_nonempty:
        df = df[df["_raw"] != "[EMPTY]"].copy()

    if args.split == "time":
        train_df, test_df = split_time(df, args.date_col, args.test_size)
    else:
        train_df, test_df = split_random(df, args.test_size, args.seed)

    if args.tokenize == "char":
        train_text = train_df["_raw"].apply(tokenize_char_level).tolist()
        test_text = test_df["_raw"].apply(tokenize_char_level).tolist()
    else:
        raise ValueError("Only char tokenization is supported in this baseline script.")

    y_train = train_df[args.label_col].tolist()
    y_test = test_df[args.label_col].tolist()

    labels_all = sorted(list(set(y_train) | set(y_test)))
    print(f"train={len(y_train)}  test={len(y_test)}  labels={labels_all}")
    print("test label distribution:", counts_dict(y_test))

    # Majority baseline
    majority = pd.Series(y_train).value_counts().idxmax()
    y_pred_maj = [majority] * len(y_test)
    maj_acc = accuracy_score(y_test, y_pred_maj)
    maj_mf1 = f1_score(y_test, y_pred_maj, average="macro")
    print(f"[MAJORITY baseline] predict='{majority}'  accuracy={maj_acc:.4f}  macro_f1={maj_mf1:.4f}")

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"a2_{args.split}_fasttext_char_h{args.head_chars}_t{args.tail_chars}_lr{args.lr}_ep{args.epoch}_wng{args.wordNgrams}_dim{args.dim}_{run_id}"
    out_prefix = os.path.join(args.output_dir, base)

    train_path = out_prefix + "_train.txt"
    test_path = out_prefix + "_test.txt"
    write_fasttext_file(train_path, train_text, y_train)
    write_fasttext_file(test_path, test_text, y_test)

    print("Saved fastText data:")
    print(" train:", train_path)
    print(" test :", test_path)

    print("[TRAIN] fastText supervised ...")
    model = fasttext.train_supervised(
        input=train_path,
        lr=args.lr,
        epoch=args.epoch,
        wordNgrams=args.wordNgrams,
        dim=args.dim,
        loss=args.loss,
        minCount=args.minCount,
        bucket=args.bucket,
        thread=args.thread,
        verbose=2,
    )

    model_path = out_prefix + ".bin"
    model.save_model(model_path)
    print("Saved model:", model_path)

    # Eval
    gold, pred, prob = [], [], []
    with open(test_path, "r", encoding="utf-8") as f:
        for line in f:
            lb, txt = parse_fasttext_line(line)
            if not lb:
                continue
            y_true = strip_label_prefix(lb)
            gold.append(y_true)

            if not txt.strip():
                pred.append(majority)
                prob.append(0.0)
                continue

            y_hat_list, y_p_list = fasttext_predict_safe(
                model,
                txt,
                k=args.k,
                threshold=args.threshold,
                on_unicode_error=args.on_unicode_error,
            )

            # y_hat_list contains strings like "__label__neutral"
            y_hat = strip_label_prefix(y_hat_list[0]) if y_hat_list else majority
            p_hat = float(y_p_list[0]) if y_p_list else 0.0

            pred.append(y_hat)
            prob.append(p_hat)

    acc = accuracy_score(gold, pred)
    macro_f1 = f1_score(gold, pred, average="macro")
    weighted_f1 = f1_score(gold, pred, average="weighted")

    print(f"[MODEL] fastText tokenize={args.tokenize} wordNgrams={args.wordNgrams} lr={args.lr} epoch={args.epoch} dim={args.dim} loss={args.loss}")
    print(f"accuracy={acc:.4f}  macro_f1={macro_f1:.4f}  weighted_f1={weighted_f1:.4f}\n")
    print(classification_report(gold, pred, digits=4))

    label_order = labels_all
    cm = confusion_matrix(gold, pred, labels=label_order)
    print("confusion_matrix (labels order):", label_order)
    print(cm)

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
        "test_label_counts": counts_dict(gold),
        "train_label_counts": counts_dict(y_train),
        "config": vars(args),
        "train_file": train_path,
        "test_file": test_path,
        "model_file": model_path,
    }

    with open(out_prefix + "_metrics.json", "w", encoding="utf-8") as f:
        json.dump(to_jsonable(metrics_payload), f, ensure_ascii=False, indent=2)

    pd.DataFrame({"y_true": gold, "y_pred": pred, "p_pred": prob}).to_csv(
        out_prefix + "_preds.csv", index=False, encoding="utf-8-sig"
    )

    print("Saved outputs:")
    print(" metrics:", out_prefix + "_metrics.json")
    print(" cm     :", out_prefix + "_cm.csv")
    print(" preds  :", out_prefix + "_preds.csv")


if __name__ == "__main__":
    main()
#python baseline_a2_fasttext.py --csv dataset_2025_base.csv --text_col disclosure_fulltext --label_col label_3c --date_col trade_date --split time --only_nonempty 1 --head_chars 4000 --tail_chars 4000 --tokenize char --lr 0.3 --epoch 25 --wordNgrams 2 --dim 100 --loss softmax --minCount 2 --bucket 200000 --thread 8 --k 1 --threshold 0.0 --on_unicode_error replace --output_dir "outputs\a2_fasttext"
#如遇问题：python -m pip install --force-reinstall "numpy==1.26.4"之后跑上述
#A2-Opt1：切换到 OVA：python baseline_a2_fasttext.py --csv dataset_2025_base.csv --text_col disclosure_fulltext --label_col label_3c --date_col trade_date --split time --only_nonempty 1 --head_chars 4000 --tail_chars 4000 --tokenize char --lr 0.2 --epoch 40 --wordNgrams 2 --dim 100 --loss ova --minCount 2 --bucket 200000 --thread 8 --k 1 --threshold 0.0 --on_unicode_error replace --output_dir "outputs\a2_fasttext"
#A2-Opt2：增加 ngram（3）：python baseline_a2_fasttext.py --csv dataset_2025_base.csv --text_col disclosure_fulltext --label_col label_3c --date_col trade_date --split time --only_nonempty 1 --head_chars 4000 --tail_chars 4000 --tokenize char --lr 0.3 --epoch 25 --wordNgrams 3 --dim 100 --loss softmax --minCount 2 --bucket 200000 --thread 8 --k 1 --threshold 0.0 --on_unicode_error replace --output_dir "outputs\a2_fasttext"
