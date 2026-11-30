# baseline_a3_bert_cpu.py
# Baseline A3: Chinese pretrained Transformer fine-tuning on CPU
# - Quiet-ish logs (suppress most warnings)
# - KEEP progress bars (tqdm) for better UX
# - Robust across transformers versions (no evaluation_strategy, no tokenizer arg to Trainer)
# - Manual evaluation after training
#
# Outputs:
# - *_metrics.json, *_cm.csv, *_preds.csv, *_model/

import argparse
import json
import os
import re
import warnings
import logging
from datetime import datetime
from typing import Any, Dict, Tuple, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

# ---------------------------
# Reduce noise (but keep tqdm)
# ---------------------------
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("TRANSFORMERS_NO_CONVERSION_WARNING", "1")

warnings.filterwarnings("ignore")

for name in ["transformers", "huggingface_hub", "httpx", "datasets", "urllib3"]:
    logging.getLogger(name).setLevel(logging.ERROR)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    set_seed,
)

try:
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
except Exception:
    pass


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
    d = d.sort_values(date_col, kind="mergesort")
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


class TextClsDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = self.texts[idx]
        enc = self.tokenizer(
            x,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


class WeightedTrainer(Trainer):
    def __init__(self, class_weights: torch.Tensor, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**{k: v for k, v in inputs.items() if k != "labels"})
        logits = outputs.logits
        loss_fct = torch.nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        loss = loss_fct(logits, labels)
        return (loss, outputs) if return_outputs else loss


def main():
    p = argparse.ArgumentParser("Baseline A3: CPU BERT fine-tuning (with tqdm)")

    p.add_argument("--csv", default="data/final/dataset_2025_base.csv")
    p.add_argument("--text_col", default="disclosure_fulltext")
    p.add_argument("--label_col", default="label_3c")
    p.add_argument("--date_col", default="trade_date")
    p.add_argument("--split", choices=["time", "random"], default="time")
    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--only_nonempty", type=int, default=1)

    p.add_argument("--head_chars", type=int, default=4000)
    p.add_argument("--tail_chars", type=int, default=4000)

    p.add_argument("--model_name", default="hfl/chinese-roberta-wwm-ext")
    p.add_argument("--max_length", type=int, default=128)

    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.06)

    p.add_argument("--output_dir", default="results/main_pipeline/a3_bert")

    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    set_seed(args.seed)

    df = read_csv_with_fallback(args.csv)
    for c in [args.text_col, args.label_col, args.date_col]:
        if c not in df.columns:
            raise ValueError(f"Missing column: {c}. Available columns: {list(df.columns)}")

    df[args.label_col] = df[args.label_col].astype(str)
    df["_text"] = df[args.text_col].apply(lambda x: head_tail(x, args.head_chars, args.tail_chars))
    if args.only_nonempty:
        df = df[df["_text"] != "[EMPTY]"].copy()

    if args.split == "time":
        train_df, test_df = split_time(df, args.date_col, args.test_size)
    else:
        train_df, test_df = split_random(df, args.test_size, args.seed)

    labels_all = sorted(list(set(train_df[args.label_col]) | set(test_df[args.label_col])))
    label2id = {lab: i for i, lab in enumerate(labels_all)}
    id2label = {i: lab for lab, i in label2id.items()}

    y_train = [label2id[x] for x in train_df[args.label_col].tolist()]
    y_test = [label2id[x] for x in test_df[args.label_col].tolist()]

    print(f"train={len(y_train)}  test={len(y_test)}  labels={labels_all}")
    print("test label distribution:", counts_dict(test_df[args.label_col].tolist()))
    print("[LOAD] tokenizer + model ...")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(labels_all),
        id2label=id2label,
        label2id=label2id,
    )

    train_counts = np.bincount(np.array(y_train), minlength=len(labels_all)).astype(np.float32)
    inv = 1.0 / np.maximum(train_counts, 1.0)
    class_weights = inv / inv.mean()
    class_weights_t = torch.tensor(class_weights, dtype=torch.float32)

    train_ds = TextClsDataset(train_df["_text"].tolist(), y_train, tokenizer, args.max_length)
    test_ds = TextClsDataset(test_df["_text"].tolist(), y_test, tokenizer, args.max_length)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"a3_{args.split}_bert_maxlen{args.max_length}_ep{args.epochs}_bs{args.batch_size}_ga{args.grad_accum}_lr{args.lr}_{run_id}"
    out_prefix = os.path.join(args.output_dir, base)
    model_out_dir = out_prefix + "_model"
    os.makedirs(model_out_dir, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=model_out_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        logging_steps=999999,   # keep progress bar, avoid spam logs
        save_strategy="no",
        report_to=[],
        fp16=False,
        bf16=False,
        dataloader_num_workers=0,
        seed=args.seed,
        disable_tqdm=False,     # <-- show progress bars
    )

    trainer = WeightedTrainer(
        class_weights=class_weights_t,
        model=model,
        args=training_args,
        train_dataset=train_ds,
    )

    print("[TRAIN] start ...")
    trainer.train()

    print("[PREDICT] on test ...")
    pred_out = trainer.predict(test_ds)
    logits = pred_out.predictions
    preds = np.argmax(logits, axis=1)

    acc = accuracy_score(y_test, preds)
    macro_f1 = f1_score(y_test, preds, average="macro")
    weighted_f1 = f1_score(y_test, preds, average="weighted")

    print(f"[MODEL] {args.model_name}")
    print(f"accuracy={acc:.4f}  macro_f1={macro_f1:.4f}  weighted_f1={weighted_f1:.4f}\n")
    print(classification_report(y_test, preds, target_names=labels_all, digits=4))

    cm = confusion_matrix(y_test, preds, labels=list(range(len(labels_all))))
    print("confusion_matrix (labels order):", labels_all)
    print(cm)

    model.save_pretrained(model_out_dir)
    tokenizer.save_pretrained(model_out_dir)

    pd.DataFrame(
        cm,
        index=[f"true_{lab}" for lab in labels_all],
        columns=[f"pred_{lab}" for lab in labels_all],
    ).to_csv(out_prefix + "_cm.csv", encoding="utf-8-sig", index=True)

    probs = torch.softmax(torch.tensor(logits), dim=1).numpy()
    pred_labels = [id2label[int(i)] for i in preds]
    true_labels = [id2label[int(i)] for i in y_test]
    pred_prob = probs.max(axis=1).tolist()

    pd.DataFrame({"y_true": true_labels, "y_pred": pred_labels, "p_pred": pred_prob}).to_csv(
        out_prefix + "_preds.csv", index=False, encoding="utf-8-sig"
    )

    payload = {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "labels_order": labels_all,
        "train_label_counts": counts_dict(train_df[args.label_col].tolist()),
        "test_label_counts": counts_dict(test_df[args.label_col].tolist()),
        "class_weights": class_weights.tolist(),
        "model_dir": model_out_dir,
        "config": vars(args),
    }
    with open(out_prefix + "_metrics.json", "w", encoding="utf-8") as f:
        json.dump(to_jsonable(payload), f, ensure_ascii=False, indent=2)

    print("Saved outputs:")
    print(" metrics:", out_prefix + "_metrics.json")
    print(" cm     :", out_prefix + "_cm.csv")
    print(" preds  :", out_prefix + "_preds.csv")
    print(" model  :", model_out_dir)


if __name__ == "__main__":
    main()



#依赖：python -m pip install -U torch transformers accelerate scikit-learn pandas numpy
#python baseline_a3_bert_cpu.py --csv dataset_2025_base.csv --text_col disclosure_fulltext --label_col label_3c --date_col trade_date --split time --only_nonempty 1 --head_chars 4000 --tail_chars 4000 --model_name hfl/chinese-roberta-wwm-ext --max_length 256 --epochs 1 --batch_size 4 --grad_accum 4 --lr 2e-5 --output_dir "outputs\a3_bert"
#A3-Opt1（最优先）：把 max_length 降到 128，epochs 提到 2：python baseline_a3_bert_cpu.py --csv dataset_2025_base.csv --text_col disclosure_fulltext --label_col label_3c --date_col trade_date --split time --only_nonempty 1 --head_chars 4000 --tail_chars 4000 --model_name hfl/chinese-roberta-wwm-ext --max_length 128 --epochs 2 --batch_size 4 --grad_accum 4 --lr 2e-5 --output_dir "outputs\a3_bert"
#把 class weights 调得“更温和”：python baseline_a3_bert_cpu.py --csv dataset_2025_base.csv --text_col disclosure_fulltext --label_col label_3c --date_col trade_date --split time --only_nonempty 1 --head_chars 4000 --tail_chars 4000 --model_name hfl/chinese-roberta-wwm-ext --max_length 128 --epochs 2 --batch_size 4 --grad_accum 4 --lr 1e-5 --output_dir "outputs\a3_bert"
