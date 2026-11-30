import os
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import argparse
import inspect
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import Dataset

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

from common import clean_text, evidence_select, maybe_get_title_col

LABEL2ID = {'down': 0, 'neutral': 1, 'up': 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
LABEL_ORDER = ['down', 'neutral', 'up']


class TextDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt',
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item['labels'] = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return item


class WeightedTrainer(Trainer):
    def __init__(self, class_weights=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get('labels')
        outputs = model(**inputs)
        logits = outputs.get('logits')
        if self.class_weights is not None:
            loss_fct = torch.nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        else:
            loss_fct = torch.nn.CrossEntropyLoss()
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def parse_args():
    parser = argparse.ArgumentParser(description='Train text BERT baseline for stock trend classification.')
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--model_name_or_path', type=str, required=True)
    parser.add_argument('--text_mode', type=str, default='headtail', choices=['head', 'tail', 'headtail', 'full', 'evidence'])
    parser.add_argument('--max_length', type=int, default=128)
    parser.add_argument('--num_train_epochs', type=float, default=2.0)
    parser.add_argument('--learning_rate', type=float, default=1e-5)
    parser.add_argument('--per_device_train_batch_size', type=int, default=8)
    parser.add_argument('--per_device_eval_batch_size', type=int, default=16)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fp16', action='store_true')
    parser.add_argument('--top_k_blocks', type=int, default=6)
    parser.add_argument('--train_end_date', type=str, default='2025-09-10')
    parser.add_argument('--val_end_date', type=str, default='2025-10-22')
    parser.add_argument('--train_ratio', type=float, default=None)
    parser.add_argument('--val_ratio', type=float, default=None)
    parser.add_argument('--test_ratio', type=float, default=None)
    parser.add_argument('--train_only_has_text', action='store_true')
    parser.add_argument('--keep_no_text_uniform', action='store_true')
    return parser.parse_args()


def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)


def normalize_text(x) -> str:
    if pd.isna(x):
        return ''
    return str(x).replace('\x00', ' ').strip()


def build_text(text: str, max_chars: int, mode: str, title: str = '', top_k_blocks: int = 6) -> str:
    text = normalize_text(text)
    title = clean_text(title)
    if not text:
        return '[NO_TEXT]'

    if mode == 'evidence':
        evidence = evidence_select(text, top_k_blocks=top_k_blocks, prefer_title=title)
        parts = []
        if title:
            parts.append('[TITLE] ' + title)
        if evidence:
            parts.append('[BODY] ' + evidence)
        merged = ' '.join(parts).strip()
        return merged[:max_chars] if merged else '[NO_TEXT]'

    if mode == 'full':
        return text[:max_chars]
    if len(text) <= max_chars:
        return text
    if mode == 'head':
        return text[:max_chars]
    if mode == 'tail':
        return text[-max_chars:]
    half = max_chars // 2
    head = text[:half]
    tail = text[-half:]
    return head + '\n[SEP_TEXT]\n' + tail


def map_label(v):
    if pd.isna(v):
        return None
    s = str(v).strip().lower()
    if s in LABEL2ID:
        return LABEL2ID[s]
    try:
        iv = int(float(v))
        if iv in ID2LABEL:
            return iv
    except Exception:
        pass
    raise ValueError(f'Unrecognized label_3c: {v}')


def load_base_dataframe(data_path: str) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    required = ['stock_id', 'trade_date', 'label_3c', 'disclosure_fulltext']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f'Missing required columns: {missing}')

    df['trade_date'] = pd.to_datetime(df['trade_date'])
    df = df.sort_values(['trade_date', 'stock_id']).reset_index(drop=True)
    df['disclosure_fulltext'] = df['disclosure_fulltext'].fillna('').astype(str)
    df['has_text'] = (df['disclosure_fulltext'].str.len() > 0).astype(int)
    df['label_id'] = df['label_3c'].apply(map_label)
    df = df[df['label_id'].notna()].copy()
    df['label_id'] = df['label_id'].astype(int)
    return df


def load_and_split(data_path: str, train_end_date: str, val_end_date: str):
    df = load_base_dataframe(data_path)
    train_end = pd.to_datetime(train_end_date)
    val_end = pd.to_datetime(val_end_date)

    train_df = df[df['trade_date'] <= train_end].copy()
    val_df = df[(df['trade_date'] > train_end) & (df['trade_date'] <= val_end)].copy()
    test_df = df[df['trade_date'] > val_end].copy()

    if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
        raise ValueError('Empty split after applying date boundaries.')
    return train_df, val_df, test_df


def load_and_split_by_ratio(data_path: str, train_ratio: float, val_ratio: float, test_ratio: float):
    df = load_base_dataframe(data_path)
    total = train_ratio + val_ratio + test_ratio
    if not np.isclose(total, 1.0):
        raise ValueError('train_ratio + val_ratio + test_ratio must equal 1.0')

    unique_dates = np.array(sorted(df['trade_date'].dt.normalize().unique()))
    n_dates = len(unique_dates)
    cut1 = int(n_dates * train_ratio)
    cut2 = int(n_dates * (train_ratio + val_ratio))
    train_dates = set(unique_dates[:cut1])
    val_dates = set(unique_dates[cut1:cut2])
    test_dates = set(unique_dates[cut2:])

    train_df = df[df['trade_date'].dt.normalize().isin(train_dates)].copy()
    val_df = df[df['trade_date'].dt.normalize().isin(val_dates)].copy()
    test_df = df[df['trade_date'].dt.normalize().isin(test_dates)].copy()

    if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
        raise ValueError('Empty split after applying ratios.')
    return train_df, val_df, test_df


def compute_metrics_from_logits(logits, labels) -> Dict[str, float]:
    preds = np.argmax(logits, axis=1)
    return {
        'accuracy': float(accuracy_score(labels, preds)),
        'macro_f1': float(f1_score(labels, preds, average='macro')),
        'balanced_accuracy': float(balanced_accuracy_score(labels, preds)),
        'f1_down': float(f1_score(labels, preds, labels=[0], average='macro', zero_division=0)),
        'f1_neutral': float(f1_score(labels, preds, labels=[1], average='macro', zero_division=0)),
        'f1_up': float(f1_score(labels, preds, labels=[2], average='macro', zero_division=0)),
    }


def compute_metrics_for_trainer(eval_pred):
    logits, labels = eval_pred
    return compute_metrics_from_logits(logits, labels)


def classification_report_text(y_true: np.ndarray, y_pred: np.ndarray) -> str:
    return classification_report(y_true, y_pred, target_names=LABEL_ORDER, digits=4, zero_division=0)


def make_predictions(trainer: Trainer, dataset: Dataset) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pred_output = trainer.predict(dataset)
    logits = pred_output.predictions
    labels = pred_output.label_ids
    probs = torch.softmax(torch.tensor(logits), dim=1).numpy()
    preds = np.argmax(probs, axis=1)
    return labels, preds, probs


def fill_all_rows_predictions(full_df: pd.DataFrame, sub_df: pd.DataFrame, probs_sub: np.ndarray, keep_no_text_uniform: bool) -> pd.DataFrame:
    out = full_df[['stock_id', 'trade_date', 'label_id', 'label_3c', 'has_text']].copy().reset_index(drop=True)
    out['p_down'] = np.nan
    out['p_neutral'] = np.nan
    out['p_up'] = np.nan

    sub_key = sub_df[['stock_id', 'trade_date']].copy()
    sub_key['idx_sub'] = np.arange(len(sub_key))
    merged = out.merge(sub_key, on=['stock_id', 'trade_date'], how='left')
    has_pred = merged['idx_sub'].notna().values
    idx_sub = merged.loc[has_pred, 'idx_sub'].astype(int).values
    out.loc[has_pred, 'p_down'] = probs_sub[idx_sub, 0]
    out.loc[has_pred, 'p_neutral'] = probs_sub[idx_sub, 1]
    out.loc[has_pred, 'p_up'] = probs_sub[idx_sub, 2]

    missing_pred = out['p_down'].isna().values
    if keep_no_text_uniform:
        out.loc[missing_pred, 'p_down'] = 1.0 / 3.0
        out.loc[missing_pred, 'p_neutral'] = 1.0 / 3.0
        out.loc[missing_pred, 'p_up'] = 1.0 / 3.0
    else:
        out.loc[missing_pred, 'p_down'] = 0.0
        out.loc[missing_pred, 'p_neutral'] = 1.0
        out.loc[missing_pred, 'p_up'] = 0.0

    out['label_true'] = out['label_id'].astype(int)
    out['label_pred'] = out[['p_down', 'p_neutral', 'p_up']].values.argmax(axis=1).astype(int)
    return out


def save_prediction_outputs(
    prefix: str,
    trainer: Trainer,
    dataset: Dataset,
    full_df: pd.DataFrame,
    sub_df: pd.DataFrame,
    outdir: str,
    keep_no_text_uniform: bool,
):
    labels_sub, preds_sub, probs_sub = make_predictions(trainer, dataset)
    sub_metrics = compute_metrics_from_logits(np.log(probs_sub + 1e-12), labels_sub)
    report_sub = classification_report_text(labels_sub, preds_sub)

    all_pred_df = fill_all_rows_predictions(full_df, sub_df, probs_sub, keep_no_text_uniform=keep_no_text_uniform)
    y_all = all_pred_df['label_true'].values
    p_all = all_pred_df[['p_down', 'p_neutral', 'p_up']].values
    pred_all = p_all.argmax(axis=1)
    all_metrics = {
        'accuracy': float(accuracy_score(y_all, pred_all)),
        'macro_f1': float(f1_score(y_all, pred_all, average='macro')),
        'balanced_accuracy': float(balanced_accuracy_score(y_all, pred_all)),
        'f1_down': float(f1_score(y_all, pred_all, labels=[0], average='macro', zero_division=0)),
        'f1_neutral': float(f1_score(y_all, pred_all, labels=[1], average='macro', zero_division=0)),
        'f1_up': float(f1_score(y_all, pred_all, labels=[2], average='macro', zero_division=0)),
    }
    report_all = classification_report_text(y_all, pred_all)

    save_df = all_pred_df[['stock_id', 'trade_date', 'label_true', 'label_pred', 'p_down', 'p_neutral', 'p_up']].copy()
    save_df['trade_date'] = pd.to_datetime(save_df['trade_date']).dt.strftime('%Y-%m-%d')
    save_df.to_csv(Path(outdir) / f'{prefix}_predictions.csv', index=False, encoding='utf-8-sig')

    with open(Path(outdir) / f'{prefix}_classification_report.txt', 'w', encoding='utf-8') as f:
        f.write('[all_days]\n')
        f.write(report_all)
        f.write('\n\n[text_present_only]\n')
        f.write(report_sub)

    with open(Path(outdir) / f'{prefix}_metrics.json', 'w', encoding='utf-8') as f:
        json.dump(
            {
                'all_days': all_metrics,
                'text_present_only': sub_metrics,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    return all_metrics, sub_metrics


def main():
    args = parse_args()
    ensure_dir(args.output_dir)
    set_seed(args.seed)

    ratio_args = [args.train_ratio, args.val_ratio, args.test_ratio]
    if any(v is not None for v in ratio_args):
        if not all(v is not None for v in ratio_args):
            raise ValueError('train_ratio / val_ratio / test_ratio must be provided together.')
        train_df, val_df, test_df = load_and_split_by_ratio(
            args.data_path,
            train_ratio=float(args.train_ratio),
            val_ratio=float(args.val_ratio),
            test_ratio=float(args.test_ratio),
        )
    else:
        train_df, val_df, test_df = load_and_split(args.data_path, args.train_end_date, args.val_end_date)

    max_chars = max(args.max_length * 4, args.max_length)
    title_col = ''
    for frame in (train_df, val_df, test_df):
        title_col = maybe_get_title_col(frame)
        if title_col:
            break

    for df in (train_df, val_df, test_df):
        if title_col and title_col in df.columns:
            titles = df[title_col].fillna('').astype(str)
        else:
            titles = pd.Series([''] * len(df), index=df.index)
        df['text_input'] = [
            build_text(text, max_chars=max_chars, mode=args.text_mode, title=title, top_k_blocks=args.top_k_blocks)
            for text, title in zip(df['disclosure_fulltext'].tolist(), titles.tolist())
        ]

    train_sub_df = train_df[train_df['has_text'] == 1].copy() if args.train_only_has_text else train_df.copy()
    val_sub_df = val_df[val_df['has_text'] == 1].copy() if args.train_only_has_text else val_df.copy()
    test_sub_df = test_df[test_df['has_text'] == 1].copy() if args.train_only_has_text else test_df.copy()

    if len(train_sub_df) == 0 or len(val_sub_df) == 0 or len(test_sub_df) == 0:
        raise ValueError('Text samples are empty after filtering; cannot train text model.')

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name_or_path,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        use_safetensors=False,
    )

    train_dataset = TextDataset(train_sub_df['text_input'].tolist(), train_sub_df['label_id'].tolist(), tokenizer, args.max_length)
    val_dataset = TextDataset(val_sub_df['text_input'].tolist(), val_sub_df['label_id'].tolist(), tokenizer, args.max_length)
    test_dataset = TextDataset(test_sub_df['text_input'].tolist(), test_sub_df['label_id'].tolist(), tokenizer, args.max_length)

    class_weights_np = compute_class_weight(
        class_weight='balanced',
        classes=np.array([0, 1, 2]),
        y=train_sub_df['label_id'].values,
    ).astype(np.float32)
    class_weights = torch.tensor(class_weights_np, dtype=torch.float32)

    ta_kwargs = dict(
        output_dir=str(Path(args.output_dir) / 'hf_ckpt'),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        num_train_epochs=args.num_train_epochs,
        weight_decay=args.weight_decay,
        logging_steps=50,
        save_strategy='epoch',
        load_best_model_at_end=True,
        metric_for_best_model='macro_f1',
        greater_is_better=True,
        report_to='none',
        seed=args.seed,
        fp16=bool(args.fp16 and torch.cuda.is_available()),
    )

    ta_sig = inspect.signature(TrainingArguments.__init__)
    if 'evaluation_strategy' in ta_sig.parameters:
        ta_kwargs['evaluation_strategy'] = 'epoch'
    elif 'eval_strategy' in ta_sig.parameters:
        ta_kwargs['eval_strategy'] = 'epoch'
    else:
        ta_kwargs['do_eval'] = True

    training_args = TrainingArguments(**ta_kwargs)

    trainer_kwargs = dict(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics_for_trainer,
    )

    trainer_sig = inspect.signature(Trainer.__init__)
    if 'tokenizer' in trainer_sig.parameters:
        trainer_kwargs['tokenizer'] = tokenizer
    elif 'processing_class' in trainer_sig.parameters:
        trainer_kwargs['processing_class'] = tokenizer

    trainer = WeightedTrainer(**trainer_kwargs)
    trainer.train()

    val_metrics_all, val_metrics_text_only = save_prediction_outputs(
        'val',
        trainer,
        val_dataset,
        val_df,
        val_sub_df,
        args.output_dir,
        keep_no_text_uniform=args.keep_no_text_uniform,
    )
    test_metrics_all, test_metrics_text_only = save_prediction_outputs(
        'test',
        trainer,
        test_dataset,
        test_df,
        test_sub_df,
        args.output_dir,
        keep_no_text_uniform=args.keep_no_text_uniform,
    )

    summary = {
        'model_name_or_path': args.model_name_or_path,
        'text_mode': args.text_mode,
        'top_k_blocks': args.top_k_blocks,
        'max_length': args.max_length,
        'num_train_epochs': args.num_train_epochs,
        'learning_rate': args.learning_rate,
        'train_samples_all': int(len(train_df)),
        'val_samples_all': int(len(val_df)),
        'test_samples_all': int(len(test_df)),
        'train_samples_text_present': int(len(train_sub_df)),
        'val_samples_text_present': int(len(val_sub_df)),
        'test_samples_text_present': int(len(test_sub_df)),
        'train_only_has_text': bool(args.train_only_has_text),
        'keep_no_text_uniform': bool(args.keep_no_text_uniform),
        'val_metrics_all_days': val_metrics_all,
        'val_metrics_text_present_only': val_metrics_text_only,
        'test_metrics_all_days': test_metrics_all,
        'test_metrics_text_present_only': test_metrics_text_only,
    }
    with open(Path(args.output_dir) / 'metrics.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    best_report_path = Path(args.output_dir) / 'classification_report.txt'
    with open(Path(args.output_dir) / 'test_classification_report.txt', 'r', encoding='utf-8') as fr, open(best_report_path, 'w', encoding='utf-8') as fw:
        fw.write(fr.read())

    print('[OK] Text model training finished')
    print('Val all-days macro-F1:', round(val_metrics_all['macro_f1'], 4))
    print('Val text-present-only macro-F1:', round(val_metrics_text_only['macro_f1'], 4))
    print('Test all-days macro-F1:', round(test_metrics_all['macro_f1'], 4))
    print('Test text-present-only macro-F1:', round(test_metrics_text_only['macro_f1'], 4))
    print('Output dir:', args.output_dir)


if __name__ == '__main__':
    main()
