import os
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import argparse
import inspect
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import Dataset

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

LABEL2ID = {'down': 0, 'neutral': 1, 'up': 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
LABEL_ORDER = ['down', 'neutral', 'up']
FINANCE_KEYWORDS = [
    '回购', '增持', '减持', '分红', '派息', '业绩预增', '业绩预减', '业绩预亏', '扭亏', '亏损', '盈利',
    '重组', '并购', '收购', '投资', '中标', '合同', '诉讼', '仲裁', '处罚', '停牌', '复牌', '质押',
    '解除质押', '担保', '违规', '问询函', '年报', '半年报', '三季报', '一季报', '股权激励', '回售',
]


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
    parser = argparse.ArgumentParser(description='Train evidence-block text model for stock trend classification.')
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--model_name_or_path', type=str, required=True)
    parser.add_argument('--max_length', type=int, default=192)
    parser.add_argument('--num_train_epochs', type=float, default=2.0)
    parser.add_argument('--learning_rate', type=float, default=1e-5)
    parser.add_argument('--per_device_train_batch_size', type=int, default=8)
    parser.add_argument('--per_device_eval_batch_size', type=int, default=16)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fp16', action='store_true')
    parser.add_argument('--train_end_date', type=str, default='2025-09-10')
    parser.add_argument('--val_end_date', type=str, default='2025-10-22')
    parser.add_argument('--top_k_blocks', type=int, default=6)
    parser.add_argument('--min_block_chars', type=int, default=40)
    parser.add_argument('--train_only_has_text', action='store_true', default=True)
    parser.add_argument('--keep_no_text_uniform', action='store_true', default=True)
    return parser.parse_args()


def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)


def normalize_text(x) -> str:
    if pd.isna(x):
        return ''
    return str(x).replace('\x00', ' ').replace('\u3000', ' ').strip()


def clean_text(text: str) -> str:
    text = normalize_text(text)
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'第\s*\d+\s*页\s*共\s*\d+\s*页', ' ', text)
    text = re.sub(r'公告编号[:：]?\s*[A-Za-z0-9\-]+', ' ', text)
    text = re.sub(r'本公司及董事会全体成员保证信息披露的内容真实、准确、完整[^。；]*[。；]?', ' ', text)
    text = re.sub(r'特此公告[。；]?', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def count_finance_keywords(text: str) -> int:
    text = normalize_text(text)
    return sum(text.count(k) for k in FINANCE_KEYWORDS)


def maybe_get_title_col(df: pd.DataFrame) -> str:
    for cand in ['title_concat', 'ann_title', 'title', 'disclosure_title']:
        if cand in df.columns:
            return cand
    return ''


def split_into_blocks(text: str, min_block_chars: int = 40) -> List[str]:
    text = clean_text(text)
    if not text:
        return []

    rough = re.split(r'(?:\n{2,}|。|；|!|！|\?|？)', text)
    blocks = []
    for block in rough:
        block = block.strip()
        if len(block) >= min_block_chars:
            blocks.append(block)
    if not blocks:
        blocks = [text[i:i+180] for i in range(0, len(text), 180)]
    return blocks


def evidence_select(text: str, top_k_blocks: int = 6, prefer_title: str = '', min_block_chars: int = 40) -> str:
    title = clean_text(prefer_title)
    blocks = split_into_blocks(text, min_block_chars=min_block_chars)
    if not blocks:
        return ''

    title_tokens = set(re.findall(r'[\u4e00-\u9fffA-Za-z0-9]+', title)) if title else set()
    scored = []
    n_blocks = max(len(blocks), 1)
    for idx, block in enumerate(blocks):
        block_len = len(block)
        kw = count_finance_keywords(block)
        pos_bonus = max(0.0, 1.0 - idx / n_blocks)
        length_bonus = min(block_len / 250.0, 1.0)
        overlap = 0
        if title_tokens:
            block_tokens = set(re.findall(r'[\u4e00-\u9fffA-Za-z0-9]+', block))
            overlap = len(title_tokens & block_tokens)
        score = 2.2 * kw + 1.6 * overlap + 1.0 * pos_bonus + 0.4 * length_bonus
        scored.append((score, idx, block))

    scored.sort(key=lambda x: (-x[0], x[1]))
    selected = [x[2] for x in scored[:top_k_blocks]]
    return ' [EVID] '.join(selected)


def build_evidence_text(row: pd.Series, title_col: str, top_k_blocks: int, min_block_chars: int, max_chars: int) -> str:
    title = clean_text(row[title_col]) if title_col else ''
    fulltext = row.get('disclosure_fulltext', '')
    evid = evidence_select(fulltext, top_k_blocks=top_k_blocks, prefer_title=title, min_block_chars=min_block_chars)
    pieces = []
    if title:
        pieces.append('[TITLE] ' + title)
    if evid:
        pieces.append('[BODY] ' + evid)
    text = ' '.join(pieces).strip()
    if not text:
        return '[NO_TEXT]'
    return text[:max_chars]


def load_and_split(data_path: str, train_end_date: str, val_end_date: str):
    df = pd.read_csv(data_path)
    required = ['stock_id', 'trade_date', 'label_3c', 'disclosure_fulltext']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f'CSV 缺少必要列: {missing}')

    df['trade_date'] = pd.to_datetime(df['trade_date'])
    df = df.sort_values(['trade_date', 'stock_id']).reset_index(drop=True)
    df['disclosure_fulltext'] = df['disclosure_fulltext'].fillna('').astype(str)
    df['has_text'] = (df['disclosure_fulltext'].str.len() > 0).astype(int)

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
        raise ValueError(f'无法识别的 label_3c: {v}')

    df['label_id'] = df['label_3c'].apply(map_label)
    df = df[df['label_id'].notna()].copy()
    df['label_id'] = df['label_id'].astype(int)

    train_end = pd.to_datetime(train_end_date)
    val_end = pd.to_datetime(val_end_date)
    train_df = df[df['trade_date'] <= train_end].copy()
    val_df = df[(df['trade_date'] > train_end) & (df['trade_date'] <= val_end)].copy()
    test_df = df[df['trade_date'] > val_end].copy()

    if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
        raise ValueError('切分后某个数据集为空，请检查日期。')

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


def make_predictions(trainer: Trainer, dataset: Dataset, base_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pred_output = trainer.predict(dataset)
    logits = pred_output.predictions
    labels = pred_output.label_ids
    probs = torch.softmax(torch.tensor(logits), dim=1).numpy()
    preds = np.argmax(probs, axis=1)
    return labels, preds, probs


def classification_report_text(y_true: np.ndarray, y_pred: np.ndarray) -> str:
    return classification_report(y_true, y_pred, target_names=LABEL_ORDER, digits=4, zero_division=0)


def fill_all_rows_predictions(full_df: pd.DataFrame, sub_df: pd.DataFrame, probs_sub: np.ndarray, keep_no_text_uniform: bool) -> pd.DataFrame:
    out = full_df[['stock_id', 'trade_date', 'label_id', 'label_3c', 'has_text', 'evidence_text']].copy().reset_index(drop=True)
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


def save_prediction_outputs(prefix: str, full_df: pd.DataFrame, sub_df: pd.DataFrame, trainer: Trainer, dataset: Dataset, outdir: str, keep_no_text_uniform: bool):
    labels_sub, preds_sub, probs_sub = make_predictions(trainer, dataset, sub_df)

    sub_metrics = compute_metrics_from_logits(torch.log(torch.tensor(probs_sub + 1e-12)).numpy(), labels_sub)
    report_sub = classification_report_text(labels_sub, preds_sub)

    all_pred_df = fill_all_rows_predictions(full_df, sub_df, probs_sub, keep_no_text_uniform=keep_no_text_uniform)
    y_all = all_pred_df['label_true'].values
    p_all = all_pred_df[['p_down', 'p_neutral', 'p_up']].values
    pred_all = p_all.argmax(axis=1)

    all_metrics = {
        'accuracy': float(accuracy_score(y_all, pred_all)),
        'macro_f1': float(f1_score(y_all, pred_all, average='macro')),
        'balanced_accuracy': float(balanced_accuracy_score(y_all, pred_all)),
        'confusion_matrix': confusion_matrix(y_all, pred_all, labels=[0, 1, 2]).tolist(),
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

    train_df, val_df, test_df = load_and_split(args.data_path, args.train_end_date, args.val_end_date)
    title_col = maybe_get_title_col(pd.concat([train_df.head(1), val_df.head(1), test_df.head(1)], axis=0))
    max_chars = max(args.max_length * 6, args.max_length)

    for df in (train_df, val_df, test_df):
        df['evidence_text'] = df.apply(
            lambda row: build_evidence_text(
                row,
                title_col=title_col,
                top_k_blocks=args.top_k_blocks,
                min_block_chars=args.min_block_chars,
                max_chars=max_chars,
            ),
            axis=1,
        )

    train_text_df = train_df[train_df['has_text'] == 1].copy() if args.train_only_has_text else train_df.copy()
    val_text_df = val_df[val_df['has_text'] == 1].copy() if args.train_only_has_text else val_df.copy()
    test_text_df = test_df[test_df['has_text'] == 1].copy() if args.train_only_has_text else test_df.copy()

    if len(train_text_df) == 0 or len(val_text_df) == 0 or len(test_text_df) == 0:
        raise ValueError('文本样本为空，无法训练 evidence-block 文本模型。')

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name_or_path,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        use_safetensors=False,
    )

    train_dataset = TextDataset(train_text_df['evidence_text'].tolist(), train_text_df['label_id'].tolist(), tokenizer, args.max_length)
    val_dataset = TextDataset(val_text_df['evidence_text'].tolist(), val_text_df['label_id'].tolist(), tokenizer, args.max_length)
    test_dataset = TextDataset(test_text_df['evidence_text'].tolist(), test_text_df['label_id'].tolist(), tokenizer, args.max_length)

    class_weights_np = compute_class_weight(
        class_weight='balanced',
        classes=np.array([0, 1, 2]),
        y=train_text_df['label_id'].values,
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
        save_total_limit=1,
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

    val_all_metrics, val_text_only_metrics = save_prediction_outputs(
        'val',
        full_df=val_df,
        sub_df=val_text_df,
        trainer=trainer,
        dataset=val_dataset,
        outdir=args.output_dir,
        keep_no_text_uniform=args.keep_no_text_uniform,
    )
    test_all_metrics, test_text_only_metrics = save_prediction_outputs(
        'test',
        full_df=test_df,
        sub_df=test_text_df,
        trainer=trainer,
        dataset=test_dataset,
        outdir=args.output_dir,
        keep_no_text_uniform=args.keep_no_text_uniform,
    )

    summary = {
        'model_name_or_path': args.model_name_or_path,
        'text_mode': 'evidence_blocks',
        'top_k_blocks': args.top_k_blocks,
        'min_block_chars': args.min_block_chars,
        'max_length': args.max_length,
        'num_train_epochs': args.num_train_epochs,
        'learning_rate': args.learning_rate,
        'train_samples_all': int(len(train_df)),
        'val_samples_all': int(len(val_df)),
        'test_samples_all': int(len(test_df)),
        'train_samples_text_present': int(len(train_text_df)),
        'val_samples_text_present': int(len(val_text_df)),
        'test_samples_text_present': int(len(test_text_df)),
        'title_column_used': title_col,
        'val_metrics_all_days': val_all_metrics,
        'val_metrics_text_present_only': val_text_only_metrics,
        'test_metrics_all_days': test_all_metrics,
        'test_metrics_text_present_only': test_text_only_metrics,
    }
    with open(Path(args.output_dir) / 'metrics.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    with open(Path(args.output_dir) / 'classification_report.txt', 'w', encoding='utf-8') as f:
        f.write('[test_all_days]\n')
        y_all = pd.read_csv(Path(args.output_dir) / 'test_predictions.csv')['label_true'].values
        pred_all = pd.read_csv(Path(args.output_dir) / 'test_predictions.csv')['label_pred'].values
        f.write(classification_report_text(y_all, pred_all))

    debug_cols = ['stock_id', 'trade_date', 'label_3c', 'has_text', 'evidence_text']
    val_df[debug_cols].assign(trade_date=val_df['trade_date'].dt.strftime('%Y-%m-%d')).to_csv(
        Path(args.output_dir) / 'val_evidence_debug.csv', index=False, encoding='utf-8-sig'
    )
    test_df[debug_cols].assign(trade_date=test_df['trade_date'].dt.strftime('%Y-%m-%d')).to_csv(
        Path(args.output_dir) / 'test_evidence_debug.csv', index=False, encoding='utf-8-sig'
    )

    print('[OK] Evidence-block 文本模型训练完成')
    print('验证集 all-days macro-F1:', round(val_all_metrics['macro_f1'], 4))
    print('验证集 text-present-only macro-F1:', round(val_text_only_metrics['macro_f1'], 4))
    print('测试集 all-days macro-F1:', round(test_all_metrics['macro_f1'], 4))
    print('测试集 text-present-only macro-F1:', round(test_text_only_metrics['macro_f1'], 4))
    print('结果目录:', args.output_dir)


if __name__ == '__main__':
    main()
