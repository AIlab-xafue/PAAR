from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from common import (
    build_metrics,
    clean_text,
    ensure_dir,
    load_dataset,
    save_json,
    save_report,
    set_seed,
    time_split_by_global_date,
)
from price_baseline_utils import (
    B1_NUMERIC_COLS,
    DEEP_SEQUENCE_FEATURE_COLS,
    DEEP_STATIC_NUMERIC_COLS,
    assign_split_column,
    build_price_features,
    build_sequence_array,
    fit_standardizer,
    save_predictions,
    transform_features,
)


ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = ROOT / "data" / "final" / "dataset_2025_base.csv"
STOCKS_PATH = ROOT / "data" / "reference" / "stocks_master.csv"
OUT_ROOT = ROOT / "results" / "thesis_pipeline" / "literature_approx"
BASE_PRED_DIR = ROOT / "results" / "thesis_pipeline" / "b14_price_ensemble_b8_threshold_tuned"
LLM_RUN_DIR = ROOT / "results" / "thesis_pipeline" / "a18_llm_price_refiner_qwenturbo_unc045"
PROB_COLS = ["p_down", "p_neutral", "p_up"]
KEY_COLS = ["stock_id", "trade_date"]
LABEL_ORDER = ["down", "neutral", "up"]


POS_TERMS = {
    "\u4e1a\u7ee9\u9884\u589e": 3.0,
    "\u4e1a\u7ee9\u5feb\u62a5": 1.0,
    "\u626d\u4e8f": 2.5,
    "\u76c8\u5229": 1.5,
    "\u51c0\u5229\u6da6\u589e\u957f": 2.5,
    "\u56de\u8d2d": 2.0,
    "\u589e\u6301": 1.8,
    "\u4e2d\u6807": 1.8,
    "\u5408\u540c": 1.2,
    "\u6536\u8d2d": 1.2,
    "\u5e76\u8d2d": 1.2,
    "\u91cd\u7ec4": 1.5,
    "\u5206\u7ea2": 0.8,
    "\u6d3e\u606f": 0.8,
    "\u80a1\u6743\u6fc0\u52b1": 1.0,
    "\u89e3\u9664\u8d28\u62bc": 1.0,
}

NEG_TERMS = {
    "\u4e1a\u7ee9\u9884\u51cf": 3.0,
    "\u4e1a\u7ee9\u9884\u4e8f": 3.0,
    "\u9884\u4e8f": 2.5,
    "\u4e8f\u635f": 2.0,
    "\u51c0\u5229\u6da6\u4e0b\u964d": 2.5,
    "\u51cf\u6301": 2.0,
    "\u5904\u7f5a": 2.2,
    "\u8fdd\u89c4": 2.0,
    "\u8bc9\u8bbc": 1.5,
    "\u4ef2\u88c1": 1.5,
    "\u95ee\u8be2\u51fd": 1.2,
    "\u98ce\u9669": 1.0,
    "\u8d28\u62bc": 0.8,
    "\u62c5\u4fdd": 0.8,
    "\u505c\u724c": 1.2,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run lightweight approximations for recent literature baselines.")
    parser.add_argument("--data_path", type=str, default=str(DATA_PATH))
    parser.add_argument("--stocks_path", type=str, default=str(STOCKS_PATH))
    parser.add_argument("--output_dir", type=str, default=str(OUT_ROOT))
    parser.add_argument("--base_pred_dir", type=str, default=str(BASE_PRED_DIR))
    parser.add_argument("--llm_run_dir", type=str, default=str(LLM_RUN_DIR))
    parser.add_argument("--skip_stockmixer", action="store_true")
    parser.add_argument("--stockmixer_epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def metric_dict(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def compact(metrics: Dict[str, float]) -> Dict[str, float]:
    return {
        "accuracy": round(float(metrics.get("accuracy", 0.0)), 6),
        "macro_f1": round(float(metrics.get("macro_f1", 0.0)), 6),
        "balanced_accuracy": round(float(metrics.get("balanced_accuracy", 0.0)), 6),
    }


def normalize_probs(probs: np.ndarray) -> np.ndarray:
    probs = np.clip(probs, 1e-8, None)
    return probs / probs.sum(axis=1, keepdims=True)


def write_predictions(df: pd.DataFrame, probs: np.ndarray, path: Path) -> None:
    out = pd.DataFrame(
        {
            "stock_id": df["stock_id"].values,
            "trade_date": pd.to_datetime(df["trade_date"]).dt.strftime("%Y-%m-%d").values,
            "label_true": df["label_id"].astype(int).values if "label_id" in df.columns else df["label_true"].astype(int).values,
            "label_pred": probs.argmax(axis=1),
            "p_down": probs[:, 0],
            "p_neutral": probs[:, 1],
            "p_up": probs[:, 2],
        }
    )
    out.to_csv(path, index=False, encoding="utf-8-sig")


def add_industry(df: pd.DataFrame, stocks_path: Path) -> pd.DataFrame:
    out = df.copy()
    try:
        stocks = pd.read_csv(stocks_path, encoding="gbk")
        out = out.merge(stocks[["stock_id", "industry_group"]], on="stock_id", how="left")
    except Exception:
        out["industry_group"] = "unknown"
    out["industry_group"] = out["industry_group"].fillna("unknown").astype(str)
    return out


def prepare_frame(data_path: Path, stocks_path: Path) -> pd.DataFrame:
    df = load_dataset(str(data_path))
    df = build_price_features(df)
    splits = time_split_by_global_date(df)
    df = assign_split_column(df, splits)
    df = add_industry(df, stocks_path)
    return df.sort_values(["stock_id", "trade_date"]).reset_index(drop=True)


def split_frame(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return (
        df[df["split"].eq("train")].copy(),
        df[df["split"].eq("val")].copy(),
        df[df["split"].eq("test")].copy(),
    )


def text_head_tail(text: str, max_chars: int = 1200) -> str:
    text = clean_text(text)
    if not text:
        return "[NO_TEXT]"
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return text[:half] + " [SEP_TEXT] " + text[-half:]


def text_metrics_all_and_present(
    model_probs: np.ndarray,
    sub_df: pd.DataFrame,
    full_df: pd.DataFrame,
    out_dir: Path,
    prefix: str,
) -> Dict[str, Dict[str, float]]:
    sub_probs = normalize_probs(model_probs)
    sub_pred = sub_probs.argmax(axis=1)
    text_metrics = metric_dict(sub_df["label_id"].to_numpy(dtype=np.int64), sub_pred)

    all_probs = np.full((len(full_df), 3), 1.0 / 3.0, dtype=np.float64)
    key = sub_df[KEY_COLS].copy()
    key["sub_idx"] = np.arange(len(sub_df))
    merged = full_df[KEY_COLS].merge(key, on=KEY_COLS, how="left")
    has = merged["sub_idx"].notna().to_numpy()
    all_probs[has] = sub_probs[merged.loc[has, "sub_idx"].astype(int).to_numpy()]
    all_pred = all_probs.argmax(axis=1)
    all_metrics = metric_dict(full_df["label_id"].to_numpy(dtype=np.int64), all_pred)

    write_predictions(full_df, all_probs, out_dir / f"{prefix}_all_predictions.csv")
    write_predictions(sub_df, sub_probs, out_dir / f"{prefix}_text_present_predictions.csv")
    return {"all_days": all_metrics, "text_present_only": text_metrics}


class MixerBlock(nn.Module):
    def __init__(self, seq_len: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm_time = nn.LayerNorm(hidden_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(seq_len, seq_len),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(seq_len, seq_len),
            nn.Dropout(dropout),
        )
        self.norm_channel = nn.LayerNorm(hidden_dim)
        self.channel_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask_f = mask.unsqueeze(-1).float()
        y = self.norm_time(x * mask_f).transpose(1, 2)
        y = self.time_mlp(y).transpose(1, 2)
        x = (x + y) * mask_f
        y = self.channel_mlp(self.norm_channel(x))
        return (x + y) * mask_f


class StockMixerApprox(nn.Module):
    def __init__(
        self,
        seq_dim: int,
        static_dim: int,
        n_stocks: int,
        seq_len: int,
        hidden_dim: int = 64,
        emb_dim: int = 16,
        n_blocks: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(seq_dim, hidden_dim)
        self.blocks = nn.ModuleList([MixerBlock(seq_len, hidden_dim, dropout) for _ in range(n_blocks)])
        self.static_encoder = nn.Sequential(
            nn.Linear(static_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
        )
        self.stock_emb = nn.Embedding(n_stocks, emb_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2 + emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, seq_x: torch.Tensor, seq_mask: torch.Tensor, static_x: torch.Tensor, stock_idx: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(seq_x)
        for block in self.blocks:
            x = block(x, seq_mask)
        mask_f = seq_mask.unsqueeze(-1).float()
        seq_repr = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        static_repr = self.static_encoder(static_x)
        stock_repr = self.stock_emb(stock_idx)
        return self.classifier(torch.cat([seq_repr, static_repr, stock_repr], dim=1))


def stock_mapping(df: pd.DataFrame) -> Tuple[Dict[str, int], np.ndarray]:
    stocks = sorted(df["stock_id"].unique().tolist())
    mapping = {stock_id: idx for idx, stock_id in enumerate(stocks)}
    return mapping, df["stock_id"].map(mapping).to_numpy(dtype=np.int64)


def class_weights(labels: np.ndarray) -> torch.Tensor:
    counts = np.bincount(labels, minlength=3).astype(np.float32)
    counts = np.where(counts > 0, counts, 1.0)
    return torch.tensor(counts.sum() / (3.0 * counts), dtype=torch.float32)


def build_stockmixer_bundle(df: pd.DataFrame, seq_len: int = 20) -> Dict[str, object]:
    stock_to_idx, stock_idx = stock_mapping(df)
    train_mask = df["split"].eq("train").to_numpy()
    static_mean, static_std = fit_standardizer(df, DEEP_STATIC_NUMERIC_COLS, train_mask)
    seq_mean, seq_std = fit_standardizer(df, DEEP_SEQUENCE_FEATURE_COLS, train_mask)
    static_x = transform_features(df, DEEP_STATIC_NUMERIC_COLS, static_mean, static_std)
    seq_source = transform_features(df, DEEP_SEQUENCE_FEATURE_COLS, seq_mean, seq_std)
    seq_x, seq_mask = build_sequence_array(df, seq_source, seq_len)
    split_index = {name: np.flatnonzero(df["split"].eq(name).to_numpy()) for name in ["train", "val", "test"]}
    return {
        "df": df,
        "stock_to_idx": stock_to_idx,
        "stock_idx": stock_idx,
        "labels": df["label_id"].to_numpy(dtype=np.int64),
        "static_x": static_x,
        "seq_x": seq_x,
        "seq_mask": seq_mask,
        "split_index": split_index,
        "seq_len": seq_len,
    }


def make_stock_loader(bundle: Dict[str, object], split: str, batch_size: int, shuffle: bool) -> DataLoader:
    idx = bundle["split_index"][split]
    dataset = TensorDataset(
        torch.tensor(bundle["seq_x"][idx], dtype=torch.float32),
        torch.tensor(bundle["seq_mask"][idx], dtype=torch.bool),
        torch.tensor(bundle["static_x"][idx], dtype=torch.float32),
        torch.tensor(bundle["stock_idx"][idx], dtype=torch.long),
        torch.tensor(bundle["labels"][idx], dtype=torch.long),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def eval_torch_model(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_all: List[np.ndarray] = []
    labels_all: List[np.ndarray] = []
    with torch.no_grad():
        for seq_x, seq_mask, static_x, stock_idx, labels in loader:
            logits = model(seq_x.to(device), seq_mask.to(device), static_x.to(device), stock_idx.to(device))
            probs_all.append(torch.softmax(logits, dim=1).cpu().numpy())
            labels_all.append(labels.numpy())
    return np.concatenate(probs_all), np.concatenate(labels_all)


def run_stockmixer(df: pd.DataFrame, out_root: Path, epochs: int, seed: int) -> Dict[str, object]:
    set_seed(seed)
    out_dir = ensure_dir(str(out_root / "lit46_stockmixer_approx"))
    bundle = build_stockmixer_bundle(df, seq_len=20)
    device = torch.device("cpu")
    model = StockMixerApprox(
        seq_dim=len(DEEP_SEQUENCE_FEATURE_COLS),
        static_dim=len(DEEP_STATIC_NUMERIC_COLS),
        n_stocks=len(bundle["stock_to_idx"]),
        seq_len=bundle["seq_len"],
    ).to(device)
    weights = class_weights(bundle["labels"][bundle["split_index"]["train"]]).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    train_loader = make_stock_loader(bundle, "train", 512, True)
    val_loader = make_stock_loader(bundle, "val", 1024, False)
    test_loader = make_stock_loader(bundle, "test", 1024, False)

    best_state = copy.deepcopy(model.state_dict())
    best_val = -1.0
    best_epoch = 0
    no_improve = 0
    history: List[Dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_n = 0
        for seq_x, seq_mask, static_x, stock_idx, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(seq_x.to(device), seq_mask.to(device), static_x.to(device), stock_idx.to(device))
            loss = criterion(logits, labels.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(labels)
            total_n += len(labels)
        val_probs, val_labels = eval_torch_model(model, val_loader, device)
        val_metrics = build_metrics(val_labels, val_probs.argmax(axis=1))
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / max(total_n, 1),
                "val_macro_f1": val_metrics["macro_f1"],
                "val_accuracy": val_metrics["accuracy"],
                "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            }
        )
        if val_metrics["macro_f1"] > best_val + 1e-6:
            best_val = float(val_metrics["macro_f1"])
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= 3:
            break

    model.load_state_dict(best_state)
    val_probs, val_labels = eval_torch_model(model, val_loader, device)
    test_probs, test_labels = eval_torch_model(model, test_loader, device)
    val_metrics = build_metrics(val_labels, val_probs.argmax(axis=1))
    test_metrics = build_metrics(test_labels, test_probs.argmax(axis=1))

    val_df = df.iloc[bundle["split_index"]["val"]].copy()
    test_df = df.iloc[bundle["split_index"]["test"]].copy()
    save_predictions(val_df, val_probs, out_dir / "val_predictions.csv")
    save_predictions(test_df, test_probs, out_dir / "test_predictions.csv")
    save_report(val_metrics, str(out_dir / "classification_report_val.txt"))
    save_report(test_metrics, str(out_dir / "classification_report_test.txt"))
    result = {
        "model": "StockMixer approximate",
        "paper_ref": "[46]",
        "approximation": "MLP-Mixer over 20-day price feature windows plus static features and stock embedding.",
        "best_epoch": best_epoch,
        "history": history,
        "val": val_metrics,
        "test": test_metrics,
    }
    save_json(result, str(out_dir / "metrics.json"))
    return {"id": "lit46_stockmixer_approx", "paper": "[46]", "table": "price", "metrics": result}


def text_train_frames(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df, val_df, test_df = split_frame(df)
    for frame in [train_df, val_df, test_df]:
        frame["text_input"] = frame["disclosure_fulltext"].apply(text_head_tail)
    return train_df, val_df, test_df


def run_newsflow_proxy(df: pd.DataFrame, out_root: Path, seed: int) -> Dict[str, object]:
    out_dir = ensure_dir(str(out_root / "lit48_newsflow_tfidf_svd_proxy"))
    train_df, val_df, test_df = text_train_frames(df)
    train_sub = train_df[train_df["has_text"].eq(1)].copy()
    val_sub = val_df[val_df["has_text"].eq(1)].copy()
    test_sub = test_df[test_df["has_text"].eq(1)].copy()
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3, max_features=120000, sublinear_tf=True)
    x_train = vectorizer.fit_transform(train_sub["text_input"])
    n_components = min(128, max(2, min(x_train.shape) - 1))
    svd = TruncatedSVD(n_components=n_components, random_state=seed)
    x_train_svd = svd.fit_transform(x_train)
    scaler = StandardScaler()
    x_train_svd = scaler.fit_transform(x_train_svd)
    clf = LogisticRegression(max_iter=2000, C=2.0, class_weight="balanced", solver="lbfgs", random_state=seed)
    clf.fit(x_train_svd, train_sub["label_id"].to_numpy(dtype=np.int64))

    def probs(frame: pd.DataFrame) -> np.ndarray:
        x = vectorizer.transform(frame["text_input"])
        return clf.predict_proba(scaler.transform(svd.transform(x)))

    val_metrics = text_metrics_all_and_present(probs(val_sub), val_sub, val_df, out_dir, "val")
    test_metrics = text_metrics_all_and_present(probs(test_sub), test_sub, test_df, out_dir, "test")
    result = {
        "model": "NewsFlow fine-tuning proxy",
        "paper_ref": "[48]",
        "approximation": "TF-IDF newsflow representation compressed by SVD and fitted with a multinomial classifier; no LLM fine-tuning.",
        "n_components": n_components,
        "train_text_rows": int(len(train_sub)),
        "val_text_rows": int(len(val_sub)),
        "test_text_rows": int(len(test_sub)),
        "val": val_metrics,
        "test": test_metrics,
    }
    save_json(result, str(out_dir / "metrics.json"))
    return {"id": "lit48_newsflow_tfidf_svd_proxy", "paper": "[48]", "table": "text", "metrics": result}


def count_weighted(text: str, terms: Dict[str, float]) -> float:
    text = str(text or "")
    return float(sum(text.count(term) * weight for term, weight in terms.items()))


def sentiment_features(frame: pd.DataFrame) -> np.ndarray:
    pos = frame["disclosure_fulltext"].apply(lambda x: count_weighted(x, POS_TERMS)).to_numpy(dtype=np.float64)
    neg = frame["disclosure_fulltext"].apply(lambda x: count_weighted(x, NEG_TERMS)).to_numpy(dtype=np.float64)
    length = frame["text_len"].to_numpy(dtype=np.float64)
    pdf = frame["pdf_count"].fillna(0).to_numpy(dtype=np.float64)
    ocr = frame["ocr_ratio"].fillna(0).to_numpy(dtype=np.float64)
    kw = frame["keyword_hits"].fillna(0).to_numpy(dtype=np.float64)
    score = pos - neg
    norm_score = score / np.sqrt(np.maximum(length, 1.0))
    return np.column_stack([pos, neg, score, norm_score, np.log1p(length), pdf, ocr, kw])


def run_sentiment_proxy(df: pd.DataFrame, out_root: Path, seed: int) -> Dict[str, object]:
    out_dir = ensure_dir(str(out_root / "lit49_sentiment_proxy"))
    train_df, val_df, test_df = split_frame(df)
    train_sub = train_df[train_df["has_text"].eq(1)].copy()
    val_sub = val_df[val_df["has_text"].eq(1)].copy()
    test_sub = test_df[test_df["has_text"].eq(1)].copy()
    scaler = StandardScaler()
    x_train = scaler.fit_transform(sentiment_features(train_sub))
    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced", solver="lbfgs", random_state=seed)
    clf.fit(x_train, train_sub["label_id"].to_numpy(dtype=np.int64))

    def probs(frame: pd.DataFrame) -> np.ndarray:
        return clf.predict_proba(scaler.transform(sentiment_features(frame)))

    val_metrics = text_metrics_all_and_present(probs(val_sub), val_sub, val_df, out_dir, "val")
    test_metrics = text_metrics_all_and_present(probs(test_sub), test_sub, test_df, out_dir, "test")
    result = {
        "model": "Knowledge-enhanced sentiment proxy",
        "paper_ref": "[49]",
        "approximation": "Financial sentiment/event lexicon features fitted with a multinomial classifier; no external LLM sentiment calls.",
        "train_text_rows": int(len(train_sub)),
        "val_text_rows": int(len(val_sub)),
        "test_text_rows": int(len(test_sub)),
        "val": val_metrics,
        "test": test_metrics,
    }
    save_json(result, str(out_dir / "metrics.json"))
    return {"id": "lit49_sentiment_proxy", "paper": "[49]", "table": "text", "metrics": result}


def load_pred_csv(path: Path) -> pd.DataFrame:
    pred = pd.read_csv(path)
    pred["trade_date"] = pd.to_datetime(pred["trade_date"])
    return pred[KEY_COLS + ["label_true"] + PROB_COLS].copy()


def load_llm_cache(path: Path) -> pd.DataFrame:
    cache_path = path / "llm_cache.jsonl"
    llm = pd.read_json(cache_path, lines=True)
    llm["trade_date"] = pd.to_datetime(llm["trade_date"])
    for col in ["confidence", "materiality", "p_down", "p_neutral", "p_up"]:
        llm[col] = pd.to_numeric(llm[col], errors="coerce").fillna(0.0)
    llm["action"] = llm["action"].fillna("keep").astype(str).str.lower()
    llm["routine_flag"] = llm["routine_flag"].astype("boolean").fillna(False).astype(bool)
    return llm


def merge_llm(base: pd.DataFrame, llm: pd.DataFrame) -> pd.DataFrame:
    llm_cols = KEY_COLS + ["action", "confidence", "materiality", "routine_flag", "event_type"] + PROB_COLS
    out = base.merge(llm[llm_cols].rename(columns={c: f"{c}_llm" for c in PROB_COLS}), on=KEY_COLS, how="left")
    out["action"] = out["action"].fillna("keep")
    out["confidence"] = pd.to_numeric(out["confidence"], errors="coerce").fillna(0.0)
    out["materiality"] = pd.to_numeric(out["materiality"], errors="coerce").fillna(0.0)
    out["routine_flag"] = out["routine_flag"].astype("boolean").fillna(False).astype(bool)
    for col in [f"{c}_llm" for c in PROB_COLS]:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(1.0 / 3.0)
    return out


def refiner_grid(base_pred_dir: Path, llm_run_dir: Path, out_root: Path) -> Dict[str, object]:
    out_dir = ensure_dir(str(out_root / "lit47_sep_lite_qwen_refiner_proxy"))
    val_base = load_pred_csv(base_pred_dir / "val_predictions.csv")
    test_base = load_pred_csv(base_pred_dir / "test_predictions.csv")
    llm = load_llm_cache(llm_run_dir)
    val = merge_llm(val_base, llm[llm["split"].eq("val")].copy())
    test = merge_llm(test_base, llm[llm["split"].eq("test")].copy())
    grids = []
    for mode in ["blend", "hard"]:
        for alpha in [0.25, 0.5, 0.75, 1.0]:
            for conf_thr in [0.65, 0.75, 0.85, 0.95]:
                for mat_thr in [0.45, 0.55, 0.65, 0.75]:
                    grids.append((mode, alpha, conf_thr, mat_thr))

    def apply(frame: pd.DataFrame, mode: str, alpha: float, conf_thr: float, mat_thr: float) -> Tuple[np.ndarray, np.ndarray]:
        base_probs = frame[PROB_COLS].to_numpy(dtype=np.float64)
        llm_probs = frame[[f"{c}_llm" for c in PROB_COLS]].to_numpy(dtype=np.float64)
        gate = (
            frame["action"].eq("override")
            & frame["confidence"].ge(conf_thr)
            & frame["materiality"].ge(mat_thr)
            & (base_probs.max(axis=1) <= 0.45)
        ).to_numpy()
        out = base_probs.copy()
        if mode == "hard":
            out[gate] = llm_probs[gate]
        else:
            out[gate] = (1.0 - alpha) * base_probs[gate] + alpha * llm_probs[gate]
        return normalize_probs(out), gate

    y_val = val["label_true"].to_numpy(dtype=np.int64)
    best = None
    rows = []
    for mode, alpha, conf_thr, mat_thr in grids:
        probs, gate = apply(val, mode, alpha, conf_thr, mat_thr)
        metrics = metric_dict(y_val, probs.argmax(axis=1))
        row = {
            "mode": mode,
            "alpha": alpha,
            "conf_thr": conf_thr,
            "materiality_thr": mat_thr,
            "gate_count_val": int(gate.sum()),
            **{f"val_{k}": v for k, v in metrics.items()},
        }
        rows.append(row)
        key = (metrics["macro_f1"], metrics["balanced_accuracy"], metrics["accuracy"])
        if best is None or key > best[0]:
            best = (key, row)
    assert best is not None
    best_row = best[1]
    val_probs, val_gate = apply(val, best_row["mode"], best_row["alpha"], best_row["conf_thr"], best_row["materiality_thr"])
    test_probs, test_gate = apply(test, best_row["mode"], best_row["alpha"], best_row["conf_thr"], best_row["materiality_thr"])
    val_metrics = build_metrics(y_val, val_probs.argmax(axis=1))
    test_metrics = build_metrics(test["label_true"].to_numpy(dtype=np.int64), test_probs.argmax(axis=1))
    write_predictions(val.rename(columns={"label_true": "label_id"}), val_probs, out_dir / "val_predictions.csv")
    write_predictions(test.rename(columns={"label_true": "label_id"}), test_probs, out_dir / "test_predictions.csv")
    pd.DataFrame(rows).to_csv(out_dir / "grid_search.csv", index=False, encoding="utf-8-sig")
    result = {
        "model": "SEP-lite Qwen refiner proxy",
        "paper_ref": "[47]",
        "approximation": "Cached qwen-turbo structured reflection/refiner on low-confidence text rows; validation grid selects gate and blend. No PPO or self-generated fine-tuning.",
        "best_gate": best_row,
        "gate_count_val": int(val_gate.sum()),
        "gate_count_test": int(test_gate.sum()),
        "val": val_metrics,
        "test": test_metrics,
    }
    save_json(result, str(out_dir / "metrics.json"))
    return {"id": "lit47_sep_lite_qwen_refiner_proxy", "paper": "[47]", "table": "llm", "metrics": result}


def build_ripple_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    out = df.copy()
    out["sent_pos"] = out["disclosure_fulltext"].apply(lambda x: count_weighted(x, POS_TERMS))
    out["sent_neg"] = out["disclosure_fulltext"].apply(lambda x: count_weighted(x, NEG_TERMS))
    out["sent_score"] = out["sent_pos"] - out["sent_neg"]
    for col in ["ret_1", "ret_5", "ret_vol_5", "pdf_count", "has_text", "keyword_hits", "sent_score"]:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)

    date_mean = out.groupby("trade_date")["ret_1"].transform("mean")
    date_pdf = out.groupby("trade_date")["pdf_count"].transform("sum")
    ind_group = out.groupby(["trade_date", "industry_group"])
    ind_sum = ind_group["ret_1"].transform("sum")
    ind_count = ind_group["ret_1"].transform("count")
    ind_pdf = ind_group["pdf_count"].transform("sum")
    ind_text = ind_group["has_text"].transform("mean")
    ind_sent = ind_group["sent_score"].transform("sum")
    out["market_ret_1_mean"] = date_mean
    out["market_pdf_count"] = date_pdf / max(float(out["stock_id"].nunique()), 1.0)
    out["peer_industry_ret_1"] = np.where(ind_count > 1, (ind_sum - out["ret_1"]) / (ind_count - 1), date_mean)
    out["peer_industry_pdf_count"] = np.where(ind_count > 1, ind_pdf - out["pdf_count"], ind_pdf)
    out["peer_industry_text_ratio"] = ind_text
    out["peer_industry_sent_score"] = np.where(ind_count > 1, ind_sent - out["sent_score"], ind_sent)
    industry_dummies = pd.get_dummies(out["industry_group"], prefix="industry", dtype=float)
    out = pd.concat([out, industry_dummies], axis=1)
    cols = [
        c
        for c in B1_NUMERIC_COLS
        if c in out.columns
    ] + [
        "market_ret_1_mean",
        "market_pdf_count",
        "peer_industry_ret_1",
        "peer_industry_pdf_count",
        "peer_industry_text_ratio",
        "peer_industry_sent_score",
        "sent_pos",
        "sent_neg",
        "sent_score",
    ] + industry_dummies.columns.tolist()
    return out, cols


def run_finripple_proxy(df: pd.DataFrame, out_root: Path, seed: int) -> Dict[str, object]:
    out_dir = ensure_dir(str(out_root / "lit50_finripple_factor_proxy"))
    feat_df, cols = build_ripple_features(df)
    train_df, val_df, test_df = split_frame(feat_df)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(train_df[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0))
    x_val = scaler.transform(val_df[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0))
    x_test = scaler.transform(test_df[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0))
    clf = LogisticRegression(max_iter=2000, C=0.8, class_weight="balanced", solver="lbfgs", random_state=seed)
    clf.fit(x_train, train_df["label_id"].to_numpy(dtype=np.int64))
    val_probs = normalize_probs(clf.predict_proba(x_val))
    test_probs = normalize_probs(clf.predict_proba(x_test))
    val_metrics = build_metrics(val_df["label_id"].to_numpy(dtype=np.int64), val_probs.argmax(axis=1))
    test_metrics = build_metrics(test_df["label_id"].to_numpy(dtype=np.int64), test_probs.argmax(axis=1))
    write_predictions(val_df, val_probs, out_dir / "val_predictions.csv")
    write_predictions(test_df, test_probs, out_dir / "test_predictions.csv")
    result = {
        "model": "FinRipple factor proxy",
        "paper_ref": "[50]",
        "approximation": "Industry/market ripple factors plus disclosure event-sentiment counts fitted with logistic regression. No time-varying knowledge graph, LLM alignment, or RL.",
        "feature_count": len(cols),
        "val": val_metrics,
        "test": test_metrics,
    }
    save_json(result, str(out_dir / "metrics.json"))
    return {"id": "lit50_finripple_factor_proxy", "paper": "[50]", "table": "llm", "metrics": result}


def write_summary(rows: List[Dict[str, object]], out_root: Path) -> None:
    flat_rows = []
    for row in rows:
        metrics = row["metrics"]
        test = metrics.get("test", {})
        val = metrics.get("val", {})
        if row["table"] == "text":
            flat_rows.append(
                {
                    "paper": row["paper"],
                    "run_dir": row["id"],
                    "target_table": row["table"],
                    "val_all_macro_f1": val["all_days"]["macro_f1"],
                    "val_text_macro_f1": val["text_present_only"]["macro_f1"],
                    "test_accuracy": test["all_days"]["accuracy"],
                    "test_macro_f1": test["all_days"]["macro_f1"],
                    "test_balanced_accuracy": test["all_days"]["balanced_accuracy"],
                    "test_text_macro_f1": test["text_present_only"]["macro_f1"],
                    "approximation": metrics.get("approximation", ""),
                }
            )
        else:
            flat_rows.append(
                {
                    "paper": row["paper"],
                    "run_dir": row["id"],
                    "target_table": row["table"],
                    "val_macro_f1": val.get("macro_f1"),
                    "test_accuracy": test.get("accuracy"),
                    "test_macro_f1": test.get("macro_f1"),
                    "test_balanced_accuracy": test.get("balanced_accuracy"),
                    "best_epoch": metrics.get("best_epoch", ""),
                    "approximation": metrics.get("approximation", ""),
                }
            )
    summary_df = pd.DataFrame(flat_rows)
    summary_df.to_csv(out_root / "literature_approx_summary.csv", index=False, encoding="utf-8-sig")
    with open(out_root / "literature_approx_summary.md", "w", encoding="utf-8") as f:
        f.write("# Literature Approximation Baselines\n\n")
        headers = summary_df.columns.tolist()
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("| " + " | ".join(["---"] * len(headers)) + " |\n")
        for _, record in summary_df.iterrows():
            values = []
            for header in headers:
                value = record[header]
                if pd.isna(value):
                    values.append("")
                elif isinstance(value, float):
                    values.append(f"{value:.6f}")
                else:
                    values.append(str(value).replace("|", "/"))
            f.write("| " + " | ".join(values) + " |\n")
        f.write("\n")


def load_existing_result(out_root: Path, run_id: str, paper: str, table: str) -> Dict[str, object] | None:
    metrics_path = out_root / run_id / "metrics.json"
    if not metrics_path.exists():
        return None
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return {"id": run_id, "paper": paper, "table": table, "metrics": metrics}


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    out_root = ensure_dir(args.output_dir)
    df = prepare_frame(Path(args.data_path), Path(args.stocks_path))
    rows: List[Dict[str, object]] = []
    if not args.skip_stockmixer:
        rows.append(run_stockmixer(df, out_root, args.stockmixer_epochs, args.seed))
    else:
        existing = load_existing_result(out_root, "lit46_stockmixer_approx", "[46]", "price")
        if existing is not None:
            rows.append(existing)
    rows.append(run_newsflow_proxy(df, out_root, args.seed))
    rows.append(run_sentiment_proxy(df, out_root, args.seed))
    rows.append(refiner_grid(Path(args.base_pred_dir), Path(args.llm_run_dir), out_root))
    rows.append(run_finripple_proxy(df, out_root, args.seed))
    write_summary(rows, out_root)
    print("[OK] Literature approximation baselines complete")
    for row in rows:
        test = row["metrics"]["test"]
        if row["table"] == "text":
            print(
                row["id"],
                "all_macro_f1=",
                round(test["all_days"]["macro_f1"], 4),
                "text_macro_f1=",
                round(test["text_present_only"]["macro_f1"], 4),
            )
        else:
            print(
                row["id"],
                "acc/macro/bacc=",
                compact(test),
            )
    print("Output:", out_root)


if __name__ == "__main__":
    main()
