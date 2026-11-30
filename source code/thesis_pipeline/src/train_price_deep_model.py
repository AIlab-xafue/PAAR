from __future__ import annotations

import argparse
import copy
import math
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, TensorDataset

from common import build_metrics, ensure_dir, load_dataset, save_json, save_report, set_seed, time_split_by_global_date
from price_baseline_utils import (
    DEEP_SEQUENCE_FEATURE_COLS,
    DEEP_STATIC_NUMERIC_COLS,
    MODEL_NAME_MAP,
    PRICE_CAT_COLS,
    assign_split_column,
    build_price_features,
    build_sequence_array,
    fit_standardizer,
    save_predictions,
    transform_features,
)


def build_stock_mapping(df: pd.DataFrame) -> Tuple[Dict[str, int], np.ndarray]:
    stocks = sorted(df["stock_id"].unique().tolist())
    stock_to_idx = {stock_id: idx for idx, stock_id in enumerate(stocks)}
    stock_indices = df["stock_id"].map(stock_to_idx).to_numpy(dtype=np.int64)
    return stock_to_idx, stock_indices


def compute_class_weights(labels: np.ndarray) -> torch.Tensor:
    counts = np.bincount(labels, minlength=3).astype(np.float32)
    counts = np.where(counts > 0, counts, 1.0)
    weights = counts.sum() / (len(counts) * counts)
    return torch.tensor(weights, dtype=torch.float32)


class MLPBlock(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TabularMLPClassifier(nn.Module):
    def __init__(self, static_dim: int, n_stocks: int, hidden_dim: int, emb_dim: int, dropout: float) -> None:
        super().__init__()
        self.stock_emb = nn.Embedding(n_stocks, emb_dim)
        self.static_encoder = MLPBlock(static_dim, hidden_dim, dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim + emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )

    def forward(
        self,
        seq_x: torch.Tensor,
        seq_mask: torch.Tensor,
        static_x: torch.Tensor,
        stock_idx: torch.Tensor,
    ) -> torch.Tensor:
        del seq_x, seq_mask
        static_repr = self.static_encoder(static_x)
        emb = self.stock_emb(stock_idx)
        return self.classifier(torch.cat([static_repr, emb], dim=1))


class RecurrentClassifier(nn.Module):
    def __init__(
        self,
        cell_type: str,
        seq_dim: int,
        static_dim: int,
        n_stocks: int,
        hidden_dim: int,
        emb_dim: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.stock_emb = nn.Embedding(n_stocks, emb_dim)
        rnn_cls = nn.LSTM if cell_type == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=seq_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.static_encoder = MLPBlock(static_dim, hidden_dim, dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2 + emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )

    def forward(
        self,
        seq_x: torch.Tensor,
        seq_mask: torch.Tensor,
        static_x: torch.Tensor,
        stock_idx: torch.Tensor,
    ) -> torch.Tensor:
        lengths = seq_mask.sum(dim=1).clamp(min=1).cpu()
        packed = pack_padded_sequence(seq_x, lengths, batch_first=True, enforce_sorted=False)
        _, hidden = self.rnn(packed)
        if isinstance(hidden, tuple):
            hidden = hidden[0]
        seq_repr = hidden[-1]
        static_repr = self.static_encoder(static_x)
        emb = self.stock_emb(stock_idx)
        return self.classifier(torch.cat([seq_repr, static_repr, emb], dim=1))


class MaskedAttentionPool(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.score = nn.Linear(input_dim, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        logits = self.score(x).squeeze(-1)
        logits = logits.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(logits, dim=1)
        weights = torch.where(mask, weights, torch.zeros_like(weights))
        weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-6)
        return torch.sum(x * weights.unsqueeze(-1), dim=1)


class AttentionRNNClassifier(nn.Module):
    def __init__(
        self,
        cell_type: str,
        seq_dim: int,
        static_dim: int,
        n_stocks: int,
        hidden_dim: int,
        emb_dim: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.stock_emb = nn.Embedding(n_stocks, emb_dim)
        rnn_cls = nn.LSTM if cell_type == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=seq_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.attn_pool = MaskedAttentionPool(hidden_dim * 2)
        self.static_encoder = MLPBlock(static_dim, hidden_dim, dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 3 + emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )

    def forward(
        self,
        seq_x: torch.Tensor,
        seq_mask: torch.Tensor,
        static_x: torch.Tensor,
        stock_idx: torch.Tensor,
    ) -> torch.Tensor:
        lengths = seq_mask.sum(dim=1).clamp(min=1).cpu()
        packed = pack_padded_sequence(seq_x, lengths, batch_first=True, enforce_sorted=False)
        rnn_out = self.rnn(packed)
        packed_out, hidden = rnn_out[0], rnn_out[1]
        if isinstance(hidden, tuple):
            hidden = hidden[0]
        seq_out, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=seq_x.size(1))

        seq_repr_attn = self.attn_pool(seq_out, seq_mask)
        seq_repr_last = torch.cat([hidden[-2], hidden[-1]], dim=1)
        seq_repr = 0.5 * (seq_repr_attn + seq_repr_last)

        static_repr = self.static_encoder(static_x)
        emb = self.stock_emb(stock_idx)
        return self.classifier(torch.cat([seq_repr, static_repr, emb], dim=1))


class PositionalEncoding(nn.Module):
    def __init__(self, max_len: int, d_model: int) -> None:
        super().__init__()
        self.pos_emb = nn.Embedding(max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        return x + self.pos_emb(positions)


class TransformerClassifier(nn.Module):
    def __init__(
        self,
        seq_dim: int,
        static_dim: int,
        n_stocks: int,
        hidden_dim: int,
        emb_dim: int,
        num_layers: int,
        dropout: float,
        n_heads: int,
        seq_len: int,
    ) -> None:
        super().__init__()
        self.stock_emb = nn.Embedding(n_stocks, emb_dim)
        self.input_proj = nn.Linear(seq_dim, hidden_dim)
        self.pos_enc = PositionalEncoding(seq_len, hidden_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.static_encoder = MLPBlock(static_dim, hidden_dim, dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2 + emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )

    def forward(
        self,
        seq_x: torch.Tensor,
        seq_mask: torch.Tensor,
        static_x: torch.Tensor,
        stock_idx: torch.Tensor,
    ) -> torch.Tensor:
        x = self.input_proj(seq_x)
        x = self.pos_enc(x)
        x = self.encoder(x, src_key_padding_mask=~seq_mask)
        mask = seq_mask.unsqueeze(-1)
        pooled = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        static_repr = self.static_encoder(static_x)
        emb = self.stock_emb(stock_idx)
        return self.classifier(torch.cat([pooled, static_repr, emb], dim=1))


class TemporalBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.pad1 = padding
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.downsample = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else None

    def _chomp(self, x: torch.Tensor, padding: int) -> torch.Tensor:
        if padding <= 0:
            return x
        return x[:, :, :-padding]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self._chomp(out, self.pad1)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.conv2(out)
        out = self._chomp(out, self.pad1)
        out = self.relu(out)
        out = self.dropout(out)
        residual = x if self.downsample is None else self.downsample(x)
        return self.relu(out + residual)


class TCNClassifier(nn.Module):
    def __init__(
        self,
        seq_dim: int,
        static_dim: int,
        n_stocks: int,
        hidden_dim: int,
        emb_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.stock_emb = nn.Embedding(n_stocks, emb_dim)
        self.tcn = nn.Sequential(
            TemporalBlock(seq_dim, hidden_dim, kernel_size=3, dilation=1, dropout=dropout),
            TemporalBlock(hidden_dim, hidden_dim, kernel_size=3, dilation=2, dropout=dropout),
            TemporalBlock(hidden_dim, hidden_dim, kernel_size=3, dilation=4, dropout=dropout),
        )
        self.static_encoder = MLPBlock(static_dim, hidden_dim, dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2 + emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )

    def forward(
        self,
        seq_x: torch.Tensor,
        seq_mask: torch.Tensor,
        static_x: torch.Tensor,
        stock_idx: torch.Tensor,
    ) -> torch.Tensor:
        x = seq_x.transpose(1, 2)
        x = self.tcn(x).transpose(1, 2)
        lengths = seq_mask.sum(dim=1).clamp(min=1)
        last_index = lengths - 1
        seq_repr = x[torch.arange(x.size(0), device=x.device), last_index]
        static_repr = self.static_encoder(static_x)
        emb = self.stock_emb(stock_idx)
        return self.classifier(torch.cat([seq_repr, static_repr, emb], dim=1))


class ProbSparseSelfAttention(nn.Module):
    def __init__(self, hidden_dim: int, n_heads: int, dropout: float, factor: int = 5) -> None:
        super().__init__()
        if hidden_dim % n_heads != 0:
            raise ValueError(f"hidden_dim={hidden_dim} must be divisible by n_heads={n_heads}")
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.factor = factor
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        return x.view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, length, _ = x.shape
        return x.transpose(1, 2).contiguous().view(batch, length, self.hidden_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))

        key_mask = mask[:, None, None, :]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~key_mask, float("-inf"))

        finite_scores = torch.where(torch.isfinite(scores), scores, torch.zeros_like(scores))
        max_scores = finite_scores.max(dim=-1).values
        valid_counts = mask.sum(dim=1).clamp(min=1).view(batch, 1, 1)
        mean_scores = finite_scores.sum(dim=-1) / valid_counts
        sparsity = max_scores - mean_scores
        sparsity = sparsity.masked_fill(~mask[:, None, :], float("-inf"))

        top_u = min(length, max(1, self.factor * int(math.ceil(math.log(length + 1)))))
        top_idx = torch.topk(sparsity, k=top_u, dim=-1).indices

        value_sum = (v * mask[:, None, :, None]).sum(dim=2)
        value_mean = value_sum / mask.sum(dim=1).clamp(min=1).view(batch, 1, 1)
        context = value_mean.unsqueeze(2).expand(batch, self.n_heads, length, self.head_dim).clone()

        selected_scores = scores.gather(dim=2, index=top_idx.unsqueeze(-1).expand(-1, -1, -1, length))
        attn = torch.softmax(selected_scores, dim=-1)
        attn = torch.where(torch.isfinite(attn), attn, torch.zeros_like(attn))
        attn = self.dropout(attn)
        selected_context = torch.matmul(attn, v)
        context.scatter_(dim=2, index=top_idx.unsqueeze(-1).expand(-1, -1, -1, self.head_dim), src=selected_context)
        context = context * mask[:, None, :, None]
        return self.out_proj(self._merge_heads(context))


class InformerEncoderLayer(nn.Module):
    def __init__(self, hidden_dim: int, n_heads: int, dropout: float, factor: int) -> None:
        super().__init__()
        self.attn = ProbSparseSelfAttention(hidden_dim, n_heads, dropout, factor=factor)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x + self.attn(x, mask))
        x = self.norm2(x + self.ffn(x))
        return x * mask.unsqueeze(-1)


class InformerDistillLayer(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, padding_mode="circular")
        self.activation = nn.ELU()
        self.pool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.conv(x.transpose(1, 2))
        x = self.activation(x)
        x = self.pool(x).transpose(1, 2)
        new_mask = F.max_pool1d(mask.float().unsqueeze(1), kernel_size=3, stride=2, padding=1).squeeze(1).bool()
        return x * new_mask.unsqueeze(-1), new_mask


class InformerClassifier(nn.Module):
    def __init__(
        self,
        seq_dim: int,
        static_dim: int,
        n_stocks: int,
        hidden_dim: int,
        emb_dim: int,
        num_layers: int,
        dropout: float,
        n_heads: int,
        seq_len: int,
        factor: int = 5,
    ) -> None:
        super().__init__()
        self.stock_emb = nn.Embedding(n_stocks, emb_dim)
        self.input_proj = nn.Linear(seq_dim, hidden_dim)
        self.pos_enc = PositionalEncoding(seq_len, hidden_dim)
        self.layers = nn.ModuleList(
            [InformerEncoderLayer(hidden_dim, n_heads, dropout, factor=factor) for _ in range(num_layers)]
        )
        self.distill_layers = nn.ModuleList(
            [InformerDistillLayer(hidden_dim) for _ in range(max(0, num_layers - 1))]
        )
        self.static_encoder = MLPBlock(static_dim, hidden_dim, dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2 + emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )

    def forward(
        self,
        seq_x: torch.Tensor,
        seq_mask: torch.Tensor,
        static_x: torch.Tensor,
        stock_idx: torch.Tensor,
    ) -> torch.Tensor:
        x = self.input_proj(seq_x)
        x = self.pos_enc(x)
        mask = seq_mask
        for layer_idx, layer in enumerate(self.layers):
            x = layer(x, mask)
            if layer_idx < len(self.distill_layers):
                x, mask = self.distill_layers[layer_idx](x, mask)
        pooled = (x * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1)
        static_repr = self.static_encoder(static_x)
        emb = self.stock_emb(stock_idx)
        return self.classifier(torch.cat([pooled, static_repr, emb], dim=1))


def build_model(args: argparse.Namespace, static_dim: int, seq_dim: int, n_stocks: int) -> nn.Module:
    if args.model_type == "mlp":
        return TabularMLPClassifier(static_dim, n_stocks, args.hidden_dim, args.emb_dim, args.dropout)
    if args.model_type in {"lstm", "gru"}:
        return RecurrentClassifier(
            args.model_type,
            seq_dim,
            static_dim,
            n_stocks,
            args.hidden_dim,
            args.emb_dim,
            args.num_layers,
            args.dropout,
        )
    if args.model_type in {"lstm_attn", "gru_attn"}:
        return AttentionRNNClassifier(
            "lstm" if args.model_type == "lstm_attn" else "gru",
            seq_dim,
            static_dim,
            n_stocks,
            args.hidden_dim,
            args.emb_dim,
            args.num_layers,
            args.dropout,
        )
    if args.model_type == "transformer":
        return TransformerClassifier(
            seq_dim,
            static_dim,
            n_stocks,
            args.hidden_dim,
            args.emb_dim,
            args.num_layers,
            args.dropout,
            args.n_heads,
            args.seq_len,
        )
    if args.model_type == "tcn":
        return TCNClassifier(seq_dim, static_dim, n_stocks, args.hidden_dim, args.emb_dim, args.dropout)
    if args.model_type == "informer":
        return InformerClassifier(
            seq_dim,
            static_dim,
            n_stocks,
            args.hidden_dim,
            args.emb_dim,
            args.num_layers,
            args.dropout,
            args.n_heads,
            args.seq_len,
        )
    raise ValueError(f"不支持的 model_type: {args.model_type}")


def build_bundle(args: argparse.Namespace) -> Dict[str, object]:
    df = load_dataset(args.data_path)
    df = build_price_features(df)
    splits = time_split_by_global_date(df, args.train_ratio, args.val_ratio, args.test_ratio)
    df = assign_split_column(df, splits)
    df = df.sort_values(["stock_id", "trade_date"]).reset_index(drop=True)

    stock_to_idx, stock_idx = build_stock_mapping(df)
    train_mask = df["split"].eq("train").to_numpy()
    val_mask = df["split"].eq("val").to_numpy()
    test_mask = df["split"].eq("test").to_numpy()

    static_mean, static_std = fit_standardizer(df, DEEP_STATIC_NUMERIC_COLS, train_mask)
    seq_mean, seq_std = fit_standardizer(df, DEEP_SEQUENCE_FEATURE_COLS, train_mask)
    static_x = transform_features(df, DEEP_STATIC_NUMERIC_COLS, static_mean, static_std)
    seq_source = transform_features(df, DEEP_SEQUENCE_FEATURE_COLS, seq_mean, seq_std)
    seq_x, seq_mask = build_sequence_array(df, seq_source, args.seq_len)

    labels = df["label_id"].to_numpy(dtype=np.int64)
    split_index = {
        "train": np.flatnonzero(train_mask),
        "val": np.flatnonzero(val_mask),
        "test": np.flatnonzero(test_mask),
    }
    return {
        "df": df,
        "stock_to_idx": stock_to_idx,
        "stock_idx": stock_idx,
        "labels": labels,
        "static_x": static_x,
        "seq_x": seq_x,
        "seq_mask": seq_mask,
        "split_index": split_index,
        "static_mean": static_mean,
        "static_std": static_std,
        "seq_mean": seq_mean,
        "seq_std": seq_std,
    }


def make_loader(bundle: Dict[str, object], split_name: str, batch_size: int, shuffle: bool) -> DataLoader:
    idx = bundle["split_index"][split_name]
    dataset = TensorDataset(
        torch.tensor(bundle["seq_x"][idx], dtype=torch.float32),
        torch.tensor(bundle["seq_mask"][idx], dtype=torch.bool),
        torch.tensor(bundle["static_x"][idx], dtype=torch.float32),
        torch.tensor(bundle["stock_idx"][idx], dtype=torch.long),
        torch.tensor(bundle["labels"][idx], dtype=torch.long),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    losses = []
    probs_list = []
    labels_list = []
    with torch.no_grad():
        for seq_x, seq_mask, static_x, stock_idx, labels in loader:
            seq_x = seq_x.to(device)
            seq_mask = seq_mask.to(device)
            static_x = static_x.to(device)
            stock_idx = stock_idx.to(device)
            labels = labels.to(device)

            logits = model(seq_x, seq_mask, static_x, stock_idx)
            loss = criterion(logits, labels)
            probs = torch.softmax(logits, dim=1)

            losses.append(loss.item() * labels.size(0))
            probs_list.append(probs.cpu().numpy())
            labels_list.append(labels.cpu().numpy())

    probs = np.concatenate(probs_list, axis=0)
    labels = np.concatenate(labels_list, axis=0)
    avg_loss = float(np.sum(losses) / max(len(labels), 1))
    return avg_loss, probs, labels


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    losses = []
    n_rows = 0
    for seq_x, seq_mask, static_x, stock_idx, labels in loader:
        seq_x = seq_x.to(device)
        seq_mask = seq_mask.to(device)
        static_x = static_x.to(device)
        stock_idx = stock_idx.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(seq_x, seq_mask, static_x, stock_idx)
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        batch_size = labels.size(0)
        losses.append(loss.item() * batch_size)
        n_rows += batch_size
    return float(np.sum(losses) / max(n_rows, 1))


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument(
        "--model_type",
        type=str,
        choices=["mlp", "lstm", "gru", "tcn", "transformer", "lstm_attn", "gru_attn", "informer"],
        required=True,
    )
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.2)
    parser.add_argument("--seq_len", type=int, default=20)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--emb_dim", type=int, default=16)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--max_epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

    outdir = ensure_dir(args.output_dir)
    start_time = time.time()
    bundle = build_bundle(args)
    df = bundle["df"]

    train_loader = make_loader(bundle, "train", args.batch_size, shuffle=True)
    val_loader = make_loader(bundle, "val", args.batch_size, shuffle=False)
    test_loader = make_loader(bundle, "test", args.batch_size, shuffle=False)

    device = torch.device("cpu")
    model = build_model(
        args,
        static_dim=len(DEEP_STATIC_NUMERIC_COLS),
        seq_dim=len(DEEP_SEQUENCE_FEATURE_COLS),
        n_stocks=len(bundle["stock_to_idx"]),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    class_weights = compute_class_weights(bundle["labels"][bundle["split_index"]["train"]]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    best_state = None
    best_epoch = -1
    best_val_f1 = -1.0
    stale_epochs = 0
    history_rows = []

    for epoch in range(1, args.max_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_probs, val_labels = evaluate(model, val_loader, criterion, device)
        val_pred = val_probs.argmax(axis=1)
        val_metrics = build_metrics(val_labels, val_pred)
        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            }
        )

        improved = val_metrics["macro_f1"] > best_val_f1 + 1e-6
        if improved:
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1

        print(
            f"[{args.model_type}] epoch {epoch:02d} "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} val_macro_f1={val_metrics['macro_f1']:.4f}"
        )
        if stale_epochs >= args.patience:
            print(f"[{args.model_type}] 早停触发，best_epoch={best_epoch}")
            break

    if best_state is None:
        raise RuntimeError("训练过程中没有保存到有效模型。")
    model.load_state_dict(best_state)

    val_loss, val_probs, val_labels = evaluate(model, val_loader, criterion, device)
    test_loss, test_probs, test_labels = evaluate(model, test_loader, criterion, device)
    val_metrics = build_metrics(val_labels, val_probs.argmax(axis=1))
    test_metrics = build_metrics(test_labels, test_probs.argmax(axis=1))

    history_df = pd.DataFrame(history_rows)
    history_df.to_csv(Path(outdir) / "training_history.csv", index=False, encoding="utf-8-sig")
    torch.save({"model_state_dict": model.state_dict(), "args": vars(args)}, Path(outdir) / "model.pt")

    val_df = df.iloc[bundle["split_index"]["val"]].copy()
    test_df = df.iloc[bundle["split_index"]["test"]].copy()
    save_predictions(val_df, val_probs, Path(outdir) / "val_predictions.csv")
    save_predictions(test_df, test_probs, Path(outdir) / "test_predictions.csv")
    save_report(val_metrics, str(Path(outdir) / "classification_report_val.txt"))
    save_report(test_metrics, str(Path(outdir) / "classification_report_test.txt"))
    save_report(test_metrics, str(Path(outdir) / "classification_report.txt"))

    summary = {
        "model": MODEL_NAME_MAP[args.model_type],
        "model_type": args.model_type,
        "data_path": args.data_path,
        "seq_len": args.seq_len,
        "seq_feature_cols": DEEP_SEQUENCE_FEATURE_COLS,
        "static_feature_cols": DEEP_STATIC_NUMERIC_COLS,
        "cat_feature_cols": PRICE_CAT_COLS,
        "n_parameters": count_parameters(model),
        "n_stocks": len(bundle["stock_to_idx"]),
        "train_samples": int(len(bundle["split_index"]["train"])),
        "val_samples": int(len(bundle["split_index"]["val"])),
        "test_samples": int(len(bundle["split_index"]["test"])),
        "best_epoch": best_epoch,
        "val_loss": val_loss,
        "test_loss": test_loss,
        "train_seconds": round(time.time() - start_time, 2),
        "hyperparams": {
            "hidden_dim": args.hidden_dim,
            "emb_dim": args.emb_dim,
            "num_layers": args.num_layers,
            "n_heads": args.n_heads,
            "dropout": args.dropout,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "max_epochs": args.max_epochs,
            "patience": args.patience,
            "seed": args.seed,
        },
        "val": {k: v for k, v in val_metrics.items() if k != "classification_report"},
        "test": {k: v for k, v in test_metrics.items() if k != "classification_report"},
    }
    save_json(summary, str(Path(outdir) / "metrics.json"))

    print(f"[OK] {MODEL_NAME_MAP[args.model_type]} 训练完成")
    print(f"best_epoch={best_epoch}")
    print(f"Test accuracy={test_metrics['accuracy']:.4f}")
    print(f"Test macro-F1={test_metrics['macro_f1']:.4f}")
    print(f"Test balanced_accuracy={test_metrics['balanced_accuracy']:.4f}")
    print(f"结果目录: {outdir}")


if __name__ == "__main__":
    main()
