from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

from common import build_metrics, ensure_dir, entropy_from_probs, save_json, save_report


KEY_COLS = ["stock_id", "trade_date"]
PROB_COLS = ["p_down", "p_neutral", "p_up"]
ALT_PROB_COLS = ["prob_down", "prob_neutral", "prob_up"]


class MoEGateNet(nn.Module):
    def __init__(self, input_dim: int, n_experts: int, hidden_dim: int, dropout: float, temperature: float) -> None:
        super().__init__()
        self.temperature = temperature
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_experts),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.net(x) / self.temperature
        return torch.softmax(logits, dim=1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a small neural mixture-of-experts gate over existing prediction CSVs."
    )
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument(
        "--expert",
        action="append",
        nargs=2,
        metavar=("ALIAS", "RUN_DIR"),
        required=True,
        help="Repeatable expert spec, e.g. --expert b14 D:/.../b14_price_ensemble_b8_threshold_tuned",
    )
    parser.add_argument("--hidden_dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--max_epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--entropy_reg", type=float, default=1e-3)
    parser.add_argument("--cv_folds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def normalize_probs(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    arr = np.clip(arr, 1e-8, None)
    row_sum = arr.sum(axis=1, keepdims=True)
    row_sum = np.where(row_sum <= 0, 1.0, row_sum)
    return arr / row_sum


def detect_prob_cols(df: pd.DataFrame) -> List[str]:
    if all(col in df.columns for col in PROB_COLS):
        return PROB_COLS
    if all(col in df.columns for col in ALT_PROB_COLS):
        return ALT_PROB_COLS
    raise ValueError(f"Probability columns not found. Columns: {df.columns.tolist()}")


def detect_label_col(df: pd.DataFrame) -> str:
    for col in ["label_true", "label_id", "y_true"]:
        if col in df.columns:
            return col
    raise ValueError(f"Label column not found. Columns: {df.columns.tolist()}")


def load_expert_split(run_dir: Path, split_name: str, alias: str) -> pd.DataFrame:
    path = run_dir / f"{split_name}_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing prediction file: {path}")

    df = pd.read_csv(path)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    prob_cols = detect_prob_cols(df)
    label_col = detect_label_col(df)
    out = df[KEY_COLS + [label_col] + prob_cols].copy()
    out = out.rename(columns={label_col: "label_true"})
    out["label_true"] = pd.to_numeric(out["label_true"], errors="raise").astype(int)

    probs = normalize_probs(out[prob_cols].to_numpy(dtype=np.float64))
    for i, col in enumerate(PROB_COLS):
        out[f"{col}_{alias}"] = probs[:, i]
    return out[KEY_COLS + ["label_true"] + [f"{col}_{alias}" for col in PROB_COLS]]


def merge_expert_predictions(experts: Sequence[Tuple[str, Path]], split_name: str) -> pd.DataFrame:
    merged: pd.DataFrame | None = None
    for alias, run_dir in experts:
        branch = load_expert_split(run_dir, split_name, alias)
        if merged is None:
            merged = branch
            continue

        check = merged[KEY_COLS + ["label_true"]].merge(
            branch[KEY_COLS + ["label_true"]],
            on=KEY_COLS,
            how="inner",
            suffixes=("_base", f"_{alias}"),
        )
        mismatch = check[f"label_true_{alias}"].ne(check["label_true_base"])
        if mismatch.any():
            raise ValueError(f"Label mismatch for expert {alias} on split {split_name}")

        branch = branch.drop(columns=["label_true"])
        merged = merged.merge(branch, on=KEY_COLS, how="inner")

    if merged is None:
        raise ValueError("No experts provided.")
    return merged.sort_values(["trade_date", "stock_id"]).reset_index(drop=True)


def get_expert_probs(df: pd.DataFrame, aliases: Sequence[str]) -> np.ndarray:
    probs = []
    for alias in aliases:
        arr = df[[f"{col}_{alias}" for col in PROB_COLS]].to_numpy(dtype=np.float64)
        probs.append(normalize_probs(arr))
    return np.stack(probs, axis=1).astype(np.float32)


def build_gate_features(df: pd.DataFrame, aliases: Sequence[str]) -> Tuple[np.ndarray, List[str]]:
    expert_probs = get_expert_probs(df, aliases).astype(np.float64)
    n_rows, n_experts, n_classes = expert_probs.shape
    pred = expert_probs.argmax(axis=2)

    feat: Dict[str, np.ndarray] = {}
    for i, alias in enumerate(aliases):
        probs = expert_probs[:, i, :]
        for j, label in enumerate(["down", "neutral", "up"]):
            feat[f"{alias}_p_{label}"] = probs[:, j]
        ordered = np.sort(probs, axis=1)
        feat[f"{alias}_conf"] = ordered[:, -1]
        feat[f"{alias}_margin"] = ordered[:, -1] - ordered[:, -2]
        feat[f"{alias}_entropy"] = entropy_from_probs(probs) / np.log(n_classes)
        for j, label in enumerate(["down", "neutral", "up"]):
            feat[f"{alias}_pred_is_{label}"] = (pred[:, i] == j).astype(float)

    mean_probs = expert_probs.mean(axis=1)
    std_probs = expert_probs.std(axis=1)
    for j, label in enumerate(["down", "neutral", "up"]):
        feat[f"mean_p_{label}"] = mean_probs[:, j]
        feat[f"std_p_{label}"] = std_probs[:, j]
        feat[f"vote_share_{label}"] = (pred == j).mean(axis=1)

    first_pred = pred[:, 0]
    feat["n_unique_predictions"] = np.array([len(set(row.tolist())) for row in pred], dtype=float)
    feat["all_experts_agree"] = (feat["n_unique_predictions"] == 1).astype(float)
    for i, alias in enumerate(aliases[1:], start=1):
        feat[f"{alias}_agree_first"] = (pred[:, i] == first_pred).astype(float)
        feat[f"{alias}_l1_from_first"] = np.abs(expert_probs[:, i, :] - expert_probs[:, 0, :]).sum(axis=1)

    columns = list(feat.keys())
    x = pd.DataFrame(feat, columns=columns).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    assert len(x) == n_rows
    return x.to_numpy(dtype=np.float32), columns


def chronological_folds(dates: pd.Series, n_folds: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    unique_dates = np.array(sorted(pd.to_datetime(dates).unique()))
    n_blocks = max(n_folds + 1, 2)
    if len(unique_dates) < n_blocks:
        return []

    chunks = [chunk for chunk in np.array_split(unique_dates, n_blocks) if len(chunk) > 0]
    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    dt = pd.to_datetime(dates)
    for i in range(1, len(chunks)):
        train_dates = np.concatenate(chunks[:i])
        valid_dates = chunks[i]
        train_idx = np.where(dt.isin(train_dates))[0]
        valid_idx = np.where(dt.isin(valid_dates))[0]
        if len(train_idx) > 0 and len(valid_idx) > 0:
            folds.append((train_idx, valid_idx))
    return folds[:n_folds]


def rank_key(metrics: Dict[str, object]) -> Tuple[float, float, float]:
    return (
        float(metrics["macro_f1"]),
        float(metrics["balanced_accuracy"]),
        float(metrics["accuracy"]),
    )


def class_weights_from_y(y: np.ndarray, device: torch.device) -> torch.Tensor:
    counts = np.bincount(y, minlength=3).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (len(counts) * counts)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


def mixture_loss(
    weights: torch.Tensor,
    expert_probs: torch.Tensor,
    y: torch.Tensor,
    class_weights: torch.Tensor,
    entropy_reg: float,
) -> torch.Tensor:
    final_probs = torch.sum(weights.unsqueeze(-1) * expert_probs, dim=1).clamp(min=1e-8, max=1.0)
    ce = F.nll_loss(torch.log(final_probs), y, weight=class_weights)
    gate_entropy = -(weights.clamp(min=1e-8) * torch.log(weights.clamp(min=1e-8))).sum(dim=1).mean()
    return ce - entropy_reg * gate_entropy


def predict_probs_and_weights(
    model: MoEGateNet,
    scaler: StandardScaler,
    x: np.ndarray,
    expert_probs: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    x_scaled = scaler.transform(x).astype(np.float32)
    weights_out: List[np.ndarray] = []
    probs_out: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(x_scaled), batch_size):
            end = start + batch_size
            xb = torch.tensor(x_scaled[start:end], dtype=torch.float32, device=device)
            pb = torch.tensor(expert_probs[start:end], dtype=torch.float32, device=device)
            wb = model(xb)
            fb = torch.sum(wb.unsqueeze(-1) * pb, dim=1)
            weights_out.append(wb.cpu().numpy())
            probs_out.append(fb.cpu().numpy())
    return np.vstack(probs_out), np.vstack(weights_out)


def fit_with_early_stop(
    x_train: np.ndarray,
    p_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    p_valid: np.ndarray,
    y_valid: np.ndarray,
    args: argparse.Namespace,
    input_dim: int,
    n_experts: int,
    device: torch.device,
) -> Tuple[MoEGateNet, StandardScaler, int, Dict[str, object]]:
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train).astype(np.float32)

    model = MoEGateNet(
        input_dim=input_dim,
        n_experts=n_experts,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        temperature=args.temperature,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    class_weights = class_weights_from_y(y_train, device)

    dataset = torch.utils.data.TensorDataset(
        torch.tensor(x_train_scaled, dtype=torch.float32),
        torch.tensor(p_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
    )

    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_metrics: Dict[str, object] | None = None
    stale = 0

    for epoch in range(1, args.max_epochs + 1):
        model.train()
        for xb, pb, yb in loader:
            xb = xb.to(device)
            pb = pb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            weights = model(xb)
            loss = mixture_loss(weights, pb, yb, class_weights, args.entropy_reg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

        valid_probs, _ = predict_probs_and_weights(model, scaler, x_valid, p_valid, args.batch_size, device)
        valid_metrics = build_metrics(y_valid, valid_probs.argmax(axis=1))
        if best_metrics is None or rank_key(valid_metrics) > rank_key(best_metrics):
            best_metrics = valid_metrics
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break

    model.load_state_dict(best_state)
    if best_metrics is None:
        best_metrics = build_metrics(y_valid, predict_probs_and_weights(model, scaler, x_valid, p_valid, args.batch_size, device)[0].argmax(axis=1))
    return model, scaler, best_epoch, best_metrics


def fit_fixed_epochs(
    x_train: np.ndarray,
    p_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int,
    args: argparse.Namespace,
    input_dim: int,
    n_experts: int,
    device: torch.device,
) -> Tuple[MoEGateNet, StandardScaler]:
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train).astype(np.float32)
    model = MoEGateNet(
        input_dim=input_dim,
        n_experts=n_experts,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        temperature=args.temperature,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    class_weights = class_weights_from_y(y_train, device)

    dataset = torch.utils.data.TensorDataset(
        torch.tensor(x_train_scaled, dtype=torch.float32),
        torch.tensor(p_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    generator = torch.Generator()
    generator.manual_seed(args.seed + 1009)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=True, generator=generator)

    for _ in range(max(1, epochs)):
        model.train()
        for xb, pb, yb in loader:
            xb = xb.to(device)
            pb = pb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            weights = model(xb)
            loss = mixture_loss(weights, pb, yb, class_weights, args.entropy_reg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

    return model, scaler


def save_predictions(
    df: pd.DataFrame,
    probs: np.ndarray,
    weights: np.ndarray,
    aliases: Sequence[str],
    out_path: Path,
) -> None:
    out = pd.DataFrame(
        {
            "stock_id": df["stock_id"].values,
            "trade_date": pd.to_datetime(df["trade_date"]).dt.strftime("%Y-%m-%d").values,
            "label_true": df["label_true"].values,
            "label_pred": probs.argmax(axis=1),
            "p_down": probs[:, 0],
            "p_neutral": probs[:, 1],
            "p_up": probs[:, 2],
        }
    )
    for i, alias in enumerate(aliases):
        out[f"w_{alias}"] = weights[:, i]
        expert_probs = df[[f"{col}_{alias}" for col in PROB_COLS]].to_numpy(dtype=np.float64)
        out[f"pred_{alias}"] = expert_probs.argmax(axis=1)
        out[f"conf_{alias}"] = expert_probs.max(axis=1)
    out.to_csv(out_path, index=False, encoding="utf-8-sig")


def summarize_weights(weights: np.ndarray, aliases: Sequence[str]) -> Tuple[pd.DataFrame, Dict[str, Dict[str, float]]]:
    rows = []
    summary: Dict[str, Dict[str, float]] = {}
    for i, alias in enumerate(aliases):
        values = weights[:, i]
        row = {
            "expert": alias,
            "mean": float(values.mean()),
            "std": float(values.std()),
            "p10": float(np.quantile(values, 0.10)),
            "p50": float(np.quantile(values, 0.50)),
            "p90": float(np.quantile(values, 0.90)),
        }
        rows.append(row)
        summary[alias] = {k: v for k, v in row.items() if k != "expert"}
    return pd.DataFrame(rows), summary


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    outdir = ensure_dir(args.output_dir)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    experts = [(alias, Path(run_dir)) for alias, run_dir in args.expert]
    aliases = [alias for alias, _ in experts]
    if len(set(aliases)) != len(aliases):
        raise ValueError(f"Duplicate expert aliases are not allowed: {aliases}")
    if len(aliases) < 2:
        raise ValueError("At least two experts are required.")

    val_df = merge_expert_predictions(experts, "val")
    test_df = merge_expert_predictions(experts, "test")
    x_val, feature_cols = build_gate_features(val_df, aliases)
    x_test, _ = build_gate_features(test_df, aliases)
    p_val = get_expert_probs(val_df, aliases)
    p_test = get_expert_probs(test_df, aliases)
    y_val = val_df["label_true"].to_numpy(dtype=np.int64)
    y_test = test_df["label_true"].to_numpy(dtype=np.int64)

    folds = chronological_folds(val_df["trade_date"], args.cv_folds)
    oof_probs = p_val[:, 0, :].copy()
    oof_weights = np.zeros((len(val_df), len(aliases)), dtype=np.float32)
    oof_weights[:, 0] = 1.0
    covered = np.zeros(len(val_df), dtype=bool)
    fold_rows: List[Dict[str, object]] = []
    fold_best_epochs: List[int] = []

    for fold_id, (train_idx, valid_idx) in enumerate(folds, start=1):
        model, scaler, best_epoch, best_metrics = fit_with_early_stop(
            x_val[train_idx],
            p_val[train_idx],
            y_val[train_idx],
            x_val[valid_idx],
            p_val[valid_idx],
            y_val[valid_idx],
            args,
            input_dim=x_val.shape[1],
            n_experts=len(aliases),
            device=device,
        )
        fold_probs, fold_weights = predict_probs_and_weights(
            model, scaler, x_val[valid_idx], p_val[valid_idx], args.batch_size, device
        )
        oof_probs[valid_idx] = fold_probs
        oof_weights[valid_idx] = fold_weights
        covered[valid_idx] = True
        fold_best_epochs.append(best_epoch)
        fold_rows.append(
            {
                "fold": fold_id,
                "train_rows": int(len(train_idx)),
                "valid_rows": int(len(valid_idx)),
                "best_epoch": int(best_epoch),
                "valid_accuracy": best_metrics["accuracy"],
                "valid_macro_f1": best_metrics["macro_f1"],
                "valid_balanced_accuracy": best_metrics["balanced_accuracy"],
            }
        )

    oof_metrics = build_metrics(y_val, oof_probs.argmax(axis=1))
    covered_metrics = build_metrics(y_val[covered], oof_probs[covered].argmax(axis=1)) if covered.any() else None

    if folds:
        final_epochs = int(np.median(fold_best_epochs))
    else:
        final_epochs = min(args.max_epochs, 80)
    final_epochs = max(1, final_epochs)

    final_model, final_scaler = fit_fixed_epochs(
        x_val,
        p_val,
        y_val,
        final_epochs,
        args,
        input_dim=x_val.shape[1],
        n_experts=len(aliases),
        device=device,
    )
    val_fit_probs, val_fit_weights = predict_probs_and_weights(final_model, final_scaler, x_val, p_val, args.batch_size, device)
    test_probs, test_weights = predict_probs_and_weights(final_model, final_scaler, x_test, p_test, args.batch_size, device)
    val_fit_metrics = build_metrics(y_val, val_fit_probs.argmax(axis=1))
    test_metrics = build_metrics(y_test, test_probs.argmax(axis=1))

    pd.DataFrame(fold_rows).to_csv(Path(outdir) / "cv_folds.csv", index=False, encoding="utf-8-sig")
    save_predictions(val_df, oof_probs, oof_weights, aliases, Path(outdir) / "val_predictions.csv")
    save_predictions(val_df, val_fit_probs, val_fit_weights, aliases, Path(outdir) / "val_fit_predictions.csv")
    save_predictions(test_df, test_probs, test_weights, aliases, Path(outdir) / "test_predictions.csv")
    save_report(oof_metrics, str(Path(outdir) / "classification_report_val_oof.txt"))
    save_report(test_metrics, str(Path(outdir) / "classification_report_test.txt"))
    save_report(test_metrics, str(Path(outdir) / "classification_report.txt"))

    val_weight_df, val_weight_summary = summarize_weights(val_fit_weights, aliases)
    test_weight_df, test_weight_summary = summarize_weights(test_weights, aliases)
    val_weight_df.to_csv(Path(outdir) / "val_fit_weight_summary.csv", index=False, encoding="utf-8-sig")
    test_weight_df.to_csv(Path(outdir) / "test_weight_summary.csv", index=False, encoding="utf-8-sig")

    summary = {
        "model": "nn_moe_gate",
        "expert_dirs": {alias: str(path) for alias, path in experts},
        "expert_aliases": aliases,
        "feature_cols": feature_cols,
        "hyperparameters": {
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "max_epochs": args.max_epochs,
            "patience": args.patience,
            "entropy_reg": args.entropy_reg,
            "cv_folds": args.cv_folds,
            "seed": args.seed,
            "temperature": args.temperature,
            "final_epochs": final_epochs,
        },
        "val_oof_covered_rows": int(covered.sum()),
        "val_oof_total_rows": int(len(val_df)),
        "val_oof": {k: v for k, v in oof_metrics.items() if k != "classification_report"},
        "val_oof_covered_only": (
            {k: v for k, v in covered_metrics.items() if k != "classification_report"} if covered_metrics else None
        ),
        "val_fit": {k: v for k, v in val_fit_metrics.items() if k != "classification_report"},
        "test": {k: v for k, v in test_metrics.items() if k != "classification_report"},
        "val_fit_weight_summary": val_weight_summary,
        "test_weight_summary": test_weight_summary,
        "note": (
            "The gate is trained on the validation split because the existing expert folders do not provide "
            "uniform out-of-fold train predictions. Test metrics are the primary held-out check."
        ),
    }
    save_json(summary, str(Path(outdir) / "metrics.json"))

    lines = [
        "# NN MoE Gate",
        "",
        "This experiment trains a small neural gate. Inputs are expert probabilities, confidence, entropy, margins,",
        "vote shares, and disagreement features. The gate outputs a softmax weight for each expert; final class",
        "probabilities are the weighted sum of expert probabilities.",
        "",
        f"- experts: `{', '.join(aliases)}`",
        f"- final epochs: `{final_epochs}`",
        f"- val OOF covered rows: `{int(covered.sum())}/{len(val_df)}`",
        f"- val OOF accuracy: `{oof_metrics['accuracy']:.4f}`",
        f"- val OOF macro-F1: `{oof_metrics['macro_f1']:.4f}`",
        f"- val OOF balanced accuracy: `{oof_metrics['balanced_accuracy']:.4f}`",
        f"- test accuracy: `{test_metrics['accuracy']:.4f}`",
        f"- test macro-F1: `{test_metrics['macro_f1']:.4f}`",
        f"- test balanced accuracy: `{test_metrics['balanced_accuracy']:.4f}`",
        "",
        "Mean test gate weights:",
    ]
    for alias in aliases:
        lines.append(f"- {alias}: `{test_weight_summary[alias]['mean']:.4f}`")
    Path(outdir / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    print("[OK] NN MoE gate complete")
    print(f"Experts: {', '.join(aliases)}")
    print(f"Val OOF macro-F1: {oof_metrics['macro_f1']:.4f}")
    print(f"Test accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Test macro-F1: {test_metrics['macro_f1']:.4f}")
    print(f"Test balanced_accuracy: {test_metrics['balanced_accuracy']:.4f}")
    print(f"Output dir: {outdir}")


if __name__ == "__main__":
    main()
