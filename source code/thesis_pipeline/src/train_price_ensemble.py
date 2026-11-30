from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

from common import build_metrics, ensure_dir, save_json, save_report
from price_baseline_utils import save_predictions


KEY_COLS = ["stock_id", "trade_date", "label_true"]
PROB_COLS = ["p_down", "p_neutral", "p_up"]


def load_pred_df(run_dir: Path, split_name: str, alias: str) -> pd.DataFrame:
    df = pd.read_csv(run_dir / f"{split_name}_predictions.csv")
    rename_map = {col: f"{col}_{alias}" for col in PROB_COLS}
    return df[KEY_COLS + PROB_COLS].rename(columns=rename_map)


def merge_branch_predictions(member_dirs: Dict[str, Path], split_name: str) -> pd.DataFrame:
    merged = None
    for alias, run_dir in member_dirs.items():
        branch_df = load_pred_df(run_dir, split_name, alias)
        merged = branch_df if merged is None else merged.merge(branch_df, on=KEY_COLS, how="inner")
    if merged is None:
        raise ValueError("No member prediction directories provided.")
    return merged


def iter_simplex_weights(n_members: int, step: float) -> Iterable[Tuple[float, ...]]:
    units = int(round(1.0 / step))
    for parts in product(range(units + 1), repeat=n_members):
        if sum(parts) != units:
            continue
        yield tuple(part * step for part in parts)


def blend_probs(df: pd.DataFrame, aliases: Sequence[str], weights: Sequence[float]) -> np.ndarray:
    probs = np.zeros((len(df), 3), dtype=np.float64)
    for alias, weight in zip(aliases, weights):
        branch_probs = df[[f"p_down_{alias}", f"p_neutral_{alias}", f"p_up_{alias}"]].to_numpy(dtype=np.float64)
        probs += weight * branch_probs
    return probs


def rank_key(metrics: Dict[str, float]) -> Tuple[float, float, float]:
    return metrics["macro_f1"], metrics["balanced_accuracy"], metrics["accuracy"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument(
        "--member",
        action="append",
        nargs=2,
        metavar=("ALIAS", "RUN_DIR"),
        required=True,
        help="Repeatable member spec, for example: --member b3 D:/.../b3_lstm",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outdir = ensure_dir(args.output_dir)

    member_dirs = {alias: Path(run_dir) for alias, run_dir in args.member}
    aliases = list(member_dirs.keys())

    val_df = merge_branch_predictions(member_dirs, "val")
    test_df = merge_branch_predictions(member_dirs, "test")

    best = None
    search_rows: List[Dict[str, object]] = []
    for weights in iter_simplex_weights(len(aliases), args.step):
        val_probs = blend_probs(val_df, aliases, weights)
        val_pred = val_probs.argmax(axis=1)
        val_metrics = build_metrics(val_df["label_true"].to_numpy(dtype=np.int64), val_pred)

        row: Dict[str, object] = {
            "weights": "|".join(f"{alias}={weight:.2f}" for alias, weight in zip(aliases, weights)),
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
        }
        search_rows.append(row)

        if best is None or rank_key(val_metrics) > rank_key(best["val_metrics"]):
            best = {"weights": weights, "val_metrics": val_metrics}

    if best is None:
        raise RuntimeError("No valid ensemble weights found.")

    best_weights = best["weights"]
    val_probs = blend_probs(val_df, aliases, best_weights)
    test_probs = blend_probs(test_df, aliases, best_weights)
    val_metrics = build_metrics(val_df["label_true"].to_numpy(dtype=np.int64), val_probs.argmax(axis=1))
    test_metrics = build_metrics(test_df["label_true"].to_numpy(dtype=np.int64), test_probs.argmax(axis=1))

    search_df = pd.DataFrame(search_rows).sort_values(
        ["val_macro_f1", "val_balanced_accuracy", "val_accuracy"], ascending=False
    )
    search_df.to_csv(Path(outdir) / "weight_search.csv", index=False, encoding="utf-8-sig")

    val_out_df = val_df[KEY_COLS].copy().rename(columns={"label_true": "label_id"})
    test_out_df = test_df[KEY_COLS].copy().rename(columns={"label_true": "label_id"})
    val_out_df["trade_date"] = pd.to_datetime(val_out_df["trade_date"])
    test_out_df["trade_date"] = pd.to_datetime(test_out_df["trade_date"])
    save_predictions(val_out_df, val_probs, Path(outdir) / "val_predictions.csv")
    save_predictions(test_out_df, test_probs, Path(outdir) / "test_predictions.csv")
    save_report(val_metrics, str(Path(outdir) / "classification_report_val.txt"))
    save_report(test_metrics, str(Path(outdir) / "classification_report_test.txt"))
    save_report(test_metrics, str(Path(outdir) / "classification_report.txt"))

    summary = {
        "model": "B8_price_ensemble",
        "member_dirs": {alias: str(path) for alias, path in member_dirs.items()},
        "member_aliases": aliases,
        "search_step": args.step,
        "best_weights": {alias: weight for alias, weight in zip(aliases, best_weights)},
        "val": {k: v for k, v in val_metrics.items() if k != "classification_report"},
        "test": {k: v for k, v in test_metrics.items() if k != "classification_report"},
    }
    save_json(summary, str(Path(outdir) / "metrics.json"))

    print("[OK] price ensemble complete")
    print("best_weights =", summary["best_weights"])
    print(f"Test accuracy = {test_metrics['accuracy']:.4f}")
    print(f"Test macro-F1 = {test_metrics['macro_f1']:.4f}")
    print(f"Test balanced_accuracy = {test_metrics['balanced_accuracy']:.4f}")
    print(f"Output dir: {outdir}")


if __name__ == "__main__":
    main()
