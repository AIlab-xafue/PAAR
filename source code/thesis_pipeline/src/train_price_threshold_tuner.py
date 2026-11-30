from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from common import build_metrics, ensure_dir, save_json, save_report


PROB_COLS = ["p_down", "p_neutral", "p_up"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_run_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--down_min", type=float, default=0.24)
    parser.add_argument("--down_max", type=float, default=0.47)
    parser.add_argument("--up_min", type=float, default=0.24)
    parser.add_argument("--up_max", type=float, default=0.45)
    parser.add_argument("--step", type=float, default=0.01)
    return parser.parse_args()


def load_predictions(run_dir: Path, split_name: str) -> pd.DataFrame:
    df = pd.read_csv(run_dir / f"{split_name}_predictions.csv")
    required = ["stock_id", "trade_date", "label_true"] + PROB_COLS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{split_name}_predictions.csv 缺少列: {missing}")
    return df.copy()


def apply_direction_threshold_rule(df: pd.DataFrame, down_thr: float, up_thr: float) -> Tuple[np.ndarray, Dict[str, int]]:
    probs = df[PROB_COLS].to_numpy(dtype=np.float64)
    pred = probs.argmax(axis=1)
    neutral_mask = pred == 1
    down_mask = neutral_mask & (probs[:, 0] >= down_thr) & (probs[:, 0] >= probs[:, 2])
    up_mask = neutral_mask & (probs[:, 2] >= up_thr) & (probs[:, 2] > probs[:, 0])

    tuned_pred = pred.copy()
    tuned_pred[down_mask] = 0
    tuned_pred[up_mask] = 2
    stats = {
        "neutral_rows": int(neutral_mask.sum()),
        "down_gate_rows": int(down_mask.sum()),
        "up_gate_rows": int(up_mask.sum()),
        "changed_rows": int((tuned_pred != pred).sum()),
    }
    return tuned_pred, stats


def save_tuned_predictions(df: pd.DataFrame, pred: np.ndarray, out_path: Path) -> None:
    out = df.copy()
    out["label_pred"] = pred.astype(int)
    out.to_csv(out_path, index=False, encoding="utf-8-sig")


def iter_grid(min_v: float, max_v: float, step: float) -> List[float]:
    n_steps = int(round((max_v - min_v) / step))
    return [round(min_v + i * step, 4) for i in range(n_steps + 1)]


def main() -> None:
    args = parse_args()
    base_run_dir = Path(args.base_run_dir)
    outdir = ensure_dir(args.output_dir)

    val_df = load_predictions(base_run_dir, "val")
    test_df = load_predictions(base_run_dir, "test")
    y_val = val_df["label_true"].to_numpy(dtype=np.int64)
    y_test = test_df["label_true"].to_numpy(dtype=np.int64)

    search_rows = []
    best = None
    for down_thr in iter_grid(args.down_min, args.down_max, args.step):
        for up_thr in iter_grid(args.up_min, args.up_max, args.step):
            val_pred, gate_stats = apply_direction_threshold_rule(val_df, down_thr, up_thr)
            val_metrics = build_metrics(y_val, val_pred)
            row = {
                "down_thr": down_thr,
                "up_thr": up_thr,
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_balanced_accuracy": val_metrics["balanced_accuracy"],
                **{f"val_{k}": v for k, v in gate_stats.items()},
            }
            search_rows.append(row)
            key = (val_metrics["macro_f1"], val_metrics["balanced_accuracy"], val_metrics["accuracy"])
            if best is None or key > best["key"]:
                best = {"key": key, "down_thr": down_thr, "up_thr": up_thr, "val_metrics": val_metrics, "val_stats": gate_stats}

    if best is None:
        raise RuntimeError("阈值搜索失败。")

    val_pred, val_stats = apply_direction_threshold_rule(val_df, best["down_thr"], best["up_thr"])
    test_pred, test_stats = apply_direction_threshold_rule(test_df, best["down_thr"], best["up_thr"])
    val_metrics = build_metrics(y_val, val_pred)
    test_metrics = build_metrics(y_test, test_pred)

    save_tuned_predictions(val_df, val_pred, Path(outdir) / "val_predictions.csv")
    save_tuned_predictions(test_df, test_pred, Path(outdir) / "test_predictions.csv")
    save_report(val_metrics, str(Path(outdir) / "classification_report_val.txt"))
    save_report(test_metrics, str(Path(outdir) / "classification_report_test.txt"))
    save_report(test_metrics, str(Path(outdir) / "classification_report.txt"))

    pd.DataFrame(search_rows).sort_values(
        ["val_macro_f1", "val_balanced_accuracy", "val_accuracy"], ascending=False
    ).to_csv(Path(outdir) / "threshold_search.csv", index=False, encoding="utf-8-sig")

    summary = {
        "model": "B14_price_threshold_tuned",
        "base_run_dir": str(base_run_dir),
        "search": {
            "down_min": args.down_min,
            "down_max": args.down_max,
            "up_min": args.up_min,
            "up_max": args.up_max,
            "step": args.step,
        },
        "best_thresholds": {"down_thr": best["down_thr"], "up_thr": best["up_thr"]},
        "val_gate_stats": val_stats,
        "test_gate_stats": test_stats,
        "val": {k: v for k, v in val_metrics.items() if k != "classification_report"},
        "test": {k: v for k, v in test_metrics.items() if k != "classification_report"},
    }
    save_json(summary, str(Path(outdir) / "metrics.json"))

    summary_md = [
        "# Price Threshold Tuning",
        "",
        f"- Base run: `{base_run_dir}`",
        f"- Best down threshold: `{best['down_thr']:.2f}`",
        f"- Best up threshold: `{best['up_thr']:.2f}`",
        "",
        "## Validation",
        f"- accuracy: `{val_metrics['accuracy']:.4f}`",
        f"- macro-F1: `{val_metrics['macro_f1']:.4f}`",
        f"- balanced accuracy: `{val_metrics['balanced_accuracy']:.4f}`",
        f"- changed rows: `{val_stats['changed_rows']}`",
        "",
        "## Test",
        f"- accuracy: `{test_metrics['accuracy']:.4f}`",
        f"- macro-F1: `{test_metrics['macro_f1']:.4f}`",
        f"- balanced accuracy: `{test_metrics['balanced_accuracy']:.4f}`",
        f"- changed rows: `{test_stats['changed_rows']}`",
    ]
    Path(outdir, "summary.md").write_text("\n".join(summary_md), encoding="utf-8")

    print("[OK] price threshold tuning complete")
    print(f"best_down_thr = {best['down_thr']:.2f}")
    print(f"best_up_thr = {best['up_thr']:.2f}")
    print(f"Test accuracy = {test_metrics['accuracy']:.4f}")
    print(f"Test macro-F1 = {test_metrics['macro_f1']:.4f}")
    print(f"Test balanced_accuracy = {test_metrics['balanced_accuracy']:.4f}")
    print(f"Output dir: {outdir}")


if __name__ == "__main__":
    main()
