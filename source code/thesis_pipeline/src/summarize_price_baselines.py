from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


RUNS = [
    ("B1", "LogReg", "b1"),
    ("B2", "MLP", "b2_mlp"),
    ("B3", "LSTM", "b3_lstm"),
    ("B4", "GRU", "b4_gru"),
    ("B5", "TCN", "b5_tcn"),
    ("B6", "Transformer", "b6_transformer"),
    ("B7", "LSTM-Attn", "b7_lstm_attn"),
    ("B8", "Price-Ensemble", "b8_price_ensemble_b3_b4_b7"),
    ("B13", "GRU-Attn", "b13_gru_attn"),
    ("B14", "B8-ThreshTune", "b14_price_ensemble_b8_threshold_tuned"),
]


def load_metrics(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_root", type=str, required=True)
    parser.add_argument("--output_csv", type=str, required=True)
    parser.add_argument("--output_md", type=str, required=True)
    args = parser.parse_args()

    result_root = Path(args.result_root)
    rows = []
    for code, name, dirname in RUNS:
        metrics_path = result_root / dirname / "metrics.json"
        if not metrics_path.exists():
            rows.append({"baseline_code": code, "baseline_name": name, "run_dir": dirname, "status": "missing"})
            continue

        metrics = load_metrics(metrics_path)
        rows.append(
            {
                "baseline_code": code,
                "baseline_name": name,
                "run_dir": dirname,
                "status": "ok",
                "model": metrics.get("model", dirname),
                "best_epoch": metrics.get("best_epoch", ""),
                "val_accuracy": metrics.get("val", {}).get("accuracy", ""),
                "val_macro_f1": metrics.get("val", {}).get("macro_f1", ""),
                "val_balanced_accuracy": metrics.get("val", {}).get("balanced_accuracy", ""),
                "test_accuracy": metrics.get("test", {}).get("accuracy", ""),
                "test_macro_f1": metrics.get("test", {}).get("macro_f1", ""),
                "test_balanced_accuracy": metrics.get("test", {}).get("balanced_accuracy", ""),
                "train_seconds": metrics.get("train_seconds", ""),
            }
        )

    df = pd.DataFrame(rows)
    sort_cols = ["test_macro_f1", "test_balanced_accuracy", "test_accuracy"]
    available = [c for c in sort_cols if c in df.columns]
    df_ranked = df.copy()
    if available:
        df_ranked = df_ranked.sort_values(available, ascending=False, na_position="last")
    df_ranked.to_csv(args.output_csv, index=False, encoding="utf-8-sig")

    md_lines = [
        "# Price Baseline Summary",
        "",
        "| Baseline | Directory | Test Accuracy | Test Macro-F1 | Test Balanced Acc | Val Macro-F1 | Best Epoch | Status |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for _, row in df_ranked.iterrows():
        if row["status"] != "ok":
            md_lines.append(f"| {row['baseline_code']}-{row['baseline_name']} | `{row['run_dir']}` |  |  |  |  |  | missing |")
            continue
        md_lines.append(
            "| "
            f"{row['baseline_code']}-{row['baseline_name']} | `{row['run_dir']}` | "
            f"{float(row['test_accuracy']):.4f} | {float(row['test_macro_f1']):.4f} | "
            f"{float(row['test_balanced_accuracy']):.4f} | {float(row['val_macro_f1']):.4f} | "
            f"{row['best_epoch']} | ok |"
        )
    Path(args.output_md).write_text("\n".join(md_lines), encoding="utf-8")

    print("[OK] price baseline summary updated")
    print(f"CSV: {args.output_csv}")
    print(f"MD : {args.output_md}")


if __name__ == "__main__":
    main()
