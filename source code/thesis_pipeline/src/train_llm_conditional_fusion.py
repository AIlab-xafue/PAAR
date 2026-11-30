from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from common import build_metrics, ensure_dir, load_dataset, save_json, save_report


PROB_COLS = ["p_down", "p_neutral", "p_up"]
KEY_COLS = ["stock_id", "trade_date"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--price_pred_dir", type=str, required=True)
    parser.add_argument("--llm_run_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    return parser.parse_args()


def load_pred_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df[KEY_COLS + ["label_true"] + PROB_COLS].copy()


def load_llm_cache(run_dir: Path) -> pd.DataFrame:
    cache_path = run_dir / "llm_cache.jsonl"
    if not cache_path.exists():
        raise FileNotFoundError(f"LLM cache not found: {cache_path}")
    df = pd.read_json(cache_path, lines=True)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    for col in ["confidence", "p_down", "p_neutral", "p_up"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def is_routine_event(event_type: str) -> bool:
    s = str(event_type or "").strip().lower()
    if not s:
        return False
    routine_tokens = [
        "routine",
        "neutral",
        "dividend",
        "bond_repayment",
        "bond_redemption",
        "equity_incentive_unlock",
        "governance",
        "shareholder_meeting",
    ]
    return any(token in s for token in routine_tokens)


def prepare_split(raw_df: pd.DataFrame, price_pred: pd.DataFrame, llm_cache: pd.DataFrame) -> pd.DataFrame:
    base = raw_df[["stock_id", "trade_date", "label_id", "has_text"]].copy()
    base = base.merge(price_pred.rename(columns={c: f"{c}_price" for c in PROB_COLS}), on=KEY_COLS, how="inner")
    llm_cols = KEY_COLS + ["label_llm", "confidence", "event_type"] + PROB_COLS
    llm_part = llm_cache[llm_cols].copy().rename(columns={c: f"{c}_llm" for c in PROB_COLS})
    base = base.merge(llm_part, on=KEY_COLS, how="left")
    for col in [f"{c}_llm" for c in PROB_COLS]:
        base[col] = pd.to_numeric(base[col], errors="coerce").fillna(1.0 / 3.0)
    base["confidence"] = pd.to_numeric(base["confidence"], errors="coerce").fillna(0.0)
    base["label_llm"] = base["label_llm"].fillna("")
    base["event_type"] = base["event_type"].fillna("")
    base["routine_flag"] = base["event_type"].apply(is_routine_event).astype(int)
    base["llm_dir_prob"] = base[[f"{c}_llm" for c in ["p_down", "p_up"]]].max(axis=1)
    return base


def conditional_fusion(df: pd.DataFrame, alpha: float, conf_thr: float, dir_thr: float, require_nonroutine: bool) -> tuple[np.ndarray, np.ndarray]:
    price_probs = df[[f"{c}_price" for c in PROB_COLS]].to_numpy(dtype=np.float64)
    llm_probs = df[[f"{c}_llm" for c in PROB_COLS]].to_numpy(dtype=np.float64)
    llm_label = df["label_llm"].astype(str).str.lower()
    gate = df["has_text"].eq(1) & llm_label.isin(["down", "up"]) & df["confidence"].ge(conf_thr) & df["llm_dir_prob"].ge(dir_thr)
    if require_nonroutine:
        gate = gate & df["routine_flag"].eq(0)
    out = price_probs.copy()
    gate_mask = gate.to_numpy(dtype=bool)
    out[gate_mask] = (1.0 - alpha) * price_probs[gate_mask] + alpha * llm_probs[gate_mask]
    out = out / out.sum(axis=1, keepdims=True)
    return out, gate_mask


def save_predictions(df: pd.DataFrame, probs: np.ndarray, out_path: Path) -> None:
    pred = probs.argmax(axis=1)
    out = pd.DataFrame(
        {
            "stock_id": df["stock_id"].values,
            "trade_date": pd.to_datetime(df["trade_date"]).dt.strftime("%Y-%m-%d").values,
            "label_true": df["label_id"].values,
            "label_pred": pred,
            "p_down": probs[:, 0],
            "p_neutral": probs[:, 1],
            "p_up": probs[:, 2],
        }
    )
    out.to_csv(out_path, index=False, encoding="utf-8-sig")


def main() -> None:
    args = parse_args()
    outdir = ensure_dir(args.output_dir)

    raw_df = load_dataset(args.data_path)
    price_val = load_pred_csv(Path(args.price_pred_dir) / "val_predictions.csv")
    price_test = load_pred_csv(Path(args.price_pred_dir) / "test_predictions.csv")
    llm_cache = load_llm_cache(Path(args.llm_run_dir))
    llm_val = llm_cache[llm_cache["split"] == "val"].copy()
    llm_test = llm_cache[llm_cache["split"] == "test"].copy()

    val_df = prepare_split(raw_df, price_val, llm_val)
    test_df = prepare_split(raw_df, price_test, llm_test)

    alpha_grid = [0.25, 0.5, 0.75, 1.0]
    conf_grid = [0.75, 0.85, 0.90, 0.95]
    dir_grid = [0.55, 0.60, 0.65, 0.70]
    routine_grid = [False, True]

    rows: List[Dict[str, object]] = []
    best = None
    for alpha in alpha_grid:
        for conf_thr in conf_grid:
            for dir_thr in dir_grid:
                for require_nonroutine in routine_grid:
                    val_probs, val_gate = conditional_fusion(val_df, alpha, conf_thr, dir_thr, require_nonroutine)
                    val_pred = val_probs.argmax(axis=1)
                    val_metrics = build_metrics(val_df["label_id"].to_numpy(dtype=np.int64), val_pred)
                    row = {
                        "alpha": alpha,
                        "conf_thr": conf_thr,
                        "dir_thr": dir_thr,
                        "require_nonroutine": int(require_nonroutine),
                        "gate_count_val": int(val_gate.sum()),
                        "val_accuracy": val_metrics["accuracy"],
                        "val_macro_f1": val_metrics["macro_f1"],
                        "val_balanced_accuracy": val_metrics["balanced_accuracy"],
                    }
                    rows.append(row)
                    key = (val_metrics["macro_f1"], val_metrics["balanced_accuracy"], val_metrics["accuracy"])
                    if best is None or key > best["key"]:
                        best = {
                            "key": key,
                            "alpha": alpha,
                            "conf_thr": conf_thr,
                            "dir_thr": dir_thr,
                            "require_nonroutine": require_nonroutine,
                            "val_metrics": val_metrics,
                        }

    if best is None:
        raise RuntimeError("No valid conditional fusion settings found.")

    val_probs, val_gate = conditional_fusion(val_df, best["alpha"], best["conf_thr"], best["dir_thr"], best["require_nonroutine"])
    test_probs, test_gate = conditional_fusion(test_df, best["alpha"], best["conf_thr"], best["dir_thr"], best["require_nonroutine"])
    val_metrics = build_metrics(val_df["label_id"].to_numpy(dtype=np.int64), val_probs.argmax(axis=1))
    test_metrics = build_metrics(test_df["label_id"].to_numpy(dtype=np.int64), test_probs.argmax(axis=1))

    pd.DataFrame(rows).sort_values(["val_macro_f1", "val_balanced_accuracy", "val_accuracy"], ascending=False).to_csv(
        Path(outdir) / "search_results.csv", index=False, encoding="utf-8-sig"
    )
    save_predictions(val_df, val_probs, Path(outdir) / "val_predictions.csv")
    save_predictions(test_df, test_probs, Path(outdir) / "test_predictions.csv")
    save_report(test_metrics, str(Path(outdir) / "classification_report.txt"))

    summary = {
        "model": "LLM_conditional_fusion",
        "price_pred_dir": args.price_pred_dir,
        "llm_run_dir": args.llm_run_dir,
        "best_alpha_on_val": best["alpha"],
        "best_conf_thr_on_val": best["conf_thr"],
        "best_dir_thr_on_val": best["dir_thr"],
        "best_require_nonroutine_on_val": bool(best["require_nonroutine"]),
        "val_gate_count": int(val_gate.sum()),
        "test_gate_count": int(test_gate.sum()),
        "val": {k: v for k, v in val_metrics.items() if k != "classification_report"},
        "test": {k: v for k, v in test_metrics.items() if k != "classification_report"},
    }
    save_json(summary, str(Path(outdir) / "metrics.json"))

    lines = [
        "# LLM Conditional Fusion",
        "",
        f"- price_pred_dir: `{args.price_pred_dir}`",
        f"- llm_run_dir: `{args.llm_run_dir}`",
        f"- best alpha: `{best['alpha']}`",
        f"- best confidence threshold: `{best['conf_thr']}`",
        f"- best directional probability threshold: `{best['dir_thr']}`",
        f"- require non-routine: `{bool(best['require_nonroutine'])}`",
        f"- val gate count: `{int(val_gate.sum())}`",
        f"- test gate count: `{int(test_gate.sum())}`",
        "",
        f"- test accuracy: `{test_metrics['accuracy']:.4f}`",
        f"- test macro-F1: `{test_metrics['macro_f1']:.4f}`",
        f"- test balanced_accuracy: `{test_metrics['balanced_accuracy']:.4f}`",
    ]
    Path(outdir, "summary.md").write_text("\n".join(lines), encoding="utf-8")

    print("[OK] LLM conditional fusion complete")
    print(f"best alpha on val = {best['alpha']}")
    print(f"best conf_thr on val = {best['conf_thr']}")
    print(f"best dir_thr on val = {best['dir_thr']}")
    print(f"require_nonroutine = {bool(best['require_nonroutine'])}")
    print(f"Test macro-F1: {test_metrics['macro_f1']:.4f}")
    print(f"Output dir: {outdir}")


if __name__ == "__main__":
    main()
