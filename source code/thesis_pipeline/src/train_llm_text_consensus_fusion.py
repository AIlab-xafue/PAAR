from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from common import build_metrics, ensure_dir, save_json, save_report


PROB_COLS = ["p_down", "p_neutral", "p_up"]
KEY_COLS = ["stock_id", "trade_date"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_pred_dir", type=str, required=True)
    parser.add_argument("--llm_run_dir", type=str, required=True)
    parser.add_argument("--tfidf_pred_dir", type=str, default="")
    parser.add_argument("--headtail_pred_dir", type=str, default="")
    parser.add_argument("--evidence_pred_dir", type=str, default="")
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
    for col in ["confidence", "materiality", "p_down", "p_neutral", "p_up"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["action"] = df["action"].fillna("keep").astype(str).str.lower()
    df["label_llm"] = df["label_llm"].fillna("").astype(str).str.lower()
    df["routine_flag"] = df["routine_flag"].astype("boolean").fillna(False).astype(bool)
    return df


def load_text_pred(path: Path, kind: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    if kind == "tfidf":
        out = df[KEY_COLS + ["label_pred", "p_down", "p_neutral", "p_up"]].copy()
        out = out.rename(
            columns={
                "label_pred": "text_pred",
                "p_down": "text_p_down",
                "p_neutral": "text_p_neutral",
                "p_up": "text_p_up",
            }
        )
        return out
    if kind == "headtail":
        out = df[KEY_COLS + ["pred_label_id", "prob_down", "prob_neutral", "prob_up"]].copy()
        out = out.rename(
            columns={
                "pred_label_id": "text_pred",
                "prob_down": "text_p_down",
                "prob_neutral": "text_p_neutral",
                "prob_up": "text_p_up",
            }
        )
        return out
    if kind == "evidence":
        out = df[KEY_COLS + ["label_pred", "p_down", "p_neutral", "p_up"]].copy()
        out = out.rename(
            columns={
                "label_pred": "text_pred",
                "p_down": "text_p_down",
                "p_neutral": "text_p_neutral",
                "p_up": "text_p_up",
            }
        )
        return out
    raise ValueError(f"Unknown text pred kind: {kind}")


def prepare_split(
    base_pred: pd.DataFrame,
    llm_cache: pd.DataFrame,
    tfidf_pred: pd.DataFrame | None,
    headtail_pred: pd.DataFrame | None,
    evidence_pred: pd.DataFrame | None,
) -> pd.DataFrame:
    base = base_pred.copy()
    base["base_pred"] = base[PROB_COLS].to_numpy(dtype=np.float64).argmax(axis=1)

    llm_part = llm_cache[
        KEY_COLS + ["action", "label_llm", "confidence", "materiality", "routine_flag"] + PROB_COLS
    ].copy()
    llm_part = llm_part.rename(columns={c: f"{c}_llm" for c in PROB_COLS})
    out = base.merge(llm_part, on=KEY_COLS, how="left")
    for col in [f"{c}_llm" for c in PROB_COLS]:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(1.0 / 3.0)
    out["action"] = out["action"].fillna("keep").astype(str).str.lower()
    out["label_llm"] = out["label_llm"].fillna("").astype(str).str.lower()
    out["confidence"] = pd.to_numeric(out["confidence"], errors="coerce").fillna(0.0)
    out["materiality"] = pd.to_numeric(out["materiality"], errors="coerce").fillna(0.0)
    out["routine_flag"] = out["routine_flag"].astype("boolean").fillna(False).astype(bool)
    out["has_llm"] = out["action"].isin(["keep", "override"]).astype(int)

    pred_specs = [
        ("tfidf", tfidf_pred),
        ("headtail", headtail_pred),
        ("evidence", evidence_pred),
    ]
    for name, pred_df in pred_specs:
        pred_col = f"{name}_pred"
        conf_col = f"{name}_conf"
        agree_col = f"{name}_agree_llm"
        if pred_df is None:
            out[pred_col] = -1
            out[conf_col] = 0.0
            out[agree_col] = False
            continue
        renamed = pred_df.rename(
            columns={
                "text_pred": pred_col,
                "text_p_down": f"{name}_p_down",
                "text_p_neutral": f"{name}_p_neutral",
                "text_p_up": f"{name}_p_up",
            }
        )
        out = out.merge(renamed, on=KEY_COLS, how="left")
        out[pred_col] = pd.to_numeric(out[pred_col], errors="coerce").fillna(-1).astype(int)
        probs = out[[f"{name}_p_down", f"{name}_p_neutral", f"{name}_p_up"]].apply(
            pd.to_numeric, errors="coerce"
        ).fillna(1.0 / 3.0)
        out[conf_col] = probs.max(axis=1).astype(float)
        llm_pred = out[[f"{c}_llm" for c in PROB_COLS]].to_numpy(dtype=np.float64).argmax(axis=1)
        out[agree_col] = out[pred_col].eq(llm_pred)

    out["tfidf_or_headtail_agree"] = out["tfidf_agree_llm"] | out["headtail_agree_llm"]
    out["tfidf_and_headtail_agree"] = out["tfidf_agree_llm"] & out["headtail_agree_llm"]
    return out


def support_mask(df: pd.DataFrame, support_source: str, text_conf_thr: float) -> pd.Series:
    if support_source == "none":
        return pd.Series(True, index=df.index)
    if support_source == "tfidf":
        return df["tfidf_agree_llm"] & df["tfidf_conf"].ge(text_conf_thr)
    if support_source == "headtail":
        return df["headtail_agree_llm"] & df["headtail_conf"].ge(text_conf_thr)
    if support_source == "evidence":
        return df["evidence_agree_llm"] & df["evidence_conf"].ge(text_conf_thr)
    if support_source == "tfidf_or_headtail":
        return (
            (df["tfidf_agree_llm"] & df["tfidf_conf"].ge(text_conf_thr))
            | (df["headtail_agree_llm"] & df["headtail_conf"].ge(text_conf_thr))
        )
    if support_source == "tfidf_and_headtail":
        return (
            df["tfidf_agree_llm"]
            & df["headtail_agree_llm"]
            & df["tfidf_conf"].ge(text_conf_thr)
            & df["headtail_conf"].ge(text_conf_thr)
        )
    raise ValueError(f"Unknown support_source: {support_source}")


def apply_consensus_refiner(
    df: pd.DataFrame,
    alpha: float,
    conf_thr: float,
    materiality_thr: float,
    base_conf_max: float,
    support_source: str,
    text_conf_thr: float,
    require_nonroutine: bool,
) -> tuple[np.ndarray, np.ndarray]:
    base_probs = df[PROB_COLS].to_numpy(dtype=np.float64)
    llm_probs = df[[f"{c}_llm" for c in PROB_COLS]].to_numpy(dtype=np.float64)
    base_conf = base_probs.max(axis=1)
    gate = (
        df["has_llm"].eq(1)
        & df["action"].eq("override")
        & df["confidence"].ge(conf_thr)
        & df["materiality"].ge(materiality_thr)
        & pd.Series(base_conf, index=df.index).le(base_conf_max)
        & support_mask(df, support_source, text_conf_thr)
    )
    if require_nonroutine:
        gate = gate & (~df["routine_flag"])
    gate_mask = gate.to_numpy(dtype=bool)
    out = base_probs.copy()
    out[gate_mask] = (1.0 - alpha) * base_probs[gate_mask] + alpha * llm_probs[gate_mask]
    out = out / out.sum(axis=1, keepdims=True)
    return out, gate_mask


def save_predictions(df: pd.DataFrame, probs: np.ndarray, out_path: Path) -> None:
    pred = probs.argmax(axis=1)
    out = pd.DataFrame(
        {
            "stock_id": df["stock_id"].values,
            "trade_date": pd.to_datetime(df["trade_date"]).dt.strftime("%Y-%m-%d").values,
            "label_true": df["label_true"].values,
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

    base_val = load_pred_csv(Path(args.base_pred_dir) / "val_predictions.csv")
    base_test = load_pred_csv(Path(args.base_pred_dir) / "test_predictions.csv")
    llm_cache = load_llm_cache(Path(args.llm_run_dir))
    llm_val = llm_cache[llm_cache["split"] == "val"].copy()
    llm_test = llm_cache[llm_cache["split"] == "test"].copy()

    tfidf_val = tfidf_test = None
    headtail_val = headtail_test = None
    evidence_val = evidence_test = None
    if args.tfidf_pred_dir:
        tfidf_val = load_text_pred(Path(args.tfidf_pred_dir) / "val_predictions.csv", "tfidf")
        tfidf_test = load_text_pred(Path(args.tfidf_pred_dir) / "test_predictions.csv", "tfidf")
    if args.headtail_pred_dir:
        headtail_val = load_text_pred(Path(args.headtail_pred_dir) / "val_predictions.csv", "headtail")
        headtail_test = load_text_pred(Path(args.headtail_pred_dir) / "test_predictions.csv", "headtail")
    if args.evidence_pred_dir:
        evidence_val = load_text_pred(Path(args.evidence_pred_dir) / "val_predictions.csv", "evidence")
        evidence_test = load_text_pred(Path(args.evidence_pred_dir) / "test_predictions.csv", "evidence")

    val_df = prepare_split(base_val, llm_val, tfidf_val, headtail_val, evidence_val)
    test_df = prepare_split(base_test, llm_test, tfidf_test, headtail_test, evidence_test)
    y_val = val_df["label_true"].to_numpy(dtype=np.int64)
    y_test = test_df["label_true"].to_numpy(dtype=np.int64)

    alpha_grid = [0.15, 0.20, 0.25, 0.30, 0.35]
    conf_grid = [0.70, 0.75, 0.80, 0.85]
    materiality_grid = [0.45, 0.55, 0.65]
    base_conf_max_grid = [0.40, 0.45, 0.50]
    support_source_grid = ["none", "tfidf", "headtail", "evidence", "tfidf_or_headtail", "tfidf_and_headtail"]
    text_conf_thr_grid = [0.34, 0.40, 0.45]
    require_nonroutine_grid = [False, True]

    rows: List[Dict[str, object]] = []
    best = None
    for alpha in alpha_grid:
        for conf_thr in conf_grid:
            for materiality_thr in materiality_grid:
                for base_conf_max in base_conf_max_grid:
                    for support_source in support_source_grid:
                        for text_conf_thr in text_conf_thr_grid:
                            for require_nonroutine in require_nonroutine_grid:
                                val_probs, val_gate = apply_consensus_refiner(
                                    val_df,
                                    alpha=alpha,
                                    conf_thr=conf_thr,
                                    materiality_thr=materiality_thr,
                                    base_conf_max=base_conf_max,
                                    support_source=support_source,
                                    text_conf_thr=text_conf_thr,
                                    require_nonroutine=require_nonroutine,
                                )
                                val_pred = val_probs.argmax(axis=1)
                                val_metrics = build_metrics(y_val, val_pred)
                                row = {
                                    "alpha": alpha,
                                    "conf_thr": conf_thr,
                                    "materiality_thr": materiality_thr,
                                    "base_conf_max": base_conf_max,
                                    "support_source": support_source,
                                    "text_conf_thr": text_conf_thr,
                                    "require_nonroutine": int(require_nonroutine),
                                    "gate_count_val": int(val_gate.sum()),
                                    "val_accuracy": val_metrics["accuracy"],
                                    "val_macro_f1": val_metrics["macro_f1"],
                                    "val_balanced_accuracy": val_metrics["balanced_accuracy"],
                                }
                                rows.append(row)
                                key = (
                                    val_metrics["macro_f1"],
                                    val_metrics["balanced_accuracy"],
                                    val_metrics["accuracy"],
                                )
                                if best is None or key > best["key"]:
                                    best = {
                                        "key": key,
                                        "alpha": alpha,
                                        "conf_thr": conf_thr,
                                        "materiality_thr": materiality_thr,
                                        "base_conf_max": base_conf_max,
                                        "support_source": support_source,
                                        "text_conf_thr": text_conf_thr,
                                        "require_nonroutine": require_nonroutine,
                                    }

    if best is None:
        raise RuntimeError("No best consensus config found")

    best_args = {
        "alpha": best["alpha"],
        "conf_thr": best["conf_thr"],
        "materiality_thr": best["materiality_thr"],
        "base_conf_max": best["base_conf_max"],
        "support_source": best["support_source"],
        "text_conf_thr": best["text_conf_thr"],
        "require_nonroutine": best["require_nonroutine"],
    }
    val_probs, val_gate = apply_consensus_refiner(val_df, **best_args)
    test_probs, test_gate = apply_consensus_refiner(test_df, **best_args)
    val_pred = val_probs.argmax(axis=1)
    test_pred = test_probs.argmax(axis=1)
    val_metrics = build_metrics(y_val, val_pred)
    test_metrics = build_metrics(y_test, test_pred)

    save_predictions(val_df, val_probs, Path(outdir) / "val_predictions.csv")
    save_predictions(test_df, test_probs, Path(outdir) / "test_predictions.csv")
    save_report(val_metrics, str(Path(outdir) / "classification_report_val.txt"))
    save_report(test_metrics, str(Path(outdir) / "classification_report_test.txt"))
    save_report(test_metrics, str(Path(outdir) / "classification_report.txt"))

    pd.DataFrame(rows).sort_values(
        ["val_macro_f1", "val_balanced_accuracy", "val_accuracy"], ascending=False
    ).to_csv(Path(outdir) / "consensus_search.csv", index=False, encoding="utf-8-sig")

    summary = {
        "model": "llm_text_consensus_refiner",
        "base_pred_dir": args.base_pred_dir,
        "llm_run_dir": args.llm_run_dir,
        "text_pred_dirs": {
            "tfidf": args.tfidf_pred_dir,
            "headtail": args.headtail_pred_dir,
            "evidence": args.evidence_pred_dir,
        },
        "best_params": {
            "alpha": best["alpha"],
            "conf_thr": best["conf_thr"],
            "materiality_thr": best["materiality_thr"],
            "base_conf_max": best["base_conf_max"],
            "support_source": best["support_source"],
            "text_conf_thr": best["text_conf_thr"],
            "require_nonroutine": best["require_nonroutine"],
            "val_gate_count": int(val_gate.sum()),
            "test_gate_count": int(test_gate.sum()),
        },
        "val": {k: v for k, v in val_metrics.items() if k != "classification_report"},
        "test": {k: v for k, v in test_metrics.items() if k != "classification_report"},
    }
    save_json(summary, str(Path(outdir) / "metrics.json"))

    lines = [
        "# LLM Text Consensus Fusion",
        "",
        f"- base_pred_dir: `{args.base_pred_dir}`",
        f"- llm_run_dir: `{args.llm_run_dir}`",
        f"- best alpha: `{best['alpha']}`",
        f"- best confidence threshold: `{best['conf_thr']}`",
        f"- best materiality threshold: `{best['materiality_thr']}`",
        f"- best base confidence max: `{best['base_conf_max']}`",
        f"- best support source: `{best['support_source']}`",
        f"- best text confidence threshold: `{best['text_conf_thr']}`",
        f"- require non-routine: `{best['require_nonroutine']}`",
        f"- val gate count: `{int(val_gate.sum())}`",
        f"- test gate count: `{int(test_gate.sum())}`",
        "",
        f"- test accuracy: `{test_metrics['accuracy']:.4f}`",
        f"- test macro-F1: `{test_metrics['macro_f1']:.4f}`",
        f"- test balanced_accuracy: `{test_metrics['balanced_accuracy']:.4f}`",
    ]
    Path(outdir, "summary.md").write_text("\n".join(lines), encoding="utf-8")

    print("[OK] LLM text consensus fusion complete")
    print(f"best support_source on val = {best['support_source']}")
    print(f"Test macro-F1: {test_metrics['macro_f1']:.4f}")
    print(f"Output dir: {outdir}")


if __name__ == "__main__":
    main()
