from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from common import build_metrics, ensure_dir, save_json, save_report


PROB_COLS = ["p_down", "p_neutral", "p_up"]
KEY_COLS = ["stock_id", "trade_date"]
CORE_DIRECTIONAL_EVENTS = {
    "earnings",
    "forecast",
    "insider_trade",
    "litigation_penalty",
    "contract",
    "restructuring",
    "buyback",
    "repurchase",
    "major_contract",
}
CORE_PLUS_APPROVAL_EVENTS = CORE_DIRECTIONAL_EVENTS | {"regulatory_approval"}
CORE_PLUS_FINANCING_EVENTS = CORE_DIRECTIONAL_EVENTS | {"financing"}
CORE_PLUS_APPROVAL_FINANCING_EVENTS = CORE_DIRECTIONAL_EVENTS | {"regulatory_approval", "financing"}
EXCLUDE_REG_APPROVAL_EVENTS = {
    "earnings",
    "forecast",
    "insider_trade",
    "litigation_penalty",
    "contract",
    "restructuring",
    "buyback",
    "repurchase",
    "major_contract",
    "financing",
    "debt_repayment",
    "investment",
    "other_material",
}
HIGH_IMPACT_EVENT_SET = {
    "earnings",
    "forecast",
    "insider_trade",
    "litigation_penalty",
    "debt_repayment",
    "investment",
    "other_material",
}
HIGH_IMPACT_PLUS_FINANCING_EVENT_SET = HIGH_IMPACT_EVENT_SET | {"financing"}
NO_REG_OR_DIVIDEND_EVENT_SET = EXCLUDE_REG_APPROVAL_EVENTS - {"dividend"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_pred_dir", type=str, required=True)
    parser.add_argument("--llm_run_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--fusion_modes", type=str, default="")
    parser.add_argument("--alphas", type=str, default="")
    parser.add_argument("--conf_thresholds", type=str, default="")
    parser.add_argument("--materiality_thresholds", type=str, default="")
    parser.add_argument("--base_conf_maxes", type=str, default="")
    parser.add_argument("--require_nonroutine_options", type=str, default="")
    parser.add_argument("--only_base_neutral_options", type=str, default="")
    parser.add_argument("--only_label_directional_options", type=str, default="")
    parser.add_argument("--only_label_differs_options", type=str, default="")
    parser.add_argument("--event_modes", type=str, default="")
    return parser.parse_args()


def parse_str_list(raw: str, default: List[str]) -> List[str]:
    if not raw.strip():
        return default
    return [token.strip() for token in raw.split(",") if token.strip()]


def parse_float_list(raw: str, default: List[float]) -> List[float]:
    if not raw.strip():
        return default
    return [float(token.strip()) for token in raw.split(",") if token.strip()]


def parse_bool_token(token: str) -> bool:
    value = token.strip().lower()
    if value in {"1", "true", "t", "yes", "y"}:
        return True
    if value in {"0", "false", "f", "no", "n"}:
        return False
    raise ValueError(f"Invalid boolean token: {token}")


def parse_bool_list(raw: str, default: List[bool]) -> List[bool]:
    if not raw.strip():
        return default
    return [parse_bool_token(token) for token in raw.split(",") if token.strip()]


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


def prepare_split(base_pred: pd.DataFrame, llm_cache: pd.DataFrame) -> pd.DataFrame:
    base = base_pred.copy()
    base["base_pred"] = base[PROB_COLS].to_numpy(dtype=np.float64).argmax(axis=1)
    rename_map = {c: f"{c}_llm" for c in PROB_COLS}
    llm_cols = KEY_COLS + ["action", "label_llm", "confidence", "materiality", "routine_flag", "event_type"] + PROB_COLS
    llm_part = llm_cache[llm_cols].copy().rename(columns=rename_map)
    out = base.merge(llm_part, on=KEY_COLS, how="left")
    for col in [f"{c}_llm" for c in PROB_COLS]:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(1.0 / 3.0)
    out["action"] = out["action"].fillna("keep").astype(str).str.lower()
    out["label_llm"] = out["label_llm"].fillna("").astype(str).str.lower()
    out["confidence"] = pd.to_numeric(out["confidence"], errors="coerce").fillna(0.0)
    out["materiality"] = pd.to_numeric(out["materiality"], errors="coerce").fillna(0.0)
    out["routine_flag"] = out["routine_flag"].astype("boolean").fillna(False).astype(bool)
    out["has_llm"] = out["action"].isin(["keep", "override"]).astype(int)
    out["event_type"] = out["event_type"].fillna("").astype(str).str.lower()
    return out


def event_type_allowed(event_type: str, mode: str) -> bool:
    event_type = str(event_type or "").strip().lower()
    if mode == "all":
        return True
    if mode == "core_directional":
        return event_type in CORE_DIRECTIONAL_EVENTS
    if mode == "core_plus_approval":
        return event_type in CORE_PLUS_APPROVAL_EVENTS
    if mode == "core_plus_financing":
        return event_type in CORE_PLUS_FINANCING_EVENTS
    if mode == "core_plus_approval_financing":
        return event_type in CORE_PLUS_APPROVAL_FINANCING_EVENTS
    if mode == "exclude_financing":
        return event_type != "financing"
    if mode == "exclude_regulatory_approval":
        return event_type in EXCLUDE_REG_APPROVAL_EVENTS
    if mode == "exclude_regulatory_approval_dividend":
        return event_type in NO_REG_OR_DIVIDEND_EVENT_SET
    if mode == "high_impact_only":
        return event_type in HIGH_IMPACT_EVENT_SET
    if mode == "high_impact_plus_financing":
        return event_type in HIGH_IMPACT_PLUS_FINANCING_EVENT_SET
    raise ValueError(f"Unknown event mode: {mode}")


def apply_refiner(
    df: pd.DataFrame,
    fusion_mode: str,
    alpha: float,
    conf_thr: float,
    materiality_thr: float,
    base_conf_max: float,
    require_nonroutine: bool,
    only_base_neutral: bool,
    only_label_directional: bool,
    only_label_differs: bool,
    event_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    base_probs = df[PROB_COLS].to_numpy(dtype=np.float64)
    llm_probs = df[[f"{c}_llm" for c in PROB_COLS]].to_numpy(dtype=np.float64)
    llm_pred = llm_probs.argmax(axis=1)
    base_conf = base_probs.max(axis=1)
    gate = (
        df["has_llm"].eq(1)
        & df["action"].eq("override")
        & df["confidence"].ge(conf_thr)
        & df["materiality"].ge(materiality_thr)
        & pd.Series(base_conf, index=df.index).le(base_conf_max)
    )
    if require_nonroutine:
        gate = gate & (~df["routine_flag"])
    if only_base_neutral:
        gate = gate & df["base_pred"].eq(1)
    if only_label_directional:
        gate = gate & df["label_llm"].isin(["down", "up"])
    if only_label_differs:
        gate = gate & pd.Series(llm_pred, index=df.index).ne(df["base_pred"])
    gate = gate & df["event_type"].apply(lambda x: event_type_allowed(x, event_mode))
    gate_mask = gate.to_numpy(dtype=bool)
    out = base_probs.copy()
    if fusion_mode == "hard_override":
        out[gate_mask] = llm_probs[gate_mask]
    else:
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

    val_df = prepare_split(base_val, llm_val)
    test_df = prepare_split(base_test, llm_test)

    default_fusion_mode_grid = ["blend", "hard_override"]
    default_alpha_grid = [0.25, 0.5, 0.75, 1.0]
    default_conf_grid = [0.75, 0.85, 0.90, 0.95]
    default_materiality_grid = [0.55, 0.65, 0.75, 0.85]
    default_base_conf_max_grid = [0.45, 0.50, 0.55, 0.60, 1.01]
    default_require_nonroutine_grid = [False, True]
    default_only_base_neutral_grid = [False, True]
    default_only_label_directional_grid = [False, True]
    default_only_label_differs_grid = [False, True]
    default_event_mode_grid = [
        "all",
        "exclude_financing",
        "exclude_regulatory_approval",
        "exclude_regulatory_approval_dividend",
        "core_directional",
        "core_plus_approval",
        "core_plus_financing",
        "core_plus_approval_financing",
        "high_impact_only",
        "high_impact_plus_financing",
    ]
    fusion_mode_grid = parse_str_list(args.fusion_modes, default_fusion_mode_grid)
    alpha_grid = parse_float_list(args.alphas, default_alpha_grid)
    conf_grid = parse_float_list(args.conf_thresholds, default_conf_grid)
    materiality_grid = parse_float_list(args.materiality_thresholds, default_materiality_grid)
    base_conf_max_grid = parse_float_list(args.base_conf_maxes, default_base_conf_max_grid)
    require_nonroutine_grid = parse_bool_list(args.require_nonroutine_options, default_require_nonroutine_grid)
    only_base_neutral_grid = parse_bool_list(args.only_base_neutral_options, default_only_base_neutral_grid)
    only_label_directional_grid = parse_bool_list(
        args.only_label_directional_options,
        default_only_label_directional_grid,
    )
    only_label_differs_grid = parse_bool_list(args.only_label_differs_options, default_only_label_differs_grid)
    event_mode_grid = parse_str_list(args.event_modes, default_event_mode_grid)

    rows: List[Dict[str, object]] = []
    best = None
    y_val = val_df["label_true"].to_numpy(dtype=np.int64)
    y_test = test_df["label_true"].to_numpy(dtype=np.int64)

    for fusion_mode in fusion_mode_grid:
        for alpha in alpha_grid:
            for conf_thr in conf_grid:
                for materiality_thr in materiality_grid:
                    for base_conf_max in base_conf_max_grid:
                        for require_nonroutine in require_nonroutine_grid:
                            for only_base_neutral in only_base_neutral_grid:
                                for only_label_directional in only_label_directional_grid:
                                    for only_label_differs in only_label_differs_grid:
                                        for event_mode in event_mode_grid:
                                            val_probs, val_gate = apply_refiner(
                                                val_df,
                                                fusion_mode=fusion_mode,
                                                alpha=alpha,
                                                conf_thr=conf_thr,
                                                materiality_thr=materiality_thr,
                                                base_conf_max=base_conf_max,
                                                require_nonroutine=require_nonroutine,
                                                only_base_neutral=only_base_neutral,
                                                only_label_directional=only_label_directional,
                                                only_label_differs=only_label_differs,
                                                event_mode=event_mode,
                                            )
                                            val_pred = val_probs.argmax(axis=1)
                                            val_metrics = build_metrics(y_val, val_pred)
                                            row = {
                                                "fusion_mode": fusion_mode,
                                                "alpha": alpha,
                                                "conf_thr": conf_thr,
                                                "materiality_thr": materiality_thr,
                                                "base_conf_max": base_conf_max,
                                                "require_nonroutine": int(require_nonroutine),
                                                "only_base_neutral": int(only_base_neutral),
                                                "only_label_directional": int(only_label_directional),
                                                "only_label_differs": int(only_label_differs),
                                                "event_mode": event_mode,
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
                                                    "fusion_mode": fusion_mode,
                                                    "alpha": alpha,
                                                    "conf_thr": conf_thr,
                                                    "materiality_thr": materiality_thr,
                                                    "base_conf_max": base_conf_max,
                                                    "require_nonroutine": require_nonroutine,
                                                    "only_base_neutral": only_base_neutral,
                                                    "only_label_directional": only_label_directional,
                                                    "only_label_differs": only_label_differs,
                                                    "event_mode": event_mode,
                                                }

    if best is None:
        raise RuntimeError("No valid refiner settings found.")

    val_probs, val_gate = apply_refiner(
        val_df,
        fusion_mode=best["fusion_mode"],
        alpha=best["alpha"],
        conf_thr=best["conf_thr"],
        materiality_thr=best["materiality_thr"],
        base_conf_max=best["base_conf_max"],
        require_nonroutine=best["require_nonroutine"],
        only_base_neutral=best["only_base_neutral"],
        only_label_directional=best["only_label_directional"],
        only_label_differs=best["only_label_differs"],
        event_mode=best["event_mode"],
    )
    test_probs, test_gate = apply_refiner(
        test_df,
        fusion_mode=best["fusion_mode"],
        alpha=best["alpha"],
        conf_thr=best["conf_thr"],
        materiality_thr=best["materiality_thr"],
        base_conf_max=best["base_conf_max"],
        require_nonroutine=best["require_nonroutine"],
        only_base_neutral=best["only_base_neutral"],
        only_label_directional=best["only_label_directional"],
        only_label_differs=best["only_label_differs"],
        event_mode=best["event_mode"],
    )
    val_metrics = build_metrics(y_val, val_probs.argmax(axis=1))
    test_metrics = build_metrics(y_test, test_probs.argmax(axis=1))

    pd.DataFrame(rows).sort_values(["val_macro_f1", "val_balanced_accuracy", "val_accuracy"], ascending=False).to_csv(
        Path(outdir) / "search_results.csv", index=False, encoding="utf-8-sig"
    )
    save_predictions(val_df, val_probs, Path(outdir) / "val_predictions.csv")
    save_predictions(test_df, test_probs, Path(outdir) / "test_predictions.csv")
    save_report(test_metrics, str(Path(outdir) / "classification_report.txt"))

    summary = {
        "model": "llm_price_refiner_fusion",
        "base_pred_dir": args.base_pred_dir,
        "llm_run_dir": args.llm_run_dir,
        "best_fusion_mode_on_val": best["fusion_mode"],
        "best_alpha_on_val": best["alpha"],
        "best_conf_thr_on_val": best["conf_thr"],
        "best_materiality_thr_on_val": best["materiality_thr"],
        "best_base_conf_max_on_val": best["base_conf_max"],
        "best_require_nonroutine_on_val": bool(best["require_nonroutine"]),
        "best_only_base_neutral_on_val": bool(best["only_base_neutral"]),
        "best_only_label_directional_on_val": bool(best["only_label_directional"]),
        "best_only_label_differs_on_val": bool(best["only_label_differs"]),
        "best_event_mode_on_val": best["event_mode"],
        "val_gate_count": int(val_gate.sum()),
        "test_gate_count": int(test_gate.sum()),
        "val": {k: v for k, v in val_metrics.items() if k != "classification_report"},
        "test": {k: v for k, v in test_metrics.items() if k != "classification_report"},
    }
    save_json(summary, str(Path(outdir) / "metrics.json"))

    lines = [
        "# LLM Price Refiner Fusion",
        "",
        f"- base_pred_dir: `{args.base_pred_dir}`",
        f"- llm_run_dir: `{args.llm_run_dir}`",
        f"- best fusion mode: `{best['fusion_mode']}`",
        f"- best alpha: `{best['alpha']}`",
        f"- best confidence threshold: `{best['conf_thr']}`",
        f"- best materiality threshold: `{best['materiality_thr']}`",
        f"- best base confidence max: `{best['base_conf_max']}`",
        f"- require non-routine: `{bool(best['require_nonroutine'])}`",
        f"- only base neutral: `{bool(best['only_base_neutral'])}`",
        f"- only directional llm label: `{bool(best['only_label_directional'])}`",
        f"- only label differs: `{bool(best['only_label_differs'])}`",
        f"- event mode: `{best['event_mode']}`",
        f"- val gate count: `{int(val_gate.sum())}`",
        f"- test gate count: `{int(test_gate.sum())}`",
        "",
        f"- test accuracy: `{test_metrics['accuracy']:.4f}`",
        f"- test macro-F1: `{test_metrics['macro_f1']:.4f}`",
        f"- test balanced_accuracy: `{test_metrics['balanced_accuracy']:.4f}`",
    ]
    Path(outdir, "summary.md").write_text("\n".join(lines), encoding="utf-8")

    print("[OK] LLM price refiner fusion complete")
    print(f"best fusion_mode on val = {best['fusion_mode']}")
    print(f"best alpha on val = {best['alpha']}")
    print(f"best conf_thr on val = {best['conf_thr']}")
    print(f"best materiality_thr on val = {best['materiality_thr']}")
    print(f"best base_conf_max on val = {best['base_conf_max']}")
    print(f"require_nonroutine = {bool(best['require_nonroutine'])}")
    print(f"only_base_neutral = {bool(best['only_base_neutral'])}")
    print(f"only_label_directional = {bool(best['only_label_directional'])}")
    print(f"only_label_differs = {bool(best['only_label_differs'])}")
    print(f"event_mode = {best['event_mode']}")
    print(f"Test macro-F1: {test_metrics['macro_f1']:.4f}")
    print(f"Output dir: {outdir}")


if __name__ == "__main__":
    main()
