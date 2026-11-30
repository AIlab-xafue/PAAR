from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from common import build_metrics, ensure_dir, entropy_from_probs, save_json, save_report


PROB_COLS = ["p_down", "p_neutral", "p_up"]
KEY_COLS = ["stock_id", "trade_date"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_pred_dir", type=str, required=True)
    parser.add_argument("--llm_run_dir", type=str, required=True)
    parser.add_argument("--tfidf_pred_dir", type=str, required=True)
    parser.add_argument("--headtail_pred_dir", type=str, required=True)
    parser.add_argument("--evidence_pred_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    return parser.parse_args()


def load_pred_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df.copy()


def load_text_pred(path: Path, kind: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    if kind == "tfidf":
        return df[KEY_COLS + ["label_pred", "p_down", "p_neutral", "p_up"]].rename(
            columns={
                "label_pred": "text_pred",
                "p_down": "text_p_down",
                "p_neutral": "text_p_neutral",
                "p_up": "text_p_up",
            }
        )
    if kind == "headtail":
        return df[KEY_COLS + ["pred_label_id", "prob_down", "prob_neutral", "prob_up"]].rename(
            columns={
                "pred_label_id": "text_pred",
                "prob_down": "text_p_down",
                "prob_neutral": "text_p_neutral",
                "prob_up": "text_p_up",
            }
        )
    if kind == "evidence":
        return df[KEY_COLS + ["label_pred", "p_down", "p_neutral", "p_up"]].rename(
            columns={
                "label_pred": "text_pred",
                "p_down": "text_p_down",
                "p_neutral": "text_p_neutral",
                "p_up": "text_p_up",
            }
        )
    raise ValueError(kind)


def load_llm_cache(run_dir: Path) -> pd.DataFrame:
    df = pd.read_json(run_dir / "llm_cache.jsonl", lines=True)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    for col in ["confidence", "materiality", "p_down", "p_neutral", "p_up"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["action"] = df["action"].fillna("keep").astype(str).str.lower()
    df["label_llm"] = df["label_llm"].fillna("").astype(str).str.lower()
    df["routine_flag"] = df["routine_flag"].astype("boolean").fillna(False).astype(bool)
    return df


def merge_split(
    base_df: pd.DataFrame,
    llm_df: pd.DataFrame,
    tfidf_df: pd.DataFrame,
    headtail_df: pd.DataFrame,
    evidence_df: pd.DataFrame,
) -> pd.DataFrame:
    base = base_df[KEY_COLS + ["label_true"] + PROB_COLS].copy()
    base["trade_date"] = pd.to_datetime(base["trade_date"])
    out = base.copy()

    llm = llm_df[KEY_COLS + ["action", "label_llm", "confidence", "materiality", "routine_flag", "event_type"] + PROB_COLS].copy()
    llm["has_llm_row"] = 1
    llm = llm.rename(columns={c: f"{c}_llm" for c in PROB_COLS})
    out = out.merge(llm, on=KEY_COLS, how="left")

    for name, pred_df in [("tfidf", tfidf_df), ("headtail", headtail_df), ("evidence", evidence_df)]:
        renamed = pred_df.rename(
            columns={
                "text_pred": f"{name}_pred",
                "text_p_down": f"{name}_p_down",
                "text_p_neutral": f"{name}_p_neutral",
                "text_p_up": f"{name}_p_up",
            }
        )
        out = out.merge(renamed, on=KEY_COLS, how="left")

    for prefix in ["", "_llm"]:
        cols = [f"p_down{prefix}", f"p_neutral{prefix}", f"p_up{prefix}"]
        for col in cols:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    for name in ["tfidf", "headtail", "evidence"]:
        out[f"{name}_pred"] = pd.to_numeric(out[f"{name}_pred"], errors="coerce").fillna(-1).astype(int)
        for col in [f"{name}_p_down", f"{name}_p_neutral", f"{name}_p_up"]:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(1.0 / 3.0)

    out["has_llm_row"] = pd.to_numeric(out["has_llm_row"], errors="coerce").fillna(0).astype(int)
    out["action"] = out["action"].fillna("keep").astype(str).str.lower()
    out["label_llm"] = out["label_llm"].fillna("").astype(str).str.lower()
    out["confidence"] = pd.to_numeric(out["confidence"], errors="coerce").fillna(0.0)
    out["materiality"] = pd.to_numeric(out["materiality"], errors="coerce").fillna(0.0)
    out["routine_flag"] = out["routine_flag"].astype("boolean").fillna(False).astype(bool)
    out["event_type"] = out["event_type"].fillna("").astype(str).str.lower()
    out["has_llm"] = out["has_llm_row"]
    return out


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    base_probs = df[PROB_COLS].to_numpy(dtype=np.float64)
    llm_probs = df[[f"{c}_llm" for c in PROB_COLS]].apply(pd.to_numeric, errors="coerce").fillna(1.0 / 3.0).to_numpy(dtype=np.float64)
    tfidf_probs = df[[f"tfidf_p_{x}" for x in ["down", "neutral", "up"]]].to_numpy(dtype=np.float64)
    headtail_probs = df[[f"headtail_p_{x}" for x in ["down", "neutral", "up"]]].to_numpy(dtype=np.float64)
    evidence_probs = df[[f"evidence_p_{x}" for x in ["down", "neutral", "up"]]].to_numpy(dtype=np.float64)

    feat = pd.DataFrame(index=df.index)
    for i, col in enumerate(PROB_COLS):
        feat[f"base_{col}"] = base_probs[:, i]
        feat[f"llm_{col}"] = llm_probs[:, i]
        feat[f"tfidf_{col}"] = tfidf_probs[:, i]
        feat[f"headtail_{col}"] = headtail_probs[:, i]
        feat[f"evidence_{col}"] = evidence_probs[:, i]

    feat["base_conf"] = base_probs.max(axis=1)
    feat["llm_conf_prob"] = llm_probs.max(axis=1)
    feat["tfidf_conf"] = tfidf_probs.max(axis=1)
    feat["headtail_conf"] = headtail_probs.max(axis=1)
    feat["evidence_conf"] = evidence_probs.max(axis=1)
    feat["base_entropy"] = entropy_from_probs(base_probs)
    feat["llm_entropy"] = entropy_from_probs(llm_probs)
    feat["tfidf_entropy"] = entropy_from_probs(tfidf_probs)
    feat["headtail_entropy"] = entropy_from_probs(headtail_probs)
    feat["evidence_entropy"] = entropy_from_probs(evidence_probs)
    feat["llm_confidence_field"] = df["confidence"].astype(float)
    feat["llm_materiality"] = df["materiality"].astype(float)
    feat["llm_override"] = df["action"].eq("override").astype(int)
    feat["llm_keep"] = df["action"].eq("keep").astype(int)
    feat["routine_flag"] = df["routine_flag"].astype(int)

    base_pred = base_probs.argmax(axis=1)
    llm_pred = llm_probs.argmax(axis=1)
    feat["llm_agree_base"] = (llm_pred == base_pred).astype(int)
    feat["tfidf_agree_llm"] = (df["tfidf_pred"].to_numpy(dtype=int) == llm_pred).astype(int)
    feat["headtail_agree_llm"] = (df["headtail_pred"].to_numpy(dtype=int) == llm_pred).astype(int)
    feat["evidence_agree_llm"] = (df["evidence_pred"].to_numpy(dtype=int) == llm_pred).astype(int)
    feat["tfidf_or_headtail_agree_llm"] = (
        feat["tfidf_agree_llm"].eq(1) | feat["headtail_agree_llm"].eq(1)
    ).astype(int)

    event_dummies = pd.get_dummies(df["event_type"], prefix="evt", dtype=int)
    if "" in set(df["event_type"].unique()):
        event_dummies = event_dummies.drop(columns=[c for c in event_dummies.columns if c == "evt_"], errors="ignore")
    feat = pd.concat([feat, event_dummies], axis=1)
    return feat


def align_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        if col not in out.columns:
            out[col] = 0.0
    return out[columns]


def build_chrono_folds(dates: pd.Series, n_folds: int = 4) -> List[Tuple[np.ndarray, np.ndarray]]:
    unique_dates = np.array(sorted(pd.to_datetime(dates).unique()))
    if len(unique_dates) < n_folds + 1:
        return []
    chunks = np.array_split(unique_dates, n_folds)
    folds = []
    for i in range(1, len(chunks)):
        train_dates = np.concatenate(chunks[:i])
        valid_dates = chunks[i]
        train_idx = np.where(pd.to_datetime(dates).isin(train_dates))[0]
        valid_idx = np.where(pd.to_datetime(dates).isin(valid_dates))[0]
        if len(train_idx) == 0 or len(valid_idx) == 0:
            continue
        folds.append((train_idx, valid_idx))
    return folds


def main() -> None:
    args = parse_args()
    outdir = ensure_dir(args.output_dir)

    base_val = load_pred_csv(Path(args.base_pred_dir) / "val_predictions.csv")
    base_test = load_pred_csv(Path(args.base_pred_dir) / "test_predictions.csv")
    llm_cache = load_llm_cache(Path(args.llm_run_dir))
    llm_val = llm_cache[llm_cache["split"] == "val"].copy()
    llm_test = llm_cache[llm_cache["split"] == "test"].copy()

    tfidf_val = load_text_pred(Path(args.tfidf_pred_dir) / "val_predictions.csv", "tfidf")
    tfidf_test = load_text_pred(Path(args.tfidf_pred_dir) / "test_predictions.csv", "tfidf")
    headtail_val = load_text_pred(Path(args.headtail_pred_dir) / "val_predictions.csv", "headtail")
    headtail_test = load_text_pred(Path(args.headtail_pred_dir) / "test_predictions.csv", "headtail")
    evidence_val = load_text_pred(Path(args.evidence_pred_dir) / "val_predictions.csv", "evidence")
    evidence_test = load_text_pred(Path(args.evidence_pred_dir) / "test_predictions.csv", "evidence")

    val_df = merge_split(base_val, llm_val, tfidf_val, headtail_val, evidence_val)
    test_df = merge_split(base_test, llm_test, tfidf_test, headtail_test, evidence_test)
    y_val_all = val_df["label_true"].to_numpy(dtype=np.int64)
    y_test_all = test_df["label_true"].to_numpy(dtype=np.int64)

    val_sub = val_df[val_df["has_llm"] == 1].copy().reset_index()
    test_sub = test_df[test_df["has_llm"] == 1].copy().reset_index()
    X_val_full = build_feature_frame(val_sub)
    X_test_full = build_feature_frame(test_sub)
    feature_cols = sorted(set(X_val_full.columns) | set(X_test_full.columns))
    X_val_full = align_columns(X_val_full, feature_cols)
    X_test_full = align_columns(X_test_full, feature_cols)
    y_val_sub = val_sub["label_true"].to_numpy(dtype=np.int64)
    y_test_sub = test_sub["label_true"].to_numpy(dtype=np.int64)

    folds = build_chrono_folds(val_sub["trade_date"], n_folds=4)
    c_grid = [0.05, 0.1, 0.3, 1.0, 3.0, 10.0]
    class_weight_grid = [None, "balanced"]

    search_rows: List[Dict[str, object]] = []
    best = None
    for c_value in c_grid:
        for class_weight in class_weight_grid:
            oof_probs = np.full((len(val_sub), 3), np.nan, dtype=np.float64)
            covered = np.zeros(len(val_sub), dtype=bool)
            for train_idx, valid_idx in folds:
                model = LogisticRegression(
                    C=c_value,
                    class_weight=class_weight,
                    max_iter=500,
                    solver="lbfgs",
                )
                model.fit(X_val_full.iloc[train_idx], y_val_sub[train_idx])
                oof_probs[valid_idx] = model.predict_proba(X_val_full.iloc[valid_idx])
                covered[valid_idx] = True
            filled_probs = val_sub[PROB_COLS].to_numpy(dtype=np.float64).copy()
            filled_probs[covered] = oof_probs[covered]
            pred = filled_probs.argmax(axis=1)
            macro_f1 = f1_score(y_val_sub, pred, average="macro")
            row = {
                "C": c_value,
                "class_weight": str(class_weight),
                "covered_rows": int(covered.sum()),
                "macro_f1_val_sub": float(macro_f1),
            }
            search_rows.append(row)
            key = (float(macro_f1), int(covered.sum()))
            if best is None or key > best["key"]:
                best = {"key": key, "C": c_value, "class_weight": class_weight, "covered": int(covered.sum())}

    if best is None:
        raise RuntimeError("No selector configuration found")

    final_model = LogisticRegression(
        C=best["C"],
        class_weight=best["class_weight"],
        max_iter=500,
        solver="lbfgs",
    )

    # Rebuild OOF val predictions using the chosen config.
    val_selector_probs = val_sub[PROB_COLS].to_numpy(dtype=np.float64).copy()
    covered = np.zeros(len(val_sub), dtype=bool)
    for train_idx, valid_idx in folds:
        model = LogisticRegression(
            C=best["C"],
            class_weight=best["class_weight"],
            max_iter=500,
            solver="lbfgs",
        )
        model.fit(X_val_full.iloc[train_idx], y_val_sub[train_idx])
        val_selector_probs[valid_idx] = model.predict_proba(X_val_full.iloc[valid_idx])
        covered[valid_idx] = True

    final_model.fit(X_val_full, y_val_sub)
    test_selector_probs = final_model.predict_proba(X_test_full)

    val_full_probs = val_df[PROB_COLS].to_numpy(dtype=np.float64).copy()
    test_full_probs = test_df[PROB_COLS].to_numpy(dtype=np.float64).copy()
    val_full_probs[val_sub["index"].to_numpy(dtype=int)] = val_selector_probs
    test_full_probs[test_sub["index"].to_numpy(dtype=int)] = test_selector_probs

    val_pred = val_full_probs.argmax(axis=1)
    test_pred = test_full_probs.argmax(axis=1)
    val_metrics = build_metrics(y_val_all, val_pred)
    test_metrics = build_metrics(y_test_all, test_pred)
    val_sub_metrics = build_metrics(y_val_sub, val_selector_probs.argmax(axis=1))
    test_sub_metrics = build_metrics(y_test_sub, test_selector_probs.argmax(axis=1))

    pd.DataFrame(search_rows).sort_values(["macro_f1_val_sub", "covered_rows"], ascending=False).to_csv(
        Path(outdir) / "selector_cv_search.csv",
        index=False,
        encoding="utf-8-sig",
    )

    def save_split(df: pd.DataFrame, probs: np.ndarray, out_path: Path) -> None:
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
        out.to_csv(out_path, index=False, encoding="utf-8-sig")

    save_split(val_df, val_full_probs, Path(outdir) / "val_predictions.csv")
    save_split(test_df, test_full_probs, Path(outdir) / "test_predictions.csv")
    save_report(val_metrics, str(Path(outdir) / "classification_report_val.txt"))
    save_report(test_metrics, str(Path(outdir) / "classification_report_test.txt"))
    save_report(test_metrics, str(Path(outdir) / "classification_report.txt"))

    summary = {
        "model": "llm_text_selector",
        "base_pred_dir": args.base_pred_dir,
        "llm_run_dir": args.llm_run_dir,
        "best_params": {
            "C": best["C"],
            "class_weight": best["class_weight"],
            "covered_rows_val_oof": int(covered.sum()),
            "llm_rows_val": int(len(val_sub)),
            "llm_rows_test": int(len(test_sub)),
        },
        "val_all": {k: v for k, v in val_metrics.items() if k != "classification_report"},
        "test_all": {k: v for k, v in test_metrics.items() if k != "classification_report"},
        "val_llm_subset": {k: v for k, v in val_sub_metrics.items() if k != "classification_report"},
        "test_llm_subset": {k: v for k, v in test_sub_metrics.items() if k != "classification_report"},
    }
    save_json(summary, str(Path(outdir) / "metrics.json"))

    lines = [
        "# LLM Text Selector",
        "",
        f"- best C: `{best['C']}`",
        f"- best class weight: `{best['class_weight']}`",
        f"- val llm-subset rows: `{len(val_sub)}`",
        f"- test llm-subset rows: `{len(test_sub)}`",
        f"- oof-covered val rows: `{int(covered.sum())}`",
        "",
        "## All Days",
        f"- val macro-F1: `{val_metrics['macro_f1']:.4f}`",
        f"- test macro-F1: `{test_metrics['macro_f1']:.4f}`",
        "",
        "## LLM Subset Only",
        f"- val macro-F1: `{val_sub_metrics['macro_f1']:.4f}`",
        f"- test macro-F1: `{test_sub_metrics['macro_f1']:.4f}`",
    ]
    Path(outdir, "summary.md").write_text("\n".join(lines), encoding="utf-8")

    print("[OK] LLM text selector complete")
    print(f"best C = {best['C']}")
    print(f"best class_weight = {best['class_weight']}")
    print(f"Test all-days macro-F1 = {test_metrics['macro_f1']:.4f}")
    print(f"Output dir: {outdir}")


if __name__ == "__main__":
    main()
