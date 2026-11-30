from __future__ import annotations

import argparse
import json
from bisect import bisect_left
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from price_baseline_utils import DEEP_STATIC_NUMERIC_COLS, build_price_features

LABEL2ID = {"down": 0, "neutral": 1, "up": 2}
LABEL_ORDER = ["down", "neutral", "up"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run post-level Guba public-opinion experiments.")
    parser.add_argument(
        "--raw_enriched_path",
        type=str,
        default=r"D:\project_gujia\data\interim\guba_enriched_sampled_5\guba_recent_raw_enriched_sampled.csv",
    )
    parser.add_argument(
        "--price_master_path",
        type=str,
        default=r"D:\project_gujia\data\prototypes\guba_recent_enriched_sampled_5\guba_prices_master.csv",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=r"D:\project_gujia\results\thesis_pipeline\guba_postlevel_ablation_enriched_sampled_5",
    )
    parser.add_argument("--initial_train_days", type=int, default=4)
    parser.add_argument("--text_ngram_min", type=int, default=2)
    parser.add_argument("--text_ngram_max", type=int, default=4)
    parser.add_argument("--text_min_df", type=int, default=2)
    parser.add_argument("--text_max_features", type=int, default=25000)
    parser.add_argument("--price_c", type=float, default=1.0)
    parser.add_argument("--text_c", type=float, default=2.0)
    return parser.parse_args()


def ensure_dir(path: str) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def normalize_text(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).replace("\x00", " ").strip()


def align_to_next_trading_day(d: pd.Timestamp, trade_days: List[pd.Timestamp]) -> pd.Timestamp:
    d0 = pd.Timestamp(d).normalize()
    i = bisect_left(trade_days, d0)
    if i >= len(trade_days):
        return pd.NaT
    return trade_days[i]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_down": float(f1_score(y_true, y_pred, labels=[0], average="macro", zero_division=0)),
        "f1_neutral": float(f1_score(y_true, y_pred, labels=[1], average="macro", zero_division=0)),
        "f1_up": float(f1_score(y_true, y_pred, labels=[2], average="macro", zero_division=0)),
    }


def classification_report_text(y_true: np.ndarray, y_pred: np.ndarray) -> str:
    return classification_report(y_true, y_pred, target_names=LABEL_ORDER, digits=4, zero_division=0)


def load_frames(raw_enriched_path: str, price_master_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(raw_enriched_path)
    prices = pd.read_csv(price_master_path)
    raw["publish_date"] = pd.to_datetime(raw["publish_date"], errors="coerce")
    prices["trade_date"] = pd.to_datetime(prices["trade_date"], errors="coerce")
    return raw, prices


def prepare_frames(raw: pd.DataFrame, prices: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    prices = build_price_features(prices)
    trade_days = sorted(pd.to_datetime(prices["trade_date"].unique()).tolist())
    raw = raw.dropna(subset=["stock_id", "publish_date", "url"]).copy()
    raw["trade_date"] = raw["publish_date"].apply(lambda d: align_to_next_trading_day(d, trade_days))
    raw = raw.dropna(subset=["trade_date"]).copy()

    price_label_cols = ["stock_id", "trade_date", "label_3c", "close", "close_t1", "ret_t1"]
    extra_price_cols = [c for c in DEEP_STATIC_NUMERIC_COLS if c in prices.columns]
    price_cols = ["open", "high", "low", "close", "volume", "amount"] + [c for c in extra_price_cols if c not in {"open", "high", "low", "close", "volume", "amount"}]
    price_cols = [c for c in price_cols if c in prices.columns]
    price_rows = prices[["stock_id", "trade_date"] + price_cols + ["label_3c", "close_t1", "ret_t1"]].copy()
    price_feature_rows = price_rows.drop(columns=["label_3c"])

    merged = raw.merge(price_rows, on=["stock_id", "trade_date"], how="left")
    merged = merged.dropna(subset=["label_3c", "ret_t1"]).copy()
    merged["label_id"] = merged["label_3c"].map(LABEL2ID)
    merged = merged[merged["label_id"].notna()].copy()
    merged["label_id"] = merged["label_id"].astype(int)

    merged["title"] = merged.get("title", "").fillna("").astype(str)
    merged["post_content_clean"] = merged.get("post_content_clean", "").fillna("").astype(str)
    merged["text_title_only"] = merged["title"].apply(normalize_text)
    merged["text_title_content"] = (
        merged["title"].fillna("").astype(str)
        + " [SEP_TEXT] "
        + merged["post_content_clean"].fillna("").astype(str)
    ).str.strip()
    merged["text_title_content"] = merged["text_title_content"].replace("[SEP_TEXT]", "").str.strip()

    for col in ["post_click_count_detail", "post_comment_count_detail", "post_like_count_detail"]:
        merged[col] = pd.to_numeric(merged.get(col, 0), errors="coerce").fillna(0)
    merged["engagement_weight"] = (
        1.0
        + 0.35 * np.log1p(merged["post_comment_count_detail"])
        + 0.20 * np.log1p(merged["post_like_count_detail"])
        + 0.05 * np.log1p(merged["post_click_count_detail"])
    )
    merged["agg_weight"] = (
        1.0
        + 0.50 * np.log1p(merged["post_comment_count_detail"])
        + 0.25 * np.log1p(merged["post_like_count_detail"])
        + 0.05 * np.log1p(merged["post_click_count_detail"])
    )

    stock_day = (
        merged.groupby(["stock_id", "trade_date"], as_index=False)
        .agg(
            label_id=("label_id", "first"),
            label_3c=("label_3c", "first"),
            post_count=("url", "count"),
            click_sum=("post_click_count_detail", "sum"),
            comment_sum=("post_comment_count_detail", "sum"),
            like_sum=("post_like_count_detail", "sum"),
            engagement_sum=("engagement_weight", "sum"),
            agg_weight_mean=("agg_weight", "mean"),
        )
        .merge(price_feature_rows, on=["stock_id", "trade_date"], how="left")
        .sort_values(["trade_date", "stock_id"])
        .reset_index(drop=True)
    )

    for col in price_cols:
        stock_day[col] = pd.to_numeric(stock_day[col], errors="coerce")
    price_cols = [c for c in price_cols if stock_day[c].notna().any()]
    return merged.sort_values(["trade_date", "stock_id"]).reset_index(drop=True), stock_day, price_cols


def build_price_model(price_cols: List[str], price_c: float) -> Pipeline:
    return Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        (
                            "num",
                            Pipeline(
                                [
                                    ("imputer", SimpleImputer(strategy="median")),
                                    ("scaler", StandardScaler()),
                                ]
                            ),
                            price_cols,
                        ),
                        ("stock", OneHotEncoder(handle_unknown="ignore"), ["stock_id"]),
                    ],
                    remainder="drop",
                ),
            ),
            ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", C=price_c)),
        ]
    )


def build_text_model(text_col: str, text_ngram_min: int, text_ngram_max: int, text_min_df: int, text_max_features: int, text_c: float) -> Pipeline:
    return Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        (
                            "text",
                            TfidfVectorizer(
                                analyzer="char",
                                ngram_range=(text_ngram_min, text_ngram_max),
                                min_df=text_min_df,
                                max_df=0.98,
                                sublinear_tf=True,
                                max_features=text_max_features,
                            ),
                            text_col,
                        )
                    ],
                    remainder="drop",
                ),
            ),
            ("clf", LogisticRegression(max_iter=6000, class_weight="balanced", C=text_c, solver="saga")),
        ]
    )


def aggregate_post_probs(posts: pd.DataFrame, probs: np.ndarray, weight_col: Optional[str]) -> pd.DataFrame:
    temp = posts[["stock_id", "trade_date", "label_id"]].copy().reset_index(drop=True)
    temp["p_down"] = probs[:, 0]
    temp["p_neutral"] = probs[:, 1]
    temp["p_up"] = probs[:, 2]
    if weight_col is None:
        temp["agg_weight"] = 1.0
    else:
        temp["agg_weight"] = pd.to_numeric(posts[weight_col], errors="coerce").fillna(1.0).clip(lower=1e-6).to_numpy()

    temp["w_down"] = temp["agg_weight"] * temp["p_down"]
    temp["w_neutral"] = temp["agg_weight"] * temp["p_neutral"]
    temp["w_up"] = temp["agg_weight"] * temp["p_up"]

    out = (
        temp.groupby(["stock_id", "trade_date"], as_index=False)
        .agg(
            label_id=("label_id", "first"),
            weight_sum=("agg_weight", "sum"),
            w_down=("w_down", "sum"),
            w_neutral=("w_neutral", "sum"),
            w_up=("w_up", "sum"),
        )
        .reset_index(drop=True)
    )
    denom = out["weight_sum"].clip(lower=1e-6)
    out["p_down"] = out["w_down"] / denom
    out["p_neutral"] = out["w_neutral"] / denom
    out["p_up"] = out["w_up"] / denom
    out = out.drop(columns=["weight_sum", "w_down", "w_neutral", "w_up"])
    return out


def merge_text_probs_to_stock_day(stock_day: pd.DataFrame, agg_probs: pd.DataFrame) -> np.ndarray:
    merged = stock_day.merge(agg_probs, on=["stock_id", "trade_date"], how="left")
    merged["p_down"] = merged["p_down"].fillna(1.0 / 3.0)
    merged["p_neutral"] = merged["p_neutral"].fillna(1.0 / 3.0)
    merged["p_up"] = merged["p_up"].fillna(1.0 / 3.0)
    return merged[["p_down", "p_neutral", "p_up"]].to_numpy(dtype=np.float64)


def search_price_text_weight(val_price_probs: np.ndarray, val_text_probs: np.ndarray, y_val: np.ndarray) -> float:
    best_score = -1.0
    best_weight = 0.0
    for wt in np.linspace(0.0, 1.0, 21):
        probs = (1.0 - wt) * val_price_probs + wt * val_text_probs
        score = f1_score(y_val, probs.argmax(axis=1), average="macro")
        if score > best_score:
            best_score = score
            best_weight = float(wt)
    return best_weight


def search_conditional_gate(
    val_price_probs: np.ndarray,
    val_text_probs: np.ndarray,
    val_signal: np.ndarray,
    y_val: np.ndarray,
) -> Tuple[float, float, float]:
    val_conf = val_text_probs.max(axis=1)
    signal_grid = np.unique(np.quantile(val_signal, [0.2, 0.4, 0.5, 0.6, 0.8]).round(6))
    conf_grid = np.unique(np.quantile(val_conf, [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]).round(6))
    alpha_grid = [0.25, 0.35, 0.5, 0.65, 0.8, 1.0]

    best_score = -1.0
    best_params = (float(signal_grid[0]), float(conf_grid[0]), 0.5)
    for signal_thr in signal_grid:
        for conf_thr in conf_grid:
            mask = (val_signal >= signal_thr) & (val_conf >= conf_thr)
            for alpha in alpha_grid:
                probs = val_price_probs.copy()
                probs[mask] = (1.0 - alpha) * val_price_probs[mask] + alpha * val_text_probs[mask]
                score = f1_score(y_val, probs.argmax(axis=1), average="macro")
                if score > best_score:
                    best_score = score
                    best_params = (float(signal_thr), float(conf_thr), float(alpha))
    return best_params


def save_prob_predictions(prefix: str, rows: pd.DataFrame, probs: np.ndarray, outdir: Path) -> Dict[str, float]:
    pred = probs.argmax(axis=1)
    metrics = compute_metrics(rows["label_id"].to_numpy(dtype=np.int64), pred)
    label_col = "label_3c"
    if label_col not in rows.columns:
        for candidate in ["label_3c_x", "label_3c_y"]:
            if candidate in rows.columns:
                label_col = candidate
                break
        else:
            label_col = ""
    keep_cols = ["stock_id", "trade_date", "label_id"]
    if label_col:
        keep_cols.append(label_col)
    for optional_col in ["post_count", "click_sum", "comment_sum", "like_sum", "engagement_sum", "agg_weight_mean"]:
        if optional_col in rows.columns:
            keep_cols.append(optional_col)
    out = rows[keep_cols].copy()
    out["trade_date"] = pd.to_datetime(out["trade_date"]).dt.strftime("%Y-%m-%d")
    if label_col and label_col != "label_3c":
        out["label_3c"] = out[label_col]
        out = out.drop(columns=[label_col])
    elif not label_col:
        out["label_3c"] = out["label_id"].map({v: k for k, v in LABEL2ID.items()})
    out["label_true"] = out["label_id"].astype(int)
    out["label_pred"] = pred.astype(int)
    out["p_down"] = probs[:, 0]
    out["p_neutral"] = probs[:, 1]
    out["p_up"] = probs[:, 2]
    out.to_csv(outdir / f"{prefix}_predictions.csv", index=False, encoding="utf-8-sig")
    with open(outdir / f"{prefix}_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(classification_report_text(rows["label_id"].to_numpy(dtype=np.int64), pred))
    with open(outdir / f"{prefix}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    return metrics


def main() -> None:
    args = parse_args()
    outdir = ensure_dir(args.output_dir)

    raw, prices = load_frames(args.raw_enriched_path, args.price_master_path)
    post_df, stock_day_df, price_cols = prepare_frames(raw, prices)
    post_df.to_csv(outdir / "post_level_dataset.csv", index=False, encoding="utf-8-sig")
    stock_day_df.to_csv(outdir / "stock_day_dataset.csv", index=False, encoding="utf-8-sig")

    dates = sorted(stock_day_df["trade_date"].dt.strftime("%Y-%m-%d").unique().tolist())
    if len(dates) <= args.initial_train_days:
        raise ValueError("Not enough trade dates for rolling evaluation.")

    price_model = build_price_model(price_cols=price_cols, price_c=args.price_c)
    text_variants = {
        "t1_title_plain": {"text_col": "text_title_only", "sample_weight_col": None, "agg_weight_col": None},
        "t2_title_content_plain": {"text_col": "text_title_content", "sample_weight_col": None, "agg_weight_col": None},
        "t3_title_content_eng": {"text_col": "text_title_content", "sample_weight_col": "engagement_weight", "agg_weight_col": "agg_weight"},
    }

    all_rows = []
    all_probs: Dict[str, List[np.ndarray]] = {
        "p0_price_lr": [],
        "p1_post_title_plain": [],
        "p2_post_title_content_plain": [],
        "p3_post_title_content_eng": [],
        "p4_best_text_by_val": [],
        "p5_price_text_fuse": [],
        "p6_price_text_cond_gate": [],
    }
    fold_records = []
    selector_records = []

    for test_date_str in dates[args.initial_train_days :]:
        test_date = pd.Timestamp(test_date_str)
        train_full_stock = stock_day_df[stock_day_df["trade_date"] < test_date].copy()
        test_stock = stock_day_df[stock_day_df["trade_date"] == test_date].copy()
        train_dates = sorted(train_full_stock["trade_date"].dt.strftime("%Y-%m-%d").unique().tolist())
        val_date = pd.Timestamp(train_dates[-1])
        train_stock = train_full_stock[train_full_stock["trade_date"] < val_date].copy()
        val_stock = train_full_stock[train_full_stock["trade_date"] == val_date].copy()

        train_full_posts = post_df[post_df["trade_date"] < test_date].copy()
        train_posts = post_df[post_df["trade_date"] < val_date].copy()
        val_posts = post_df[post_df["trade_date"] == val_date].copy()
        test_posts = post_df[post_df["trade_date"] == test_date].copy()

        y_test = test_stock["label_id"].to_numpy(dtype=np.int64)
        all_rows.append(test_stock.copy())

        price_val_model = clone(price_model)
        price_val_model.fit(train_stock, train_stock["label_id"].to_numpy(dtype=np.int64))
        val_price_probs = price_val_model.predict_proba(val_stock)

        price_full_model = clone(price_model)
        price_full_model.fit(train_full_stock, train_full_stock["label_id"].to_numpy(dtype=np.int64))
        test_price_probs = price_full_model.predict_proba(test_stock)
        all_probs["p0_price_lr"].append(test_price_probs)
        fold_records.append({"fold_test_date": test_date_str, "model_id": "p0_price_lr", **compute_metrics(y_test, test_price_probs.argmax(axis=1))})

        variant_outputs = {}
        for model_id, spec in text_variants.items():
            text_model_val = build_text_model(
                text_col=spec["text_col"],
                text_ngram_min=args.text_ngram_min,
                text_ngram_max=args.text_ngram_max,
                text_min_df=args.text_min_df,
                text_max_features=args.text_max_features,
                text_c=args.text_c,
            )
            fit_kwargs = {}
            if spec["sample_weight_col"] is not None:
                fit_kwargs["clf__sample_weight"] = train_posts[spec["sample_weight_col"]].to_numpy(dtype=np.float64)
            text_model_val.fit(train_posts, train_posts["label_id"].to_numpy(dtype=np.int64), **fit_kwargs)
            val_post_probs = text_model_val.predict_proba(val_posts)
            val_text_probs = merge_text_probs_to_stock_day(
                val_stock,
                aggregate_post_probs(val_posts, val_post_probs, weight_col=spec["agg_weight_col"]),
            )

            text_model_full = build_text_model(
                text_col=spec["text_col"],
                text_ngram_min=args.text_ngram_min,
                text_ngram_max=args.text_ngram_max,
                text_min_df=args.text_min_df,
                text_max_features=args.text_max_features,
                text_c=args.text_c,
            )
            fit_kwargs_full = {}
            if spec["sample_weight_col"] is not None:
                fit_kwargs_full["clf__sample_weight"] = train_full_posts[spec["sample_weight_col"]].to_numpy(dtype=np.float64)
            text_model_full.fit(train_full_posts, train_full_posts["label_id"].to_numpy(dtype=np.int64), **fit_kwargs_full)
            test_post_probs = text_model_full.predict_proba(test_posts)
            test_text_probs = merge_text_probs_to_stock_day(
                test_stock,
                aggregate_post_probs(test_posts, test_post_probs, weight_col=spec["agg_weight_col"]),
            )
            variant_outputs[model_id] = {"val_probs": val_text_probs, "test_probs": test_text_probs}

        mapping = {
            "t1_title_plain": "p1_post_title_plain",
            "t2_title_content_plain": "p2_post_title_content_plain",
            "t3_title_content_eng": "p3_post_title_content_eng",
        }
        y_val = val_stock["label_id"].to_numpy(dtype=np.int64)
        best_text_id = ""
        best_text_score = -1.0
        for variant_id, prob_dict in variant_outputs.items():
            out_id = mapping[variant_id]
            probs = prob_dict["test_probs"]
            all_probs[out_id].append(probs)
            fold_records.append({"fold_test_date": test_date_str, "model_id": out_id, **compute_metrics(y_test, probs.argmax(axis=1))})
            val_score = f1_score(y_val, prob_dict["val_probs"].argmax(axis=1), average="macro")
            if val_score > best_text_score:
                best_text_score = float(val_score)
                best_text_id = variant_id

        best_test_text_probs = variant_outputs[best_text_id]["test_probs"]
        best_val_text_probs = variant_outputs[best_text_id]["val_probs"]
        all_probs["p4_best_text_by_val"].append(best_test_text_probs)
        fold_records.append({"fold_test_date": test_date_str, "model_id": "p4_best_text_by_val", **compute_metrics(y_test, best_test_text_probs.argmax(axis=1))})

        weight_text = search_price_text_weight(val_price_probs, best_val_text_probs, y_val)
        fuse_probs = (1.0 - weight_text) * test_price_probs + weight_text * best_test_text_probs
        all_probs["p5_price_text_fuse"].append(fuse_probs)
        fold_records.append({"fold_test_date": test_date_str, "model_id": "p5_price_text_fuse", **compute_metrics(y_test, fuse_probs.argmax(axis=1))})
        val_signal = (
            np.log1p(val_stock["post_count"].to_numpy(dtype=np.float64))
            + 0.25 * np.log1p(val_stock["comment_sum"].to_numpy(dtype=np.float64))
            + 0.10 * np.log1p(val_stock["like_sum"].to_numpy(dtype=np.float64))
            + 0.02 * np.log1p(val_stock["click_sum"].to_numpy(dtype=np.float64))
        )
        test_signal = (
            np.log1p(test_stock["post_count"].to_numpy(dtype=np.float64))
            + 0.25 * np.log1p(test_stock["comment_sum"].to_numpy(dtype=np.float64))
            + 0.10 * np.log1p(test_stock["like_sum"].to_numpy(dtype=np.float64))
            + 0.02 * np.log1p(test_stock["click_sum"].to_numpy(dtype=np.float64))
        )
        signal_thr, conf_thr, gate_alpha = search_conditional_gate(val_price_probs, best_val_text_probs, val_signal, y_val)
        test_conf = best_test_text_probs.max(axis=1)
        gate_mask = (test_signal >= signal_thr) & (test_conf >= conf_thr)
        cond_probs = test_price_probs.copy()
        cond_probs[gate_mask] = (1.0 - gate_alpha) * test_price_probs[gate_mask] + gate_alpha * best_test_text_probs[gate_mask]
        all_probs["p6_price_text_cond_gate"].append(cond_probs)
        fold_records.append({"fold_test_date": test_date_str, "model_id": "p6_price_text_cond_gate", **compute_metrics(y_test, cond_probs.argmax(axis=1))})
        selector_records.append(
            {
                "fold_test_date": test_date_str,
                "best_text_variant": best_text_id,
                "weight_text": float(weight_text),
                "gate_signal_thr": float(signal_thr),
                "gate_conf_thr": float(conf_thr),
                "gate_alpha": float(gate_alpha),
                "gate_hit_test": int(gate_mask.sum()),
            }
        )

    fold_df = pd.DataFrame(fold_records)
    selector_df = pd.DataFrame(selector_records)
    fold_df.to_csv(outdir / "fold_metrics.csv", index=False, encoding="utf-8-sig")
    selector_df.to_csv(outdir / "selector_records.csv", index=False, encoding="utf-8-sig")

    all_rows_df = pd.concat(all_rows, ignore_index=True)
    metric_rows = []
    for model_id, prob_list in all_probs.items():
        probs = np.vstack(prob_list)
        metrics = save_prob_predictions(model_id, all_rows_df, probs, outdir)
        metric_rows.append({"model_id": model_id, **metrics})
    metrics_df = pd.DataFrame(metric_rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)
    metrics_df.to_csv(outdir / "metrics_summary.csv", index=False, encoding="utf-8-sig")
    with open(outdir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(metric_rows, f, ensure_ascii=False, indent=2)

    lines = [
        "# Guba Post-Level Experiments",
        "",
        f"- Post rows: {len(post_df)}",
        f"- Stock-day rows: {len(stock_day_df)}",
        f"- Trade dates: {stock_day_df['trade_date'].nunique()}",
        "",
        metrics_df.to_markdown(index=False),
        "",
        "## Selector",
        selector_df.to_markdown(index=False),
    ]
    (outdir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
