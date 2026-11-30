from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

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
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
LABEL_ORDER = ["down", "neutral", "up"]

BULLISH_WORDS = [
    "看多",
    "利好",
    "涨停",
    "大涨",
    "拉升",
    "反弹",
    "突破",
    "走强",
    "看涨",
    "抄底",
    "增持",
    "回购",
    "预增",
    "超预期",
    "龙头",
    "妖股",
    "新高",
]

BEARISH_WORDS = [
    "看空",
    "利空",
    "跌停",
    "大跌",
    "下跌",
    "砸盘",
    "暴跌",
    "走弱",
    "看跌",
    "出货",
    "减持",
    "亏损",
    "爆雷",
    "退市",
    "套牢",
    "ST",
    "承压",
    "破位",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run short-window Guba public-opinion ablation experiments.")
    parser.add_argument(
        "--sample_path",
        type=str,
        default=r"D:\project_gujia\data\prototypes\guba_recent_full_20260324\dataset_guba_recent_test.csv",
    )
    parser.add_argument(
        "--price_master_path",
        type=str,
        default=r"D:\project_gujia\data\prototypes\guba_recent_full_20260324\guba_prices_master.csv",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=r"D:\project_gujia\results\thesis_pipeline\guba_ablation_recent_20260324",
    )
    parser.add_argument("--initial_train_days", type=int, default=4)
    parser.add_argument("--text_ngram_min", type=int, default=2)
    parser.add_argument("--text_ngram_max", type=int, default=4)
    parser.add_argument("--text_min_df", type=int, default=2)
    parser.add_argument("--text_max_features", type=int, default=30000)
    parser.add_argument("--price_c", type=float, default=1.0)
    parser.add_argument("--meta_c", type=float, default=1.0)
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


def load_inputs(sample_path: str, price_master_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    samples = pd.read_csv(sample_path)
    prices = pd.read_csv(price_master_path)
    for col in ("publish_date", "trade_date"):
        if col in samples.columns:
            samples[col] = pd.to_datetime(samples[col], errors="coerce")
    prices["trade_date"] = pd.to_datetime(prices["trade_date"], errors="coerce")
    return samples, prices


def aggregate_samples(samples: pd.DataFrame) -> pd.DataFrame:
    base = samples.copy()
    base = base.dropna(subset=["stock_id", "trade_date", "label_3c"]).copy()
    base = base.sort_values(["stock_id", "trade_date", "publish_date"]).reset_index(drop=True)
    for col in ["guba_count", "open", "high", "low", "close", "volume", "amount", "close_t1", "ret_t1"]:
        if col in base.columns:
            base[col] = pd.to_numeric(base[col], errors="coerce")
    base["guba_text"] = base["guba_text"].apply(normalize_text)

    def join_text(series: pd.Series) -> str:
        values = [x for x in series.astype(str).tolist() if x.strip()]
        return " ".join(values)

    agg_spec = {
        "publish_date_min": ("publish_date", "min"),
        "publish_date_max": ("publish_date", "max"),
        "guba_days_merged": ("publish_date", "nunique"),
        "open": ("open", "first"),
        "high": ("high", "first"),
        "low": ("low", "first"),
        "close": ("close", "first"),
        "volume": ("volume", "first"),
        "amount": ("amount", "first"),
        "close_t1": ("close_t1", "first"),
        "ret_t1": ("ret_t1", "first"),
        "label_3c": ("label_3c", "first"),
        "guba_count": ("guba_count", "sum"),
        "guba_text": ("guba_text", join_text),
    }

    for col in base.columns:
        if col in {"stock_id", "trade_date", "publish_date", "open", "high", "low", "close", "volume", "amount", "close_t1", "ret_t1", "label_3c", "guba_count", "guba_text"}:
            continue
        if not col.startswith("guba_"):
            continue
        if col in {"guba_sampled_text", "guba_sampled_content", "guba_text_enriched"}:
            agg_spec[col] = (col, join_text)
            continue
        numeric_series = pd.to_numeric(base[col], errors="coerce")
        if numeric_series.notna().any():
            base[col] = numeric_series
            agg_spec[col] = (col, "sum")

    agg = base.groupby(["stock_id", "trade_date"], as_index=False).agg(**agg_spec)
    agg = agg.sort_values(["trade_date", "stock_id"]).reset_index(drop=True)
    return agg


def add_guba_meta_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    text_col = "guba_text_enriched" if "guba_text_enriched" in out.columns else "guba_text"
    if text_col != "guba_text":
        out["guba_text"] = out[text_col]
    text = out["guba_text"].fillna("").astype(str)
    out["guba_text_len"] = text.str.len()
    out["guba_text_len_log"] = np.log1p(out["guba_text_len"])
    out["guba_count"] = pd.to_numeric(out["guba_count"], errors="coerce").fillna(0)
    out["guba_count_log"] = np.log1p(out["guba_count"])
    out["guba_days_merged"] = pd.to_numeric(out["guba_days_merged"], errors="coerce").fillna(1)
    out["posts_per_day"] = out["guba_count"] / out["guba_days_merged"].replace(0, np.nan)
    out["chars_per_post"] = out["guba_text_len"] / out["guba_count"].replace(0, np.nan)
    out["exclaim_count"] = text.str.count(re.escape("!")) + text.str.count(re.escape("！"))
    out["question_count"] = text.str.count(re.escape("?")) + text.str.count(re.escape("？"))
    out["bullish_hits"] = sum(text.str.count(re.escape(w)) for w in BULLISH_WORDS)
    out["bearish_hits"] = sum(text.str.count(re.escape(w)) for w in BEARISH_WORDS)
    out["sent_gap"] = out["bullish_hits"] - out["bearish_hits"]
    out["sent_total"] = out["bullish_hits"] + out["bearish_hits"]
    out["bullish_ratio"] = out["bullish_hits"] / out["sent_total"].replace(0, np.nan)
    out["bearish_ratio"] = out["bearish_hits"] / out["sent_total"].replace(0, np.nan)
    out["sent_ratio"] = out["sent_gap"] / out["sent_total"].replace(0, np.nan)
    out["digit_ratio"] = text.str.count(r"\d") / out["guba_text_len"].replace(0, np.nan)
    for col in [
        "posts_per_day",
        "chars_per_post",
        "bullish_ratio",
        "bearish_ratio",
        "sent_ratio",
        "digit_ratio",
    ]:
        out[col] = out[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return out


def build_master_frame(samples: pd.DataFrame, prices: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], List[str]]:
    agg = aggregate_samples(samples)
    agg = add_guba_meta_features(agg)

    price_feat = build_price_features(prices)
    overlap = {"stock_id", "trade_date", "open", "high", "low", "close", "volume", "amount"}
    extra_price_cols = [c for c in DEEP_STATIC_NUMERIC_COLS if c in price_feat.columns and c not in overlap]
    price_feat = price_feat[["stock_id", "trade_date"] + extra_price_cols].copy()
    df = agg.merge(price_feat, on=["stock_id", "trade_date"], how="left")

    label_id = df["label_3c"].map(LABEL2ID)
    df = df[label_id.notna()].copy()
    df["label_id"] = label_id[label_id.notna()].astype(int)
    df["has_text"] = 1
    df["text_len"] = df["guba_text_len"]
    df["keyword_hits"] = df["sent_total"]
    df["pdf_count"] = 0.0
    df["ocr_ratio"] = 0.0

    price_cols = ["open", "high", "low", "close", "volume", "amount"] + extra_price_cols
    price_cols = [c for c in price_cols if c in df.columns]
    for col in price_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    price_cols = [c for c in price_cols if df[c].notna().any()]

    meta_cols = [
        "guba_count",
        "guba_count_log",
        "guba_days_merged",
        "posts_per_day",
        "guba_text_len",
        "guba_text_len_log",
        "chars_per_post",
        "exclaim_count",
        "question_count",
        "bullish_hits",
        "bearish_hits",
        "sent_gap",
        "sent_total",
        "bullish_ratio",
        "bearish_ratio",
        "sent_ratio",
        "digit_ratio",
    ]
    extra_meta_cols = []
    for c in df.columns:
        if not c.startswith("guba_") or c in {"guba_text", "guba_text_enriched", "guba_count", "guba_sampled_text", "guba_sampled_content"}:
            continue
        numeric_series = pd.to_numeric(df[c], errors="coerce")
        if numeric_series.notna().any():
            extra_meta_cols.append(c)
    meta_cols = meta_cols + [c for c in extra_meta_cols if c not in meta_cols]
    meta_cols = [c for c in meta_cols if c in df.columns]
    for col in meta_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["guba_text"] = df["guba_text"].apply(normalize_text)
    df = df.sort_values(["trade_date", "stock_id"]).reset_index(drop=True)
    return df, price_cols, meta_cols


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


def build_models(
    price_cols: List[str],
    meta_cols: List[str],
    text_ngram_min: int,
    text_ngram_max: int,
    text_min_df: int,
    text_max_features: int,
    price_c: float,
    meta_c: float,
    text_c: float,
) -> Dict[str, Pipeline]:
    price_model = Pipeline(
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
            ("clf", LogisticRegression(max_iter=2500, class_weight="balanced", C=price_c)),
        ]
    )

    meta_model = Pipeline(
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
                            meta_cols,
                        ),
                        ("stock", OneHotEncoder(handle_unknown="ignore"), ["stock_id"]),
                    ],
                    remainder="drop",
                ),
            ),
            ("clf", LogisticRegression(max_iter=2500, class_weight="balanced", C=meta_c)),
        ]
    )

    price_meta_model = Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        (
                            "price_num",
                            Pipeline(
                                [
                                    ("imputer", SimpleImputer(strategy="median")),
                                    ("scaler", StandardScaler()),
                                ]
                            ),
                            price_cols,
                        ),
                        (
                            "meta_num",
                            Pipeline(
                                [
                                    ("imputer", SimpleImputer(strategy="median")),
                                    ("scaler", StandardScaler()),
                                ]
                            ),
                            meta_cols,
                        ),
                        ("stock", OneHotEncoder(handle_unknown="ignore"), ["stock_id"]),
                    ],
                    remainder="drop",
                ),
            ),
            ("clf", LogisticRegression(max_iter=3000, class_weight="balanced", C=price_c)),
        ]
    )

    text_model = Pipeline(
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
                            "guba_text",
                        )
                    ],
                    remainder="drop",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    C=text_c,
                    solver="saga",
                ),
            ),
        ]
    )

    return {
        "g1_price_lr": price_model,
        "g2_guba_meta_lr": meta_model,
        "g3_guba_text_lr": text_model,
        "g4_price_meta_lr": price_meta_model,
    }


def search_weight_fusion(val_price_probs: np.ndarray, val_text_probs: np.ndarray, y_val: np.ndarray) -> float:
    best_score = -1.0
    best_weight = 0.0
    for weight_text in np.linspace(0.0, 1.0, 21):
        probs = (1.0 - weight_text) * val_price_probs + weight_text * val_text_probs
        score = f1_score(y_val, probs.argmax(axis=1), average="macro")
        if score > best_score:
            best_score = score
            best_weight = float(weight_text)
    return best_weight


def search_conditional_gate(
    val_price_probs: np.ndarray,
    val_text_probs: np.ndarray,
    val_count_log: np.ndarray,
    y_val: np.ndarray,
) -> Tuple[float, float, float]:
    val_conf = val_text_probs.max(axis=1)
    count_grid = np.unique(np.quantile(val_count_log, [0.2, 0.4, 0.5, 0.6, 0.8]).round(6))
    conf_grid = np.unique(np.quantile(val_conf, [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]).round(6))
    alpha_grid = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]

    best_score = -1.0
    best_params = (float(count_grid[0]), float(conf_grid[0]), 0.5)
    for count_thr in count_grid:
        for conf_thr in conf_grid:
            mask = (val_count_log >= count_thr) & (val_conf >= conf_thr)
            for alpha in alpha_grid:
                probs = val_price_probs.copy()
                probs[mask] = (1.0 - alpha) * val_price_probs[mask] + alpha * val_text_probs[mask]
                score = f1_score(y_val, probs.argmax(axis=1), average="macro")
                if score > best_score:
                    best_score = score
                    best_params = (float(count_thr), float(conf_thr), float(alpha))
    return best_params


def save_predictions(prefix: str, rows: pd.DataFrame, probs: np.ndarray, outdir: Path) -> Dict[str, float]:
    pred = probs.argmax(axis=1)
    metrics = compute_metrics(rows["label_id"].to_numpy(dtype=np.int64), pred)
    out = rows[
        [
            "stock_id",
            "trade_date",
            "publish_date_min",
            "publish_date_max",
            "guba_days_merged",
            "guba_count",
            "label_id",
            "label_3c",
        ]
    ].copy()
    out["trade_date"] = pd.to_datetime(out["trade_date"]).dt.strftime("%Y-%m-%d")
    out["publish_date_min"] = pd.to_datetime(out["publish_date_min"]).dt.strftime("%Y-%m-%d")
    out["publish_date_max"] = pd.to_datetime(out["publish_date_max"]).dt.strftime("%Y-%m-%d")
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


def render_summary_markdown(
    args: argparse.Namespace,
    df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    fold_metrics_df: pd.DataFrame,
    outdir: Path,
) -> None:
    best_row = metrics_df.sort_values("macro_f1", ascending=False).iloc[0]
    price_row = metrics_df[metrics_df["model_id"] == "g1_price_lr"].iloc[0]
    text_row = metrics_df[metrics_df["model_id"] == "g3_guba_text_lr"].iloc[0]

    lines = [
        "# 股吧舆情短窗消融实验",
        "",
        "## 实验边界",
        f"- 数据窗口: {df['trade_date'].min().date()} 到 {df['trade_date'].max().date()}",
        f"- 聚合后样本数: {len(df)}",
        f"- 股票数: {df['stock_id'].nunique()}",
        f"- 交易日数: {df['trade_date'].nunique()}",
        f"- 外层滚动测试起点: 第 {args.initial_train_days + 1} 个交易日",
        "- 说明: 这是 2026 年股吧短窗支线，和 2025 主论文线没有时间重叠，不能直接替代主结果。",
        "",
        "## 总体结果",
        metrics_df.to_markdown(index=False),
        "",
        "## 关键结论",
        f"- 当前最强模型: `{best_row['model_id']}`，macro-F1={best_row['macro_f1']:.4f}，accuracy={best_row['accuracy']:.4f}。",
        f"- 价格基线 `g1_price_lr` macro-F1={price_row['macro_f1']:.4f}。",
        f"- 纯舆情文本 `g3_guba_text_lr` macro-F1={text_row['macro_f1']:.4f}。",
    ]
    if best_row["model_id"] != "g1_price_lr":
        lines.append(
            f"- 相对价格基线的 macro-F1 提升: {best_row['macro_f1'] - price_row['macro_f1']:+.4f}。"
        )
    else:
        lines.append(
            f"- 当前可复现设置下，加入股吧舆情未能稳定超过价格基线；最接近的舆情融合模型差值为 "
            f"{metrics_df[metrics_df['model_id'] != 'g1_price_lr']['macro_f1'].max() - price_row['macro_f1']:+.4f}。"
        )
    lines.extend(
        [
            "",
            "## 每折结果均值",
            fold_metrics_df.groupby("model_id")[["accuracy", "macro_f1", "balanced_accuracy"]]
            .mean()
            .reset_index()
            .sort_values("macro_f1", ascending=False)
            .round(4)
            .to_markdown(index=False),
            "",
        ]
    )

    (outdir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    outdir = ensure_dir(args.output_dir)

    samples, prices = load_inputs(args.sample_path, args.price_master_path)
    df, price_cols, meta_cols = build_master_frame(samples, prices)
    df.to_csv(outdir / "dataset_aggregated.csv", index=False, encoding="utf-8-sig")

    dates = sorted(df["trade_date"].dt.strftime("%Y-%m-%d").unique().tolist())
    if len(dates) <= args.initial_train_days:
        raise ValueError("Not enough trade dates for rolling evaluation.")

    base_models = build_models(
        price_cols=price_cols,
        meta_cols=meta_cols,
        text_ngram_min=args.text_ngram_min,
        text_ngram_max=args.text_ngram_max,
        text_min_df=args.text_min_df,
        text_max_features=args.text_max_features,
        price_c=args.price_c,
        meta_c=args.meta_c,
        text_c=args.text_c,
    )

    all_rows = []
    all_probs: Dict[str, List[np.ndarray]] = {
        "g0_majority": [],
        "g1_price_lr": [],
        "g2_guba_meta_lr": [],
        "g3_guba_text_lr": [],
        "g4_price_meta_lr": [],
        "g5_price_text_weight_fuse": [],
        "g6_price_text_cond_gate": [],
    }
    fold_records = []
    weight_records = []

    for test_date_str in dates[args.initial_train_days :]:
        test_date = pd.Timestamp(test_date_str)
        train_full = df[df["trade_date"] < test_date].copy()
        test_df = df[df["trade_date"] == test_date].copy()
        train_dates = sorted(train_full["trade_date"].dt.strftime("%Y-%m-%d").unique().tolist())
        val_date = pd.Timestamp(train_dates[-1])
        train_df = train_full[train_full["trade_date"] < val_date].copy()
        val_df = train_full[train_full["trade_date"] == val_date].copy()

        y_train = train_df["label_id"].to_numpy(dtype=np.int64)
        y_val = val_df["label_id"].to_numpy(dtype=np.int64)
        y_train_full = train_full["label_id"].to_numpy(dtype=np.int64)
        y_test = test_df["label_id"].to_numpy(dtype=np.int64)

        all_rows.append(test_df.copy())

        majority_id = int(pd.Series(y_train_full).value_counts().idxmax())
        major_probs = np.zeros((len(test_df), 3), dtype=np.float64)
        major_probs[:, majority_id] = 1.0
        all_probs["g0_majority"].append(major_probs)
        fold_records.append(
            {
                "fold_test_date": test_date_str,
                "model_id": "g0_majority",
                **compute_metrics(y_test, major_probs.argmax(axis=1)),
                "train_rows": int(len(train_full)),
                "val_rows": int(len(val_df)),
                "test_rows": int(len(test_df)),
            }
        )

        val_probs: Dict[str, np.ndarray] = {}
        test_probs: Dict[str, np.ndarray] = {}

        for model_id, model in base_models.items():
            val_model = clone(model)
            val_model.fit(train_df, y_train)
            val_probs[model_id] = val_model.predict_proba(val_df)

            full_model = clone(model)
            full_model.fit(train_full, y_train_full)
            test_probs[model_id] = full_model.predict_proba(test_df)
            all_probs[model_id].append(test_probs[model_id])
            fold_records.append(
                {
                    "fold_test_date": test_date_str,
                    "model_id": model_id,
                    **compute_metrics(y_test, test_probs[model_id].argmax(axis=1)),
                    "train_rows": int(len(train_full)),
                    "val_rows": int(len(val_df)),
                    "test_rows": int(len(test_df)),
                }
            )

        weight_text = search_weight_fusion(
            val_price_probs=val_probs["g1_price_lr"],
            val_text_probs=val_probs["g3_guba_text_lr"],
            y_val=y_val,
        )
        fuse_probs = (1.0 - weight_text) * test_probs["g1_price_lr"] + weight_text * test_probs["g3_guba_text_lr"]
        all_probs["g5_price_text_weight_fuse"].append(fuse_probs)
        fold_records.append(
            {
                "fold_test_date": test_date_str,
                "model_id": "g5_price_text_weight_fuse",
                **compute_metrics(y_test, fuse_probs.argmax(axis=1)),
                "train_rows": int(len(train_full)),
                "val_rows": int(len(val_df)),
                "test_rows": int(len(test_df)),
            }
        )

        count_thr, conf_thr, alpha = search_conditional_gate(
            val_price_probs=val_probs["g1_price_lr"],
            val_text_probs=val_probs["g3_guba_text_lr"],
            val_count_log=val_df["guba_count_log"].to_numpy(dtype=np.float64),
            y_val=y_val,
        )
        test_cond_probs = test_probs["g1_price_lr"].copy()
        test_conf = test_probs["g3_guba_text_lr"].max(axis=1)
        test_mask = (test_df["guba_count_log"].to_numpy(dtype=np.float64) >= count_thr) & (test_conf >= conf_thr)
        test_cond_probs[test_mask] = (1.0 - alpha) * test_probs["g1_price_lr"][test_mask] + alpha * test_probs["g3_guba_text_lr"][test_mask]
        all_probs["g6_price_text_cond_gate"].append(test_cond_probs)
        fold_records.append(
            {
                "fold_test_date": test_date_str,
                "model_id": "g6_price_text_cond_gate",
                **compute_metrics(y_test, test_cond_probs.argmax(axis=1)),
                "train_rows": int(len(train_full)),
                "val_rows": int(len(val_df)),
                "test_rows": int(len(test_df)),
            }
        )
        weight_records.append(
            {
                "fold_test_date": test_date_str,
                "weight_text": float(weight_text),
                "gate_count_thr": float(count_thr),
                "gate_conf_thr": float(conf_thr),
                "gate_alpha": float(alpha),
                "gate_hit_test": int(test_mask.sum()),
            }
        )

    all_rows_df = pd.concat(all_rows, ignore_index=True)
    fold_metrics_df = pd.DataFrame(fold_records)
    weight_records_df = pd.DataFrame(weight_records)
    fold_metrics_df.to_csv(outdir / "fold_metrics.csv", index=False, encoding="utf-8-sig")
    weight_records_df.to_csv(outdir / "weight_records.csv", index=False, encoding="utf-8-sig")

    metrics_rows = []
    for model_id, prob_list in all_probs.items():
        probs = np.vstack(prob_list)
        metrics = save_predictions(model_id, all_rows_df, probs, outdir)
        metrics_rows.append({"model_id": model_id, **metrics})

    metrics_df = pd.DataFrame(metrics_rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)
    metrics_df.to_csv(outdir / "metrics_summary.csv", index=False, encoding="utf-8-sig")
    with open(outdir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(metrics_rows, f, ensure_ascii=False, indent=2)

    config = {
        "sample_path": args.sample_path,
        "price_master_path": args.price_master_path,
        "output_dir": str(outdir),
        "initial_train_days": args.initial_train_days,
        "text_ngram_range": [args.text_ngram_min, args.text_ngram_max],
        "text_min_df": args.text_min_df,
        "text_max_features": args.text_max_features,
        "price_c": args.price_c,
        "meta_c": args.meta_c,
        "text_c": args.text_c,
        "trade_dates": dates,
        "n_samples": int(len(df)),
        "n_stocks": int(df["stock_id"].nunique()),
        "label_distribution": df["label_3c"].value_counts().to_dict(),
    }
    with open(outdir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    render_summary_markdown(args=args, df=df, metrics_df=metrics_df, fold_metrics_df=fold_metrics_df, outdir=outdir)
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
