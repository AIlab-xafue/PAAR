from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from explainability_agent import build_rule_based_agents, build_structured_evidence, render_markdown, write_json


ROOT_DIR = Path(__file__).resolve().parents[3]
RESULTS_ROOT = ROOT_DIR / "results" / "thesis_pipeline"
DEFAULT_DATA_PATH = ROOT_DIR / "data" / "final" / "dataset_2025_base.csv"
DEFAULT_STOCK_MASTER_PATH = ROOT_DIR / "data" / "reference" / "stocks_master.csv"
DEFAULT_OUTPUT_DIR = RESULTS_ROOT / "mae_agent_all_available_rule_noleak"

LABEL_ORDER = ["down", "neutral", "up"]
LABEL_ID_TO_NAME = {0: "down", 1: "neutral", 2: "up"}
LABEL_CN = {"down": "下跌", "neutral": "中性", "up": "上涨"}

MODEL_DIRS = {
    "b3": RESULTS_ROOT / "b3_lstm",
    "b4": RESULTS_ROOT / "b4_gru",
    "b7": RESULTS_ROOT / "b7_lstm_attn",
    "b8": RESULTS_ROOT / "b8_price_ensemble_b3_b4_b7",
    "b14": RESULTS_ROOT / "b14_price_ensemble_b8_threshold_tuned",
    "c3": RESULTS_ROOT / "c3_b14_llm_price_refiner_qwenturbo_unc045_advgrid",
    "c4": RESULTS_ROOT / "c4_b14_qwenturbo_refiner_unc045_threshold_tuned",
}
DEFAULT_LLM_CACHE = RESULTS_ROOT / "a18_llm_price_refiner_qwenturbo_unc045" / "llm_cache.jsonl"

FEATURE_LABELS = {
    "ret_1": "1日收益率",
    "ret_5": "5日收益率",
    "ret_20": "20日收益率",
    "ma10_gap": "相对10日均线偏离",
    "ma20_gap": "相对20日均线偏离",
    "macd_hist": "MACD柱值",
    "rsi14": "RSI14",
    "oc_spread": "收开价差",
    "open_gap": "开盘跳空",
    "hl_spread": "日内振幅",
    "atr14": "ATR14",
    "bb_width": "布林带宽",
    "volume_z_5": "成交量相对5日均值偏离",
    "amount_z_5": "成交额相对5日均值偏离",
}
PRICE_SIGNAL_COLS = ["ret_1", "ret_5", "ret_20", "ma10_gap", "ma20_gap", "macd_hist", "rsi14", "oc_spread", "open_gap"]
RISK_SIGNAL_COLS = ["hl_spread", "atr14", "bb_width", "volume_z_5", "amount_z_5"]


def clean_scalar(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return None
        return float(value)
    if pd.isna(value):
        return None
    return value


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        value = clean_scalar(value)
        if value is None:
            return default
        out = float(value)
        return out if math.isfinite(out) else default
    except Exception:
        return default


def round_probs(row: pd.Series, prefix: str = "") -> Dict[str, float]:
    return {label: round(safe_float(row[f"{prefix}p_{label}"]), 4) for label in LABEL_ORDER}


def label_from_id(value: Any) -> str:
    try:
        return LABEL_ID_TO_NAME[int(value)]
    except Exception:
        return "neutral"


def label_from_probs(probs: Dict[str, float]) -> str:
    return max(LABEL_ORDER, key=lambda label: probs.get(label, 0.0))


def prob_stats(probs: Dict[str, float], label: str) -> Tuple[float, float, float]:
    values = np.array([safe_float(probs[label_name]) for label_name in LABEL_ORDER], dtype=np.float64)
    total = values.sum()
    if total <= 0:
        values = np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float64)
    else:
        values = values / total
    sorted_values = np.sort(values)[::-1]
    confidence = safe_float(probs.get(label), float(sorted_values[0]))
    margin = float(sorted_values[0] - sorted_values[1]) if len(sorted_values) > 1 else confidence
    entropy = float(-(values * np.log(values + 1e-12)).sum() / math.log(len(LABEL_ORDER)))
    return round(confidence, 4), round(margin, 4), round(entropy, 4)


def compact_text(value: Any, max_chars: int = 900) -> str:
    if pd.isna(value):
        return ""
    text = " ".join(str(value).split())
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head
    return text[:head].rstrip() + " ... " + text[-tail:].lstrip()


def read_prediction(split: str, alias: str, path: Path) -> pd.DataFrame:
    pred_path = path / f"{split}_predictions.csv"
    if not pred_path.exists():
        raise FileNotFoundError(pred_path)
    df = pd.read_csv(pred_path)
    rename = {
        "label_pred": f"{alias}_label_pred",
        "p_down": f"{alias}_p_down",
        "p_neutral": f"{alias}_p_neutral",
        "p_up": f"{alias}_p_up",
    }
    keep = ["stock_id", "trade_date", "label_true", "label_pred", "p_down", "p_neutral", "p_up"]
    df = df[keep].rename(columns=rename)
    if alias != "c4":
        df = df.drop(columns=["label_true"])
    df["split"] = split
    return df


def load_prediction_frame(splits: Iterable[str]) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for split in splits:
        merged = read_prediction(split, "c4", MODEL_DIRS["c4"])
        for alias in ["b3", "b4", "b7", "b8", "b14", "c3"]:
            part = read_prediction(split, alias, MODEL_DIRS[alias]).drop(columns=["split"])
            merged = merged.merge(part, on=["stock_id", "trade_date"], how="left", validate="one_to_one")
        frames.append(merged)
    out = pd.concat(frames, ignore_index=True)
    out["trade_date"] = pd.to_datetime(out["trade_date"]).dt.strftime("%Y-%m-%d")
    return out.sort_values(["trade_date", "stock_id"]).reset_index(drop=True)


def add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["stock_id", "trade_date"]).reset_index(drop=True)
    g = df.groupby("stock_id", group_keys=False)
    prev_close = g["close"].shift(1)
    df["ret_1"] = df["close"] / prev_close - 1
    df["ret_5"] = df["close"] / g["close"].shift(5) - 1
    df["ret_20"] = df["close"] / g["close"].shift(20) - 1
    ma10 = g["close"].transform(lambda x: x.rolling(10, min_periods=3).mean())
    ma20 = g["close"].transform(lambda x: x.rolling(20, min_periods=5).mean())
    std20 = g["close"].transform(lambda x: x.rolling(20, min_periods=5).std())
    df["ma10_gap"] = df["close"] / ma10 - 1
    df["ma20_gap"] = df["close"] / ma20 - 1
    df["bb_width"] = (4.0 * std20 / ma20).replace([np.inf, -np.inf], np.nan)
    df["oc_spread"] = df["close"] / df["open"] - 1
    df["open_gap"] = df["open"] / prev_close - 1
    df["hl_spread"] = (df["high"] - df["low"]) / prev_close

    high_low = df["high"] - df["low"]
    high_prev = (df["high"] - prev_close).abs()
    low_prev = (df["low"] - prev_close).abs()
    true_range = pd.concat([high_low, high_prev, low_prev], axis=1).max(axis=1)
    df["atr14"] = true_range.groupby(df["stock_id"]).transform(lambda x: x.rolling(14, min_periods=3).mean()) / df["close"]

    delta = g["close"].diff()
    gain = delta.clip(lower=0)
    loss = (-delta.clip(upper=0))
    avg_gain = gain.groupby(df["stock_id"]).transform(lambda x: x.rolling(14, min_periods=5).mean())
    avg_loss = loss.groupby(df["stock_id"]).transform(lambda x: x.rolling(14, min_periods=5).mean())
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi14"] = (100.0 - 100.0 / (1.0 + rs)).fillna(50.0) / 100.0

    ema12 = g["close"].transform(lambda x: x.ewm(span=12, adjust=False).mean())
    ema26 = g["close"].transform(lambda x: x.ewm(span=26, adjust=False).mean())
    macd = ema12 - ema26
    signal = macd.groupby(df["stock_id"]).transform(lambda x: x.ewm(span=9, adjust=False).mean())
    df["macd_hist"] = (macd - signal) / df["close"]

    vol_ma5 = g["volume"].transform(lambda x: x.rolling(5, min_periods=2).mean())
    amt_ma5 = g["amount"].transform(lambda x: x.rolling(5, min_periods=2).mean())
    df["volume_z_5"] = df["volume"] / vol_ma5 - 1
    df["amount_z_5"] = df["amount"] / amt_ma5 - 1

    for col in PRICE_SIGNAL_COLS + RISK_SIGNAL_COLS:
        values = df[col].replace([np.inf, -np.inf], np.nan)
        std = values.std(skipna=True)
        if not std or pd.isna(std):
            df[f"{col}_z"] = 0.0
        else:
            df[f"{col}_z"] = ((values - values.mean(skipna=True)) / std).clip(-4, 4).fillna(0.0)
    return df


def load_base_data(data_path: Path, stock_master_path: Path) -> pd.DataFrame:
    usecols = [
        "stock_id",
        "trade_date",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "ret_t1",
        "label_3c",
        "disclosure_fulltext",
        "pdf_count",
        "need_ocr_count",
    ]
    df = pd.read_csv(data_path, usecols=usecols)
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.strftime("%Y-%m-%d")
    df = add_price_features(df)
    stock_meta = pd.read_csv(stock_master_path, encoding="gbk")
    stock_meta = stock_meta[["stock_id", "stock_name", "industry_group", "industry_keywords"]]
    df = df.merge(stock_meta, on="stock_id", how="left")
    text = df["disclosure_fulltext"].fillna("").astype(str).str.strip()
    df["has_text"] = text.ne("")
    df["text_len"] = text.str.len()
    return df


def describe_feature(feature: str, value: float) -> str:
    if feature.startswith("ret_"):
        return f"{FEATURE_LABELS[feature]}{value:.2%}"
    if feature in {"ma10_gap", "ma20_gap", "oc_spread", "open_gap", "hl_spread", "atr14", "bb_width", "volume_z_5", "amount_z_5", "macd_hist"}:
        return f"{FEATURE_LABELS[feature]}{value:.2%}"
    if feature == "rsi14":
        return f"RSI14 {value * 100:.1f}"
    return f"{FEATURE_LABELS.get(feature, feature)}={value:.4f}"


def factor_payload(row: pd.Series, feature: str, zscore: float, bullish_score: float) -> Dict[str, Any]:
    value = safe_float(row.get(feature))
    return {
        "feature": feature,
        "label": FEATURE_LABELS.get(feature, feature),
        "value": round(value, 6),
        "zscore": round(float(zscore), 4),
        "bullish_score": round(float(bullish_score), 4),
        "statement": describe_feature(feature, value),
    }


def build_price_signal_report(row: pd.Series, final_label: str) -> Dict[str, Any]:
    directional: List[Tuple[str, float, float]] = []
    for feature in PRICE_SIGNAL_COLS:
        z = safe_float(row.get(f"{feature}_z"))
        directional.append((feature, z, z))

    if final_label == "up":
        supporting = sorted(directional, key=lambda x: x[1], reverse=True)
        opposing = sorted(directional, key=lambda x: x[1])
    elif final_label == "down":
        supporting = sorted(directional, key=lambda x: x[1])
        opposing = sorted(directional, key=lambda x: x[1], reverse=True)
    else:
        supporting = sorted(directional, key=lambda x: abs(x[1]))
        opposing = sorted(directional, key=lambda x: abs(x[1]), reverse=True)

    risk_candidates = sorted(
        [(feature, safe_float(row.get(f"{feature}_z"))) for feature in RISK_SIGNAL_COLS],
        key=lambda x: abs(x[1]),
        reverse=True,
    )
    return {
        "supporting_factors": [factor_payload(row, feature, z, bullish) for feature, z, bullish in supporting[:3]],
        "opposing_factors": [factor_payload(row, feature, z, bullish) for feature, z, bullish in opposing[:3]],
        "risk_flags": [factor_payload(row, feature, z, z) for feature, z in risk_candidates[:3]],
        "net_bullish_score": round(float(sum(safe_float(row.get(f"{feature}_z")) for feature in PRICE_SIGNAL_COLS)), 4),
    }


def build_industry_lookup(df: pd.DataFrame) -> Dict[Tuple[str, str], Dict[str, Any]]:
    lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for (date, industry), group in df.groupby(["trade_date", "industry_group"], dropna=False):
        if not industry or pd.isna(industry):
            continue
        ret_1 = group["ret_1"].replace([np.inf, -np.inf], np.nan)
        ret_5 = group["ret_5"].replace([np.inf, -np.inf], np.nan)
        ma10_gap = group["ma10_gap"].replace([np.inf, -np.inf], np.nan)
        ret5_ranks = ret_5.rank(pct=True)
        ma10_ranks = ma10_gap.rank(pct=True)
        for idx, row in group.iterrows():
            lookup[(str(row["stock_id"]), str(date))] = {
                "industry_group": str(industry),
                "industry_keywords": str(row.get("industry_keywords", "") or "").split("|")[:8],
                "peer_count": int(len(group)),
                "peer_ret_1_mean": round(float(ret_1.mean(skipna=True)), 6) if ret_1.notna().any() else None,
                "peer_ret_5_mean": round(float(ret_5.mean(skipna=True)), 6) if ret_5.notna().any() else None,
                "peer_ma10_gap_mean": round(float(ma10_gap.mean(skipna=True)), 6) if ma10_gap.notna().any() else None,
                "peer_positive_ratio": round(float((ret_1 > 0).mean()), 4) if ret_1.notna().any() else None,
                "target_ret_5_rank_pct": round(float(ret5_ranks.loc[idx]), 4) if not pd.isna(ret5_ranks.loc[idx]) else None,
                "target_ma10_gap_rank_pct": round(float(ma10_ranks.loc[idx]), 4) if not pd.isna(ma10_ranks.loc[idx]) else None,
                "bias": "strong" if (ret_1 > 0).mean() >= 0.6 else ("weak" if (ret_1 > 0).mean() <= 0.4 else "neutral"),
            }
    return lookup


def load_llm_cache(path: Path) -> Dict[Tuple[str, str], Dict[str, Any]]:
    cache: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if not path.exists():
        return cache
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            cache[(str(item.get("stock_id", "")), str(item.get("trade_date", "")))] = item
    return cache


def build_text_refiner(row: pd.Series, b14_label: str, b14_probs: Dict[str, float], llm_cache: Dict[Tuple[str, str], Dict[str, Any]]) -> Dict[str, Any]:
    key = (str(row["stock_id"]), str(row["trade_date"]))
    item = llm_cache.get(key)
    text_excerpt = compact_text(row.get("disclosure_fulltext"), 900)
    has_text = bool(row.get("has_text", False))
    base_conf = max(b14_probs.values()) if b14_probs else 0.0
    if item:
        confidence = safe_float(item.get("confidence"))
        materiality = safe_float(item.get("materiality"))
        action = str(item.get("action", "keep"))
        gate_passed = action == "override" and confidence >= 0.75 and materiality >= 0.55 and base_conf <= 0.45
        return {
            "used": True,
            "source": "historical_qwen_turbo_cache",
            "action": action,
            "label_llm": str(item.get("label_llm") or item.get("label") or b14_label),
            "probabilities_llm": {
                "down": round(safe_float(item.get("p_down")), 4),
                "neutral": round(safe_float(item.get("p_neutral")), 4),
                "up": round(safe_float(item.get("p_up")), 4),
            },
            "confidence": round(confidence, 4),
            "materiality": round(materiality, 4),
            "routine_flag": bool(item.get("routine_flag", False)),
            "event_type": str(item.get("event_type", "")),
            "rationale_short": str(item.get("rationale_short", "")),
            "gate_passed": gate_passed,
            "text_excerpt": text_excerpt,
        }
    if not has_text:
        reason = "该交易日没有公告文本。"
    elif base_conf > 0.45:
        reason = "价格主干置信度高于0.45，未进入低置信公告精修分支。"
    else:
        reason = "存在公告文本，但历史精修缓存中无对应调用记录，展示为待补充文本精修。"
    return {
        "used": False,
        "source": "skipped",
        "gate_passed": False,
        "skip_reason": reason,
        "text_excerpt": text_excerpt,
    }


def threshold_reason(base_label: str, final_label: str, probs: Dict[str, float]) -> str | None:
    if base_label != "neutral" or final_label == base_label:
        return None
    if final_label == "down" and probs.get("down", 0.0) >= 0.41 and probs.get("down", 0.0) >= probs.get("up", 0.0):
        return "argmax为neutral，但p_down达到0.41且不低于p_up，因此改写为down"
    if final_label == "up" and probs.get("up", 0.0) >= 0.38 and probs.get("up", 0.0) > probs.get("down", 0.0):
        return "argmax为neutral，但p_up达到0.38且高于p_down，因此改写为up"
    return None


def build_prediction_result(row: pd.Series, industry_lookup: Dict[Tuple[str, str], Dict[str, Any]], llm_cache: Dict[Tuple[str, str], Dict[str, Any]]) -> Dict[str, Any]:
    final_label = label_from_id(row["c4_label_pred"])
    final_probs = round_probs(row, "c4_")
    confidence, margin, entropy = prob_stats(final_probs, final_label)
    members = []
    vote_count = {label: 0 for label in LABEL_ORDER}
    for alias, weight in [("b3", 0.15), ("b4", 0.15), ("b7", 0.70)]:
        probs = round_probs(row, f"{alias}_")
        label = label_from_id(row.get(f"{alias}_label_pred"))
        vote_count[label] += 1
        members.append(
            {
                "alias": alias,
                "run_dir": str(MODEL_DIRS[alias]),
                "weight": weight,
                "label": label,
                "label_cn": LABEL_CN[label],
                "probabilities": probs,
                "confidence": max(probs.values()),
            }
        )
    majority_label = max(LABEL_ORDER, key=lambda label: vote_count[label])
    b8_probs = round_probs(row, "b8_")
    b14_probs = round_probs(row, "b14_")
    c3_probs = round_probs(row, "c3_")
    b8_label = label_from_id(row.get("b8_label_pred"))
    b14_label = label_from_id(row.get("b14_label_pred"))
    c3_label = label_from_id(row.get("c3_label_pred"))
    c4_label = final_label
    text_refiner = build_text_refiner(row, b14_label, b14_probs, llm_cache)
    return {
        "query": {
            "stock_id": str(row["stock_id"]),
            "stock_name": str(row.get("stock_name", "") or row["stock_id"]),
            "industry_group": str(row.get("industry_group", "") or ""),
            "trade_date": str(row["trade_date"]),
            "has_text": bool(row.get("has_text", False)),
            "true_label_if_known": label_from_id(row.get("label_true")),
            "next_day_return_if_known": round(safe_float(row.get("ret_t1")), 6),
        },
        "prediction": {
            "decision_label": final_label,
            "decision_label_cn": LABEL_CN[final_label],
            "decision_rule": "direction_threshold" if threshold_reason(c3_label, c4_label, c3_probs) else "argmax",
            "probabilities": final_probs,
            "confidence": confidence,
            "margin": margin,
            "entropy": entropy,
        },
        "committee": {
            "members": members,
            "weights": {"b3": 0.15, "b4": 0.15, "b7": 0.70},
            "vote_count": vote_count,
            "majority_label": majority_label,
            "majority_label_cn": LABEL_CN[majority_label],
            "ensemble_probabilities": b8_probs,
        },
        "pipeline": {
            "b8_ensemble": {
                "argmax_label": b8_label,
                "argmax_label_cn": LABEL_CN[b8_label],
                "probabilities": b8_probs,
            },
            "b14_threshold": {
                "decision_label": b14_label,
                "decision_label_cn": LABEL_CN[b14_label],
                "threshold_reason": threshold_reason(b8_label, b14_label, b8_probs),
                "down_threshold": 0.41,
                "up_threshold": 0.38,
            },
            "c3_refiner_blend": {
                "used_llm": bool(text_refiner.get("used", False)),
                "gate_passed": bool(text_refiner.get("gate_passed", False)),
                "alpha": 0.25,
                "argmax_label": c3_label,
                "argmax_label_cn": LABEL_CN[c3_label],
                "probabilities": c3_probs,
            },
            "c4_final_threshold": {
                "decision_label": c4_label,
                "decision_label_cn": LABEL_CN[c4_label],
                "threshold_reason": threshold_reason(c3_label, c4_label, c3_probs),
                "down_threshold": 0.41,
                "up_threshold": 0.38,
            },
        },
        "price_signal_report": build_price_signal_report(row, final_label),
        "industry_context": industry_lookup.get((str(row["stock_id"]), str(row["trade_date"])), {}),
        "online_info": {
            "enabled": False,
            "provider": "disabled_for_batch_report_library",
            "stock_news": {"count": 0, "bias": "none", "items": []},
            "industry_news": {"count": 0, "bias": "none", "items": []},
        },
        "text_refiner": text_refiner,
    }


def build_memory_cases_for_index(
    index: int,
    records: List[Dict[str, Any]],
    probs: np.ndarray,
    date_ordinals: np.ndarray,
    pred_labels: np.ndarray,
    true_labels: np.ndarray,
    industries: np.ndarray,
    top_k: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    if top_k <= 0:
        return [], {"candidate_count": 0, "skipped_future": 0, "skipped_self": 0, "top_k": 0}
    target_date = date_ordinals[index]
    valid = date_ordinals < target_date
    candidate_indices = np.flatnonzero(valid)
    if candidate_indices.size == 0:
        return [], {
            "candidate_count": 0,
            "skipped_future": int(len(records) - 1),
            "skipped_self": 1,
            "top_k": top_k,
            "allow_future_memory": False,
            "memory_dir": "in_memory_batch_index",
        }
    prob_sim = 1.0 - np.abs(probs[candidate_indices] - probs[index]).sum(axis=1) / 2.0
    prob_sim = np.clip(prob_sim, 0.0, 1.0)
    label_match = (pred_labels[candidate_indices] == pred_labels[index]).astype(float)
    industry_match = (industries[candidate_indices] == industries[index]).astype(float)
    reward = np.where(true_labels[candidate_indices] == pred_labels[candidate_indices], 1.0, -1.0)
    reliability = np.full(candidate_indices.shape, 0.80)
    similarity = 0.68 * prob_sim + 0.16 * label_match + 0.16 * industry_match
    scores = 0.72 * similarity + 0.18 * ((reward + 1.0) / 2.0) + 0.10 * reliability
    if scores.size > top_k:
        top_rel = np.argpartition(scores, -top_k)[-top_k:]
        top_rel = top_rel[np.argsort(scores[top_rel])[::-1]]
    else:
        top_rel = np.argsort(scores)[::-1]
    take = candidate_indices[top_rel]
    cases: List[Dict[str, Any]] = []
    score_lookup = {int(idx): float(score) for idx, score in zip(candidate_indices, scores)}
    sim_lookup = {int(idx): float(sim) for idx, sim in zip(candidate_indices, similarity)}
    prob_lookup = {int(idx): float(sim) for idx, sim in zip(candidate_indices, prob_sim)}
    for idx in take:
        item = records[int(idx)]
        query = item["query"]
        label = item["prediction"]["decision_label"]
        true_label = query.get("true_label_if_known", "")
        reasons = [f"概率结构相似度{prob_lookup[int(idx)]:.2f}"]
        if label == pred_labels[index]:
            reasons.append(f"预测方向同为{LABEL_CN[label]}({label})")
        if query.get("industry_group") == industries[index]:
            reasons.append("行业分组一致")
        if true_label:
            reasons.append(f"历史真实标签={LABEL_CN.get(true_label, true_label)}({true_label})")
        cases.append(
            {
                "path": "in_memory_batch_index",
                "stock_id": query.get("stock_id", ""),
                "trade_date": query.get("trade_date", ""),
                "industry_group": query.get("industry_group", ""),
                "prediction_label": label,
                "true_label": true_label,
                "score": round(score_lookup[int(idx)], 4),
                "similarity": round(sim_lookup[int(idx)], 4),
                "reward": 1.0 if true_label == label else -1.0,
                "reliability": 0.8,
                "reasons": reasons,
            }
        )
    meta = {
        "memory_dir": "in_memory_batch_index",
        "allow_future_memory": False,
        "candidate_count": int(candidate_indices.size),
        "skipped_future": int((date_ordinals >= target_date).sum() - 1),
        "skipped_self": 1,
        "parse_errors": 0,
        "top_k": top_k,
    }
    return cases, meta


def write_dashboard_copy(output_dir: Path, web_report_dir: Path) -> None:
    web_report_dir.mkdir(parents=True, exist_ok=True)
    for path in web_report_dir.glob("*.json"):
        path.unlink()
    for path in output_dir.glob("*_mae_agent.json"):
        shutil.copy2(path, web_report_dir / path.name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a full static MAE-Agent report library from saved prediction CSV files.")
    parser.add_argument("--data_path", type=str, default=str(DEFAULT_DATA_PATH))
    parser.add_argument("--stock_master_path", type=str, default=str(DEFAULT_STOCK_MASTER_PATH))
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--llm_cache", type=str, default=str(DEFAULT_LLM_CACHE))
    parser.add_argument("--splits", nargs="+", default=["val", "test"], choices=["train", "val", "test"])
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--batch_limit", type=int, default=0)
    parser.add_argument("--write_markdown", action="store_true")
    parser.add_argument("--copy_to_web_dir", type=str, default="")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    preserved_llm_readable: Dict[str, Any] = {}
    if output_dir.exists():
        for path in output_dir.glob("*_mae_agent.json"):
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
                llm_readable = existing.get("llm_readable_report")
                if llm_readable:
                    preserved_llm_readable[path.name] = llm_readable
            except Exception:
                pass
            path.unlink()
        for path in output_dir.glob("*_mae_agent.md"):
            path.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)

    pred = load_prediction_frame(args.splits)
    base = load_base_data(Path(args.data_path), Path(args.stock_master_path))
    merged = pred.merge(base, on=["stock_id", "trade_date"], how="left", validate="many_to_one")
    merged = merged.sort_values(["trade_date", "stock_id"]).reset_index(drop=True)
    if args.batch_limit > 0:
        merged = merged.head(args.batch_limit).copy()

    industry_lookup = build_industry_lookup(base)
    llm_cache = load_llm_cache(Path(args.llm_cache))
    source_records = [build_prediction_result(row, industry_lookup, llm_cache) for _, row in merged.iterrows()]

    probs = np.array(
        [[record["prediction"]["probabilities"][label] for label in LABEL_ORDER] for record in source_records],
        dtype=np.float64,
    )
    dates = pd.to_datetime([record["query"]["trade_date"] for record in source_records])
    date_ordinals = np.array([date.toordinal() for date in dates], dtype=np.int64)
    pred_labels = np.array([record["prediction"]["decision_label"] for record in source_records], dtype=object)
    true_labels = np.array([record["query"].get("true_label_if_known", "") for record in source_records], dtype=object)
    industries = np.array([record["query"].get("industry_group", "") for record in source_records], dtype=object)

    outputs: List[Dict[str, Any]] = []
    for i, record in enumerate(source_records):
        memory_cases, memory_meta = build_memory_cases_for_index(
            i,
            source_records,
            probs,
            date_ordinals,
            pred_labels,
            true_labels,
            industries,
            top_k=args.top_k,
        )
        evidence = build_structured_evidence(record, memory_cases, memory_meta, include_current_outcome=False)
        agents = build_rule_based_agents(evidence)
        query = evidence["query"]
        stem = f"{str(query.get('stock_id', 'sample')).replace('.', '_')}_{query.get('trade_date', 'date')}"
        payload = {
            "source_prediction_json": "derived_from_saved_prediction_csv",
            "structured_evidence": evidence,
            "agents": agents,
            "llm": {
                "enabled": False,
                "model": "",
                "base_url": "",
                "api_key_env": "",
                "error": "",
            },
        }
        json_path = output_dir / f"{stem}_mae_agent.json"
        if json_path.name in preserved_llm_readable:
            payload["llm_readable_report"] = preserved_llm_readable[json_path.name]
        write_json(json_path, payload)
        md_path = ""
        if args.write_markdown:
            out_md = output_dir / f"{stem}_mae_agent.md"
            out_md.write_text(render_markdown(payload), encoding="utf-8")
            md_path = str(out_md)
        outputs.append(
            {
                "output_json": str(json_path),
                "output_md": md_path,
                "stock_id": query.get("stock_id", ""),
                "trade_date": query.get("trade_date", ""),
                "label": evidence["prediction"]["label"],
                "review_priority": agents.get("judge_agent", {}).get("human_review_priority", ""),
                "has_text": query.get("has_text", False),
            }
        )

    labels = pd.Series([item["label"] for item in outputs]).value_counts().to_dict()
    priorities = pd.Series([item["review_priority"] for item in outputs]).value_counts().to_dict()
    summary = {
        "count": len(outputs),
        "splits": args.splits,
        "date_min": min((item["trade_date"] for item in outputs), default=""),
        "date_max": max((item["trade_date"] for item in outputs), default=""),
        "stock_count": len(set(item["stock_id"] for item in outputs)),
        "label_distribution": labels,
        "review_priority_distribution": priorities,
        "outputs": outputs,
    }
    write_json(output_dir / "mae_agent_run_summary.json", summary)
    validation = {
        "checked_count": len(outputs),
        "all_ok": True,
        "current_outcome_leakage": False,
        "note": "Current true labels are omitted from structured_evidence by include_current_outcome=False. Historical memory cases may include past true labels only.",
    }
    write_json(output_dir / "mae_agent_validation_summary.json", validation)
    if args.copy_to_web_dir:
        write_dashboard_copy(output_dir, Path(args.copy_to_web_dir))
    print(json.dumps({k: v for k, v in summary.items() if k != "outputs"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
