from __future__ import annotations

import argparse
import copy
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - optional at runtime
    OpenAI = None

from common import LABEL_ORDER, clean_text, load_dataset, time_split_by_global_date
from price_baseline_utils import (
    DEEP_SEQUENCE_FEATURE_COLS,
    DEEP_STATIC_NUMERIC_COLS,
    build_price_features,
    build_sequence_array,
    fit_standardizer,
    transform_features,
)
from online_info import EastmoneyNewsSearcher
from train_price_deep_model import build_model, build_stock_mapping


ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_DATA_PATH = ROOT_DIR / "data" / "final" / "dataset_2025_base.csv"
DEFAULT_STOCK_MASTER_PATH = ROOT_DIR / "data" / "reference" / "stocks_master.csv"
DEFAULT_RESULTS_ROOT = ROOT_DIR / "results" / "thesis_pipeline"
DEFAULT_B8_DIR = DEFAULT_RESULTS_ROOT / "b8_price_ensemble_b3_b4_b7"
DEFAULT_B14_DIR = DEFAULT_RESULTS_ROOT / "b14_price_ensemble_b8_threshold_tuned"
DEFAULT_C3_DIR = DEFAULT_RESULTS_ROOT / "c3_b14_llm_price_refiner_qwenturbo_unc045_advgrid"
DEFAULT_C4_DIR = DEFAULT_RESULTS_ROOT / "c4_b14_qwenturbo_refiner_unc045_threshold_tuned"
DEFAULT_A18_DIR = DEFAULT_RESULTS_ROOT / "a18_llm_price_refiner_qwenturbo_unc045"
DEFAULT_ONLINE_CACHE_DIR = DEFAULT_RESULTS_ROOT / "online_info_cache"

LABEL_CN = {"down": "下跌", "neutral": "震荡/中性", "up": "上涨"}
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
PRICE_SIGNAL_COLS = [
    "ret_1",
    "ret_5",
    "ret_20",
    "ma10_gap",
    "ma20_gap",
    "macd_hist",
    "rsi14",
    "oc_spread",
    "open_gap",
]
RISK_SIGNAL_COLS = ["hl_spread", "atr14", "bb_width", "volume_z_5", "amount_z_5"]
EXPLANATION_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "price_evidence": {"type": "array", "items": {"type": "string"}},
        "text_evidence": {"type": "array", "items": {"type": "string"}},
        "online_evidence": {"type": "array", "items": {"type": "string"}},
        "risks": {"type": "array", "items": {"type": "string"}},
        "suggestion": {"type": "string"},
    },
    "required": ["summary", "price_evidence", "text_evidence", "online_evidence", "risks", "suggestion"],
    "additionalProperties": False,
}
EXPLANATION_SYSTEM_PROMPT = (
    "You are an A-share equity research explanation assistant. "
    "You must write the explanation in natural Chinese and keep a financial analyst tone. "
    "Base everything only on the provided structured evidence. Do not invent macro news, policy facts, "
    "industry events, company fundamentals, or market narratives that are not in the input. "
    "Explain the decision as a causal chain, preferably in the style of "
    "'发生了……, therefore……; 行业/价格层面……, therefore……'. "
    "Cover event logic, price logic, industry context, and risk/uncertainty in the summary. "
    "Online information must be treated as a supplementary reference module, not the core judgment summary. "
    "Put any online-news discussion only into the online_evidence field, ordered from highest relevance to lowest relevance. "
    "When evidence is mixed, say so explicitly. "
    "If online titles are provided, convert them into analyst-style reasoning instead of copying headlines mechanically. "
    "The suggestion field must stay research-oriented and must not contain position sizing, stop-loss, "
    "profit promises, or personalized investment instructions. "
    "Output valid JSON only."
)
REFINER_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["keep", "override"]},
        "label": {"type": "string", "enum": ["down", "neutral", "up"]},
        "prob_down": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "prob_neutral": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "prob_up": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "materiality": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "routine_flag": {"type": "boolean"},
        "event_type": {"type": "string"},
        "rationale_short": {"type": "string"},
    },
    "required": [
        "action",
        "label",
        "prob_down",
        "prob_neutral",
        "prob_up",
        "confidence",
        "materiality",
        "routine_flag",
        "event_type",
        "rationale_short",
    ],
    "additionalProperties": False,
}
REFINER_SYSTEM_PROMPT = (
    "You are a strict A-share disclosure refinement analyst. "
    "You are given a strong price-only model prediction and the disclosure text. "
    "Your job is not to re-predict from scratch. Keep the price model unless the disclosure itself contains a clear, "
    "material, near-term directional event strong enough to justify changing the next-trading-day direction. "
    "Routine, procedural, weak, mixed, or low-materiality disclosures should keep the base model. "
    "Override only when the disclosure clearly provides stronger directional evidence than the base model. "
    "Return short structured JSON only."
)


def load_cache(cache_path: Path) -> Dict[str, Dict[str, object]]:
    cache: Dict[str, Dict[str, object]] = {}
    if not cache_path.exists():
        return cache
    with open(cache_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            cache[row["sample_key"]] = row
    return cache


def refiner_normalize_probs(parsed: Dict[str, object]) -> np.ndarray:
    probs = np.array(
        [
            float(parsed.get("prob_down", 0.0)),
            float(parsed.get("prob_neutral", 0.0)),
            float(parsed.get("prob_up", 0.0)),
        ],
        dtype=np.float64,
    )
    probs = np.clip(probs, 1e-6, None)
    probs = probs / probs.sum()
    return probs


def build_input_text(title: str, body: str, max_chars: int) -> str:
    title = clean_text(title)
    body = head_tail_excerpt(body, max_chars=max_chars)
    parts = []
    if title:
        parts.append("[TITLE]\n" + title)
    if body:
        parts.append("[BODY]\n" + body)
    return "\n\n".join(parts).strip()


def sample_key(row: pd.Series) -> str:
    return f"{row['stock_id']}|{pd.to_datetime(row['trade_date']).strftime('%Y-%m-%d')}"


def build_refiner_user_prompt(row: pd.Series) -> str:
    trade_date = pd.to_datetime(row["trade_date"]).strftime("%Y-%m-%d")
    base_probs = f"down={row['p_down']:.4f}, neutral={row['p_neutral']:.4f}, up={row['p_up']:.4f}"
    base_label = LABEL_ORDER[int(np.argmax([row["p_down"], row["p_neutral"], row["p_up"]]))]
    return (
        "Task: decide whether this disclosure should keep or override a strong price-only model.\n"
        "Rules:\n"
        "- keep: disclosure is routine, weak, mixed, low-materiality, or not strong enough to beat the base model\n"
        "- override: disclosure is clearly material and directional for the next trading day\n\n"
        f"stock_id: {row['stock_id']}\n"
        f"trade_date: {trade_date}\n"
        f"base_price_prediction: {base_label}\n"
        f"base_price_probabilities: {base_probs}\n\n"
        f"{row['text_input']}\n\n"
        "Return probabilities for down, neutral, up that sum to 1. "
        "Set action=override only when the disclosure itself gives clear near-term directional evidence. "
        "Use a short event_type such as earnings, forecast, buyback, insider_trade, contract, litigation_penalty, "
        "financing, restructuring, regulatory_approval, governance_routine, dividend, other_material, other_routine. "
        "Keep rationale_short under 40 English words."
    )


def query_one(
    client: OpenAI,
    model: str,
    provider: str,
    prompt_variant: str,
    row: pd.Series,
    timeout: float,
    max_retries: int,
) -> Dict[str, object]:
    del prompt_variant
    last_error = None
    for _ in range(max_retries):
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": REFINER_SYSTEM_PROMPT + " Output must be valid JSON."},
                    {"role": "user", "content": build_refiner_user_prompt(row) + "\nPlease output JSON only."},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "disclosure_refinement",
                        "strict": True,
                        "schema": REFINER_SCHEMA,
                    },
                },
                extra_body={"enable_thinking": False},
                timeout=timeout,
            )
            output_text = completion.choices[0].message.content
            parsed = json.loads(output_text)
            probs = refiner_normalize_probs(parsed)
            label = str(parsed.get("label", "neutral")).strip().lower()
            if label not in {"down", "neutral", "up"}:
                label = LABEL_ORDER[int(probs.argmax())]
            action = str(parsed.get("action", "keep")).strip().lower()
            if action not in {"keep", "override"}:
                action = "keep"
            return {
                "sample_key": sample_key(row),
                "stock_id": row["stock_id"],
                "trade_date": pd.to_datetime(row["trade_date"]).strftime("%Y-%m-%d"),
                "label_true": int(row["label_id"]),
                "base_label": LABEL_ORDER[int(np.argmax([row["p_down"], row["p_neutral"], row["p_up"]]))],
                "action": action,
                "label_llm": label,
                "confidence": float(parsed.get("confidence", float(probs.max()))),
                "materiality": float(parsed.get("materiality", 0.0)),
                "routine_flag": bool(parsed.get("routine_flag", False)),
                "event_type": str(parsed.get("event_type", "")),
                "rationale_short": str(parsed.get("rationale_short", "")),
                "p_down": float(probs[0]),
                "p_neutral": float(probs[1]),
                "p_up": float(probs[2]),
                "raw_output_text": output_text,
                "status": "ok",
            }
        except Exception as exc:
            last_error = str(exc)
    return {
        "sample_key": sample_key(row),
        "stock_id": row["stock_id"],
        "trade_date": pd.to_datetime(row["trade_date"]).strftime("%Y-%m-%d"),
        "label_true": int(row["label_id"]),
        "base_label": LABEL_ORDER[int(np.argmax([row["p_down"], row["p_neutral"], row["p_up"]]))],
        "action": "keep",
        "label_llm": "neutral",
        "confidence": 0.0,
        "materiality": 0.0,
        "routine_flag": False,
        "event_type": "",
        "rationale_short": "",
        "p_down": 1.0 / 3.0,
        "p_neutral": 1.0 / 3.0,
        "p_up": 1.0 / 3.0,
        "raw_output_text": "",
        "status": f"error: {last_error}",
    }


def read_json(path: Path) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def format_pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def format_prob_triplet(probs: np.ndarray) -> Dict[str, float]:
    return {
        "down": round(float(probs[0]), 4),
        "neutral": round(float(probs[1]), 4),
        "up": round(float(probs[2]), 4),
    }


def normalize_probs(probs: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs, dtype=np.float64)
    probs = np.clip(probs, 1e-8, None)
    return probs / probs.sum()


def probability_margin(probs: np.ndarray) -> float:
    ordered = np.sort(np.asarray(probs, dtype=np.float64))
    return float(ordered[-1] - ordered[-2])


def normalized_entropy(probs: np.ndarray) -> float:
    probs = normalize_probs(probs)
    entropy = -(probs * np.log(probs)).sum()
    return float(entropy / np.log(len(probs)))


def head_tail_excerpt(text: str, max_chars: int = 360) -> str:
    text = clean_text(text)
    if not text:
        return ""
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head - 7
    return text[:head] + " [省略] " + text[-tail:]


def label_id_to_name(label_id: int) -> str:
    return LABEL_ORDER[int(label_id)]


def cn_label(label_name: str) -> str:
    return LABEL_CN.get(label_name, label_name)


def apply_direction_threshold_rule(probs: np.ndarray, down_thr: float, up_thr: float) -> Tuple[int, Optional[str]]:
    probs = normalize_probs(probs)
    argmax_label = int(np.argmax(probs))
    if argmax_label != 1:
        return argmax_label, None
    if probs[0] >= down_thr and probs[0] >= probs[2]:
        return 0, "neutral_to_down"
    if probs[2] >= up_thr and probs[2] > probs[0]:
        return 2, "neutral_to_up"
    return 1, None


def value_to_text(col: str, value: float) -> str:
    if col in {"ret_1", "ret_5", "ret_20", "ma10_gap", "ma20_gap", "oc_spread", "open_gap", "hl_spread", "atr14", "bb_width"}:
        return format_pct(value)
    if col in {"volume_z_5", "amount_z_5"}:
        return format_pct(value)
    if col == "rsi14":
        return f"{value * 100:.1f}"
    return f"{value:.4f}"


def directional_score(col: str, row: pd.Series, z_map: Dict[str, float]) -> Optional[float]:
    if col not in row or col not in z_map:
        return None
    z = z_map[col]
    if not np.isfinite(z):
        return None
    if col == "rsi14":
        return float((row[col] - 0.5) / 0.15)
    return float(z)


def signal_phrase(col: str, value: float) -> str:
    label = FEATURE_LABELS[col]
    if col == "ret_1":
        trend = "最新一日价格动量偏强" if value >= 0 else "最新一日价格动量偏弱"
        return f"{label}{value_to_text(col, value)}，{trend}"
    if col == "ret_5":
        trend = "近一周趋势走强" if value >= 0 else "近一周趋势走弱"
        return f"{label}{value_to_text(col, value)}，{trend}"
    if col == "ret_20":
        trend = "中短期趋势偏强" if value >= 0 else "中短期趋势偏弱"
        return f"{label}{value_to_text(col, value)}，{trend}"
    if col == "ma10_gap":
        trend = "股价运行在10日均线上方" if value >= 0 else "股价回到10日均线下方"
        return f"{label}{value_to_text(col, value)}，{trend}"
    if col == "ma20_gap":
        trend = "股价运行在20日均线上方" if value >= 0 else "股价回到20日均线下方"
        return f"{label}{value_to_text(col, value)}，{trend}"
    if col == "macd_hist":
        trend = "趋势动量改善" if value >= 0 else "趋势动量转弱"
        return f"{label}{value_to_text(col, value)}，{trend}"
    if col == "rsi14":
        trend = "短线强弱偏多" if value >= 0.5 else "短线强弱偏空"
        return f"{label}{value_to_text(col, value)}，{trend}"
    if col == "oc_spread":
        trend = "说明收盘强于开盘" if value >= 0 else "说明日内冲高后回落"
        return f"{label}{value_to_text(col, value)}，{trend}"
    if col == "open_gap":
        trend = "说明当日高开" if value >= 0 else "说明当日低开"
        return f"{label}{value_to_text(col, value)}，{trend}"
    return f"{label}{value_to_text(col, value)}"


def build_signal_report(row: pd.Series, z_map: Dict[str, float], decision_label: str) -> Dict[str, object]:
    scored_rows: List[Dict[str, object]] = []
    for col in PRICE_SIGNAL_COLS:
        score = directional_score(col, row, z_map)
        if score is None:
            continue
        scored_rows.append(
            {
                "feature": col,
                "label": FEATURE_LABELS[col],
                "value": float(row[col]),
                "zscore": round(float(z_map[col]), 4),
                "bullish_score": round(float(score), 4),
                "statement": signal_phrase(col, float(row[col])),
            }
        )

    bullish = sorted(scored_rows, key=lambda x: x["bullish_score"], reverse=True)
    bearish = sorted(scored_rows, key=lambda x: x["bullish_score"])

    if decision_label == "up":
        support = [x for x in bullish if x["bullish_score"] > 0][:3]
        oppose = [x for x in bearish if x["bullish_score"] < 0][:2]
    elif decision_label == "down":
        support = [x for x in bearish if x["bullish_score"] < 0][:3]
        oppose = [x for x in bullish if x["bullish_score"] > 0][:2]
    else:
        support = [x for x in bullish if x["bullish_score"] > 0][:2]
        oppose = [x for x in bearish if x["bullish_score"] < 0][:2]

    risks: List[Dict[str, object]] = []
    for col in RISK_SIGNAL_COLS:
        if col not in row or col not in z_map:
            continue
        z = float(z_map[col])
        if not np.isfinite(z) or abs(z) < 1.0:
            continue
        risks.append(
            {
                "feature": col,
                "label": FEATURE_LABELS[col],
                "value": float(row[col]),
                "zscore": round(z, 4),
                "statement": f"{FEATURE_LABELS[col]}{value_to_text(col, float(row[col]))}，偏离历史常态较明显",
            }
        )

    net_score = round(sum(float(x["bullish_score"]) for x in scored_rows), 4)
    return {
        "supporting_factors": support,
        "opposing_factors": oppose,
        "risk_flags": risks[:3],
        "net_bullish_score": net_score,
    }


def build_research_suggestion(decision_label: str, decision_rule: str, probs: np.ndarray) -> str:
    probs = normalize_probs(probs)
    max_prob = float(probs.max())
    margin = probability_margin(probs)
    if decision_rule.startswith("threshold_override"):
        return "这是阈值规则把中性改判成方向性的结果，方向存在但强度并不高，更适合当作关注信号而不是单独交易依据。"
    if decision_label == "up" and max_prob >= 0.55 and margin >= 0.08:
        return "短线信号偏多，但仍需结合次日量价确认，不宜把模型输出当成单独交易依据。"
    if decision_label == "down" and max_prob >= 0.55 and margin >= 0.08:
        return "短线信号偏空，若要使用应重点防范次日继续走弱风险，同时避免把模型结果直接等同于确定性结论。"
    if decision_label == "neutral":
        return "模型更偏向震荡/中性，说明方向边际不强，研究上更适合等待更明确的量价或公告催化。"
    return "当前方向信号存在但优势不大，更适合做辅助判断，不适合脱离其他信息单独决策。"


def event_type_to_cn(event_type: str) -> str:
    mapping = {
        "earnings": "业绩类公告",
        "forecast": "业绩预告/指引",
        "buyback": "回购类公告",
        "insider_trade": "股东或高管增减持",
        "contract": "重大合同",
        "litigation_penalty": "诉讼或处罚",
        "financing": "融资类公告",
        "restructuring": "重组类事项",
        "regulatory_approval": "审批/获批事项",
        "governance_routine": "例行治理事项",
        "dividend": "分红派息",
        "other_material": "其他重要事项",
        "other_routine": "其他例行事项",
    }
    return mapping.get(str(event_type or "").strip().lower(), str(event_type or "").strip() or "未识别事件")


def classify_industry_bias(peer_count: int, ret_5_mean: float, ma10_gap_mean: float, positive_ratio: float) -> str:
    if peer_count <= 1:
        return "sample_small"
    score = 0
    if ret_5_mean >= 0.03:
        score += 1
    elif ret_5_mean <= -0.03:
        score -= 1
    if ma10_gap_mean >= 0.015:
        score += 1
    elif ma10_gap_mean <= -0.015:
        score -= 1
    if positive_ratio >= 0.6:
        score += 1
    elif positive_ratio <= 0.4:
        score -= 1
    if score >= 2:
        return "strong"
    if score == 1:
        return "mild"
    if score == 0:
        return "neutral"
    if score == -1:
        return "weak"
    return "very_weak"


def build_industry_phrase(industry_context: Dict[str, object]) -> str:
    peer_count = int(industry_context.get("peer_count", 0))
    if peer_count <= 1:
        return "行业样本较少，行业横向比较参考价值有限。"
    bias = str(industry_context.get("bias", "neutral"))
    group_name = str(industry_context.get("industry_group", ""))
    ret_5_mean = float(industry_context.get("peer_ret_5_mean", 0.0))
    ma10_gap_mean = float(industry_context.get("peer_ma10_gap_mean", 0.0))
    positive_ratio = float(industry_context.get("peer_positive_ratio", 0.0))
    if bias == "strong":
        return (
            f"同属 {group_name} 的样本股在当日整体偏强，组内平均5日收益率约为{format_pct(ret_5_mean)}，"
            f"约{positive_ratio:.0%}的样本处于短线偏强状态，行业链条对个股形成顺风。"
        )
    if bias == "mild":
        return (
            f"{group_name} 组内短线氛围偏暖，平均5日收益率约为{format_pct(ret_5_mean)}，"
            f"相对10日均线偏离均值约为{format_pct(ma10_gap_mean)}，行业层面对个股有一定支撑。"
        )
    if bias == "weak":
        return (
            f"{group_name} 组内并不强，平均5日收益率约为{format_pct(ret_5_mean)}，"
            f"只有约{positive_ratio:.0%}的样本保持短线偏强，行业层面支撑有限。"
        )
    if bias == "very_weak":
        return (
            f"{group_name} 组内整体偏弱，平均5日收益率约为{format_pct(ret_5_mean)}，"
            f"行业环境对个股更像拖累项而不是助推项。"
        )
    return (
        f"{group_name} 组内表现分化，平均5日收益率约为{format_pct(ret_5_mean)}，"
        f"行业层面没有形成很明确的一边倒信号。"
    )


def build_event_implication(text_refiner: Dict[str, object]) -> str:
    event_type = str(text_refiner.get("event_type", "")).strip().lower()
    label = str(text_refiner.get("label_llm", "")).strip().lower()
    if event_type in {"earnings", "forecast"} and label == "up":
        return "从事件含义看，这更像盈利改善或业绩超预期，对次日情绪通常是正向刺激。"
    if event_type in {"earnings", "forecast"} and label == "down":
        return "从事件含义看，这更像盈利承压或业绩低于预期，对次日情绪通常是负向刺激。"
    if event_type == "regulatory_approval" and label == "up":
        return "从事件性质看，审批/获批进展属于边际利好，容易提升短线风险偏好。"
    if event_type == "insider_trade" and label == "down":
        return "从事件性质看，减持或内部人卖出更容易压制次日风险偏好。"
    if event_type == "buyback" and label == "up":
        return "从事件性质看，回购通常传递管理层态度偏积极，对短线情绪有支撑。"
    if label == "up":
        return "从文本含义看，这条信息更像正向催化，而不是例行披露。"
    if label == "down":
        return "从文本含义看，这条信息更像负向催化，而不是例行披露。"
    return "从文本含义看，这条信息偏中性，更多是辅助解释而不是单独决定方向。"


def online_bias_to_cn(bias: str) -> str:
    mapping = {
        "positive": "偏利多",
        "negative": "偏利空",
        "mixed": "多空交织",
        "neutral": "偏中性",
        "none": "暂无有效信号",
    }
    return mapping.get(str(bias or "").strip().lower(), "偏中性")


def format_online_headline(item: Dict[str, object]) -> str:
    date_text = str(item.get("date", "")).strip()
    source = str(item.get("source", "")).strip()
    title = str(item.get("title", "")).strip()
    if date_text and source:
        return f"{date_text} {source}：{title}"
    if date_text:
        return f"{date_text}：{title}"
    return title


def build_online_bucket_phrase(bucket: Dict[str, object], scope_label: str) -> str:
    count = int(bucket.get("count", 0))
    reference_count = int(bucket.get("reference_count", 0))
    if count <= 0:
        if reference_count > 0:
            return (
                f"{scope_label}在线资讯层抓到{reference_count}条窗口内标题，但与当前标的直接相关性不足，"
                f"因此只保留为浏览参考，不纳入主判断链。"
            )
        return f"{scope_label}在线资讯层没有抓到落在观察窗口内的有效标题，因此这一层不单独改写方向判断。"
    bias_cn = online_bias_to_cn(str(bucket.get("bias", "none")))
    themes = [str(x).strip() for x in bucket.get("top_themes", []) if str(x).strip()]
    theme_text = "、".join(themes[:3]) if themes else "事件跟踪"
    headline_text = "；".join(
        format_online_headline(item)
        for item in list(bucket.get("items", []))[:2]
    )
    return (
        f"{scope_label}在线资讯层筛出{count}条高相关标题，主线集中在{theme_text}，整体语义{bias_cn}。"
        f"{' 代表性标题包括：' + headline_text if headline_text else ''}"
    )


def build_online_lines(online_info: Dict[str, object]) -> List[str]:
    if not online_info.get("enabled"):
        if online_info.get("error"):
            return [f"在线资讯层调用失败，原因是：{online_info['error']}"]
        return ["本次未启用在线资讯层，因此没有额外的新闻/资讯证据。"]
    lines = []
    stock_bucket = online_info.get("stock_news", {})
    industry_bucket = online_info.get("industry_news", {})
    lines.append(build_online_bucket_phrase(stock_bucket, "个股"))
    if industry_bucket:
        lines.append(build_online_bucket_phrase(industry_bucket, "行业"))
    return lines


def build_online_reference_lines(online_info: Dict[str, object]) -> List[str]:
    if not online_info.get("enabled"):
        return []
    stock_bucket = online_info.get("stock_news", {})
    items = list(stock_bucket.get("reference_items", []))
    lines = []
    for item in items[:3]:
        title = str(item.get("title", "")).strip()
        if not title:
            continue
        date_text = str(item.get("date", "")).strip()
        source = str(item.get("source", "")).strip()
        if date_text and source:
            lines.append(f"{date_text} {source}：{title}")
        elif date_text:
            lines.append(f"{date_text}：{title}")
        else:
            lines.append(title)
    return lines


def build_explanation_online_info(online_info: Dict[str, object]) -> Dict[str, object]:
    if not online_info:
        return {}
    cloned = copy.deepcopy(online_info)
    stock_bucket = cloned.get("stock_news", {})
    if isinstance(stock_bucket, dict):
        stock_bucket.pop("reference_items", None)
        stock_bucket.pop("reference_count", None)
    return cloned


def build_finance_narrative(result: Dict[str, object]) -> Dict[str, object]:
    query = result["query"]
    prediction = result["prediction"]
    pipeline = result["pipeline"]
    committee = result["committee"]
    signal_report = result["price_signal_report"]
    text_refiner = result["text_refiner"]
    industry_context = result.get("industry_context", {})
    online_info = result.get("online_info", {})
    decision_cn = prediction["decision_label_cn"]

    event_lines: List[str] = []
    if text_refiner["used"] and text_refiner.get("gate_passed"):
        event_cn = event_type_to_cn(text_refiner.get("event_type", ""))
        event_lines.append(
            f"事件层面，{query['stock_name']}在{query['trade_date']}对应的文本被识别为{event_cn}，"
            f"LLM给出`{text_refiner['action']}`动作、confidence={text_refiner['confidence']:.2f}、materiality={text_refiner['materiality']:.2f}，"
            f"说明这条公告被视为足以影响次日方向的有效催化。"
        )
        event_lines.append(build_event_implication(text_refiner))
    elif query.get("has_text"):
        event_lines.append("事件层面虽然存在公告文本，但它没有通过最终修正门槛，所以结果仍以价格分支判断为主。")
    else:
        event_lines.append("事件层面没有新增公告文本输入，因此这次判断基本由量价结构决定。")

    price_lines: List[str] = []
    if signal_report["supporting_factors"]:
        joined = "；".join(item["statement"] for item in signal_report["supporting_factors"])
        price_lines.append(f"价格层面，支持当前方向的主要信号是：{joined}。")
    if signal_report["opposing_factors"]:
        joined = "；".join(item["statement"] for item in signal_report["opposing_factors"])
        price_lines.append(f"但反方向信号也存在：{joined}。")
    price_lines.append(
        f"模型委员会方面，B3/B4/B7 的投票结果分别为 "
        f"{committee['members'][0]['label_cn']}、{committee['members'][1]['label_cn']}、{committee['members'][2]['label_cn']}，"
        f"B8集成先给出{pipeline['b8_ensemble']['argmax_label_cn']}，最终落在{decision_cn}。"
    )

    industry_lines = [build_industry_phrase(industry_context)]
    online_lines = build_online_lines(online_info)

    risks = []
    risks.append(
        f"当前最大类别概率为{prediction['confidence']:.4f}，边际为{prediction['margin']:.4f}，"
        f"熵值为{prediction['entropy']:.4f}，说明这不是高确定性的单边结论。"
    )
    for item in signal_report["risk_flags"]:
        risks.append(item["statement"])
    if text_refiner["used"] and text_refiner.get("gate_passed") and committee["majority_label"] != prediction["decision_label"]:
        risks.append("价格委员会与文本修正方向并不一致，说明这次结果带有较强的事件驱动色彩，后续持续性仍需观察。")

    summary_parts = []
    summary_parts.extend(event_lines[:1])
    summary_parts.extend(price_lines[:1])
    summary_parts.extend(industry_lines[:1])
    summary = " ".join(summary_parts)

    return {
        "summary": summary,
        "price_evidence": price_lines[:4],
        "text_evidence": event_lines[:3] + industry_lines[:1],
        "online_evidence": online_lines[:3],
        "risks": risks[:4],
        "suggestion": build_research_suggestion(
            prediction["decision_label"],
            prediction["decision_rule"],
            np.array(list(prediction["probabilities"].values()), dtype=np.float64),
        ),
    }


def build_template_narrative(result: Dict[str, object]) -> Dict[str, object]:
    prediction = result["prediction"]
    pipeline = result["pipeline"]
    committee = result["committee"]
    signal_report = result["price_signal_report"]
    text_refiner = result["text_refiner"]
    online_info = result.get("online_info", {})
    decision_label = prediction["decision_label"]

    summary = (
        f"{result['query']['stock_name']}({result['query']['stock_id']})在{result['query']['trade_date']}的"
        f"最终判断为{cn_label(decision_label)}，"
        f"三分类概率为下跌{prediction['probabilities']['down']:.2%}、"
        f"中性{prediction['probabilities']['neutral']:.2%}、"
        f"上涨{prediction['probabilities']['up']:.2%}。"
    )
    if prediction["decision_rule"] != "argmax":
        summary += " 这是在中性为最大概率的前提下，由方向阈值规则改判得到的结果。"

    price_evidence = []
    price_evidence.append(
        f"价格委员会中，B3/B4/B7 的权重分别为 {committee['weights']['b3']:.2f}/{committee['weights']['b4']:.2f}/{committee['weights']['b7']:.2f}。"
    )
    price_evidence.append(
        f"B8集成原始判断为{cn_label(pipeline['b8_ensemble']['argmax_label'])}，"
        f"B14阈值层判断为{cn_label(pipeline['b14_threshold']['decision_label'])}。"
    )
    for item in signal_report["supporting_factors"]:
        price_evidence.append(f"支持因素：{item['statement']}")
    for item in signal_report["opposing_factors"]:
        price_evidence.append(f"对立因素：{item['statement']}")

    text_evidence = []
    if text_refiner["used"]:
        text_evidence.append(
            f"文本修正模块来源为{text_refiner['source']}，LLM给出的动作是{text_refiner['action']}，"
            f"事件类型为{text_refiner['event_type'] or '未标注'}，"
            f"materiality={text_refiner['materiality']:.2f}，confidence={text_refiner['confidence']:.2f}。"
        )
        if text_refiner["gate_passed"]:
            text_evidence.append(
                f"该文本通过了最优链路的修正门槛，因此在C3阶段对价格概率进行了alpha={pipeline['c3_refiner_blend']['alpha']:.2f}的轻量融合。"
            )
        else:
            text_evidence.append("虽然文本被读取，但没有通过最终修正门槛，因此最终结果仍主要由价格分支决定。")
        if text_refiner["rationale_short"]:
            text_evidence.append(f"LLM短解释：{text_refiner['rationale_short']}")
    else:
        text_evidence.append(f"文本修正模块未启用，原因：{text_refiner['skip_reason']}")

    online_evidence = build_online_lines(online_info)

    risks = []
    risks.append(
        f"当前概率边际为{prediction['margin']:.4f}，归一化熵为{prediction['entropy']:.4f}，信号并非高确定性。"
    )
    for item in signal_report["risk_flags"]:
        risks.append(item["statement"])

    return {
        "summary": summary,
        "price_evidence": price_evidence[:5],
        "text_evidence": text_evidence[:4],
        "online_evidence": online_evidence[:3],
        "risks": risks[:4],
        "suggestion": build_research_suggestion(
            decision_label,
            prediction["decision_rule"],
            np.array(list(prediction["probabilities"].values()), dtype=np.float64),
        ),
    }


@dataclass
class ComponentModel:
    alias: str
    run_dir: Path
    weight: float
    args: argparse.Namespace
    model: torch.nn.Module


class ExplainablePredictor:
    def __init__(
        self,
        data_path: Path,
        stock_master_path: Path,
        b8_dir: Path,
        b14_dir: Path,
        c3_dir: Path,
        c4_dir: Path,
        historical_llm_dir: Path,
        online_cache_dir: Path = DEFAULT_ONLINE_CACHE_DIR,
    ) -> None:
        self.data_path = data_path
        self.stock_master_path = stock_master_path
        self.b8_dir = b8_dir
        self.b14_dir = b14_dir
        self.c3_dir = c3_dir
        self.c4_dir = c4_dir
        self.historical_llm_dir = historical_llm_dir
        self.online_cache_dir = online_cache_dir
        self.device = torch.device("cpu")

        self.b8_metrics = read_json(self.b8_dir / "metrics.json")
        self.b14_metrics = read_json(self.b14_dir / "metrics.json")
        self.c3_metrics = read_json(self.c3_dir / "metrics.json")
        self.c4_metrics = read_json(self.c4_dir / "metrics.json")
        self.a18_metrics = read_json(self.historical_llm_dir / "metrics.json")

        self.component_models = self._load_component_models()
        self.df, self.stock_lookup = self._load_dataset_and_metadata()
        self.index_lookup = {
            (row.stock_id, row.trade_date.strftime("%Y-%m-%d")): int(row.Index)
            for row in self.df[["stock_id", "trade_date"]].itertuples()
        }
        self.train_mask = self.df["split"].eq("train").to_numpy()
        self.stock_to_idx, self.stock_idx = build_stock_mapping(self.df)
        self.static_mean, self.static_std = fit_standardizer(self.df, DEEP_STATIC_NUMERIC_COLS, self.train_mask)
        self.seq_mean, self.seq_std = fit_standardizer(self.df, DEEP_SEQUENCE_FEATURE_COLS, self.train_mask)
        self.static_x = transform_features(self.df, DEEP_STATIC_NUMERIC_COLS, self.static_mean, self.static_std)
        self.seq_source = transform_features(self.df, DEEP_SEQUENCE_FEATURE_COLS, self.seq_mean, self.seq_std)
        self.seq_x, self.seq_mask = build_sequence_array(
            self.df,
            self.seq_source,
            self.component_models["b3"].args.seq_len,
        )
        self.historical_llm_cache = load_cache(self.historical_llm_dir / "llm_cache.jsonl")
        self.online_news_searcher = EastmoneyNewsSearcher(self.online_cache_dir)

    def _load_component_models(self) -> Dict[str, ComponentModel]:
        members = self.b8_metrics["member_dirs"]
        weights = self.b8_metrics["best_weights"]
        models: Dict[str, ComponentModel] = {}
        for alias, run_dir_str in members.items():
            run_dir = Path(run_dir_str)
            checkpoint = torch.load(run_dir / "model.pt", map_location="cpu")
            args = argparse.Namespace(**checkpoint["args"])
            model = build_model(
                args,
                static_dim=len(DEEP_STATIC_NUMERIC_COLS),
                seq_dim=len(DEEP_SEQUENCE_FEATURE_COLS),
                n_stocks=100,
            )
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()
            models[alias] = ComponentModel(
                alias=alias,
                run_dir=run_dir,
                weight=float(weights[alias]),
                args=args,
                model=model,
            )
        return models

    def _load_dataset_and_metadata(self) -> Tuple[pd.DataFrame, Dict[str, Dict[str, str]]]:
        df = load_dataset(str(self.data_path))
        df = build_price_features(df)
        split_cfg = next(iter(self.component_models.values())).args
        splits = time_split_by_global_date(df, split_cfg.train_ratio, split_cfg.val_ratio, split_cfg.test_ratio)
        df["split"] = ""
        for split_name, mask in splits.items():
            df.loc[mask, "split"] = split_name
        df = df.sort_values(["stock_id", "trade_date"]).reset_index(drop=True)

        stock_meta_df = pd.read_csv(self.stock_master_path, encoding="gbk")
        stock_lookup = {
            str(row["stock_id"]): {
                "stock_name": str(row.get("stock_name", "")),
                "industry_group": str(row.get("industry_group", "")),
                "exchange": str(row.get("exchange", "")),
                "industry_keywords": str(row.get("industry_keywords", "")),
            }
            for _, row in stock_meta_df.iterrows()
        }
        return df, stock_lookup

    def available_stocks(self) -> List[Dict[str, str]]:
        rows = []
        for stock_id in sorted(self.df["stock_id"].unique().tolist()):
            meta = self.stock_lookup.get(stock_id, {})
            rows.append(
                {
                    "stock_id": stock_id,
                    "stock_name": meta.get("stock_name", ""),
                    "industry_group": meta.get("industry_group", ""),
                }
            )
        return rows

    def _row_tensors(self, row_index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        seq_x = torch.tensor(self.seq_x[row_index : row_index + 1], dtype=torch.float32, device=self.device)
        seq_mask = torch.tensor(self.seq_mask[row_index : row_index + 1], dtype=torch.bool, device=self.device)
        static_x = torch.tensor(self.static_x[row_index : row_index + 1], dtype=torch.float32, device=self.device)
        stock_idx = torch.tensor(self.stock_idx[row_index : row_index + 1], dtype=torch.long, device=self.device)
        return seq_x, seq_mask, static_x, stock_idx

    def _predict_components(self, row_index: int) -> Dict[str, np.ndarray]:
        seq_x, seq_mask, static_x, stock_idx = self._row_tensors(row_index)
        outputs: Dict[str, np.ndarray] = {}
        with torch.no_grad():
            for alias, component in self.component_models.items():
                logits = component.model(seq_x, seq_mask, static_x, stock_idx)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
                outputs[alias] = probs.astype(np.float64)
        return outputs

    def _lookup_row(self, stock_id: str, trade_date: str) -> Tuple[int, pd.Series]:
        norm_date = pd.to_datetime(trade_date).strftime("%Y-%m-%d")
        key = (stock_id, norm_date)
        if key not in self.index_lookup:
            raise KeyError(f"未找到 {stock_id} 在 {norm_date} 的样本。")
        row_index = self.index_lookup[key]
        return row_index, self.df.iloc[row_index].copy()

    def _zscore_map(self, row_index: int) -> Dict[str, float]:
        return {
            col: float(self.static_x[row_index, idx])
            for idx, col in enumerate(DEEP_STATIC_NUMERIC_COLS)
            if np.isfinite(self.static_x[row_index, idx])
        }

    def _industry_snapshot(self, row_index: int, row: pd.Series) -> Dict[str, object]:
        stock_meta = self.stock_lookup.get(str(row["stock_id"]), {})
        industry_group = str(stock_meta.get("industry_group", ""))
        industry_keywords = str(stock_meta.get("industry_keywords", ""))
        if not industry_group:
            return {
                "industry_group": "",
                "industry_keywords": [],
                "peer_count": 0,
                "bias": "neutral",
                "target_ret_5_rank_pct": None,
                "target_ma10_gap_rank_pct": None,
            }

        same_group_ids = [
            stock_id
            for stock_id, meta in self.stock_lookup.items()
            if str(meta.get("industry_group", "")) == industry_group
        ]
        same_day = self.df[
            (self.df["trade_date"] == row["trade_date"]) &
            (self.df["stock_id"].isin(same_group_ids))
        ].copy()
        peer_count = int(len(same_day))
        if peer_count == 0:
            return {
                "industry_group": industry_group,
                "industry_keywords": [x for x in industry_keywords.split("|") if x][:6],
                "peer_count": 0,
                "bias": "neutral",
                "target_ret_5_rank_pct": None,
                "target_ma10_gap_rank_pct": None,
            }

        same_day = same_day.sort_values("stock_id").reset_index(drop=True)
        peer_positive_ratio = float((same_day["ret_5"] > 0).mean())
        target_ret_5_rank_pct = float((same_day["ret_5"] <= float(row["ret_5"])).mean())
        target_ma10_gap_rank_pct = float((same_day["ma10_gap"] <= float(row["ma10_gap"])).mean())
        bias = classify_industry_bias(
            peer_count=peer_count,
            ret_5_mean=float(same_day["ret_5"].mean()),
            ma10_gap_mean=float(same_day["ma10_gap"].mean()),
            positive_ratio=peer_positive_ratio,
        )
        return {
            "industry_group": industry_group,
            "industry_keywords": [x for x in industry_keywords.split("|") if x][:6],
            "peer_count": peer_count,
            "peer_ret_1_mean": round(float(same_day["ret_1"].mean()), 6),
            "peer_ret_5_mean": round(float(same_day["ret_5"].mean()), 6),
            "peer_ma10_gap_mean": round(float(same_day["ma10_gap"].mean()), 6),
            "peer_positive_ratio": round(peer_positive_ratio, 4),
            "target_ret_5_rank_pct": round(target_ret_5_rank_pct, 4),
            "target_ma10_gap_rank_pct": round(target_ma10_gap_rank_pct, 4),
            "bias": bias,
        }

    def _online_info_snapshot(self, row: pd.Series, stock_meta: Dict[str, str], enabled: bool) -> Dict[str, object]:
        if not enabled:
            return {"enabled": False, "source": "disabled"}
        try:
            return self.online_news_searcher.build_context(
                stock_id=str(row["stock_id"]),
                stock_name=str(stock_meta.get("stock_name", "")),
                trade_date=pd.to_datetime(row["trade_date"]).strftime("%Y-%m-%d"),
                industry_group=str(stock_meta.get("industry_group", "")),
                industry_keywords=str(stock_meta.get("industry_keywords", "")),
            )
        except Exception as exc:
            return {
                "enabled": False,
                "source": "error",
                "error": str(exc),
            }

    def _committee_summary(self, component_probs: Dict[str, np.ndarray]) -> Dict[str, object]:
        member_rows = []
        ensemble_probs = np.zeros(3, dtype=np.float64)
        votes: Dict[str, int] = {name: 0 for name in LABEL_ORDER}
        for alias, probs in component_probs.items():
            label_name = label_id_to_name(int(np.argmax(probs)))
            votes[label_name] += 1
            ensemble_probs += self.component_models[alias].weight * probs
            member_rows.append(
                {
                    "alias": alias,
                    "run_dir": str(self.component_models[alias].run_dir),
                    "weight": round(self.component_models[alias].weight, 4),
                    "label": label_name,
                    "label_cn": cn_label(label_name),
                    "probabilities": format_prob_triplet(probs),
                    "confidence": round(float(np.max(probs)), 4),
                }
            )
        ensemble_probs = normalize_probs(ensemble_probs)
        majority_label = max(votes.items(), key=lambda x: x[1])[0]
        return {
            "members": member_rows,
            "weights": {alias: round(model.weight, 4) for alias, model in self.component_models.items()},
            "vote_count": votes,
            "majority_label": majority_label,
            "majority_label_cn": cn_label(majority_label),
            "ensemble_probabilities": format_prob_triplet(ensemble_probs),
        }

    def _historical_or_live_refiner(
        self,
        row: pd.Series,
        base_probs: np.ndarray,
        enable_live_llm_refiner: bool,
        api_key_env: str,
        live_model: str,
        request_timeout: float,
    ) -> Dict[str, object]:
        key = sample_key(row)
        historical = self.historical_llm_cache.get(key)
        base_conf = float(np.max(base_probs))
        has_text = bool(int(row["has_text"]))
        if historical is not None and str(historical.get("status", "")).startswith("ok"):
            result = historical.copy()
            result["source"] = "historical_cache"
            result["used"] = True
            return result
        if not has_text:
            return {"used": False, "source": "skipped", "skip_reason": "该交易日没有公告文本。"}
        if base_conf > float(self.c3_metrics["best_base_conf_max_on_val"]):
            return {
                "used": False,
                "source": "skipped",
                "skip_reason": f"价格基座置信度 {base_conf:.4f} 高于 selective refiner 门槛，不调用文本修正。",
            }
        if not enable_live_llm_refiner:
            return {"used": False, "source": "skipped", "skip_reason": "未开启实时LLM文本修正。"}
        if OpenAI is None:
            return {"used": False, "source": "skipped", "skip_reason": "当前环境未安装 openai 包，无法实时调用文本修正。"}

        api_key = os.environ.get(api_key_env, "")
        if not api_key:
            return {"used": False, "source": "skipped", "skip_reason": f"{api_key_env} 未设置，无法实时调用文本修正。"}

        client = OpenAI(api_key=api_key, base_url=str(self.a18_metrics["base_url"]))
        live_row = row.copy()
        live_row["p_down"] = float(base_probs[0])
        live_row["p_neutral"] = float(base_probs[1])
        live_row["p_up"] = float(base_probs[2])
        live_row["text_input"] = build_input_text(title="", body=str(row["disclosure_fulltext"]), max_chars=800)
        result = query_one(
            client=client,
            model=live_model,
            provider=str(self.a18_metrics["provider"]),
            prompt_variant=str(self.a18_metrics["prompt_variant"]),
            row=live_row,
            timeout=request_timeout,
            max_retries=3,
        )
        result["source"] = "live_api"
        result["used"] = True
        return result

    def _apply_refiner(self, base_probs: np.ndarray, refiner_result: Dict[str, object]) -> Tuple[np.ndarray, bool]:
        probs = normalize_probs(base_probs)
        if not refiner_result.get("used"):
            return probs, False
        action = str(refiner_result.get("action", "keep")).lower()
        confidence = float(refiner_result.get("confidence", 0.0))
        materiality = float(refiner_result.get("materiality", 0.0))
        base_conf = float(np.max(probs))
        gate_passed = (
            action == "override"
            and confidence >= float(self.c3_metrics["best_conf_thr_on_val"])
            and materiality >= float(self.c3_metrics["best_materiality_thr_on_val"])
            and base_conf <= float(self.c3_metrics["best_base_conf_max_on_val"])
        )
        if not gate_passed:
            return probs, False
        llm_probs = normalize_probs(
            np.array(
                [
                    float(refiner_result.get("p_down", 1.0 / 3.0)),
                    float(refiner_result.get("p_neutral", 1.0 / 3.0)),
                    float(refiner_result.get("p_up", 1.0 / 3.0)),
                ],
                dtype=np.float64,
            )
        )
        alpha = float(self.c3_metrics["best_alpha_on_val"])
        blended = normalize_probs((1.0 - alpha) * probs + alpha * llm_probs)
        return blended, True

    def _call_explanation_llm(
        self,
        payload: Dict[str, object],
        api_key_env: str,
        model_name: str,
        request_timeout: float,
    ) -> Optional[Dict[str, object]]:
        if OpenAI is None:
            return None
        api_key = os.environ.get(api_key_env, "")
        if not api_key:
            return None
        try:
            client = OpenAI(api_key=api_key, base_url=str(self.a18_metrics["base_url"]))
            completion = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": EXPLANATION_SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False, indent=2)},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "prediction_explanation",
                        "strict": True,
                        "schema": EXPLANATION_SCHEMA,
                    },
                },
                extra_body={"enable_thinking": False},
                timeout=request_timeout,
            )
            return json.loads(completion.choices[0].message.content)
        except Exception:
            return None

    def predict(
        self,
        stock_id: str,
        trade_date: str,
        enable_live_llm_refiner: bool,
        enable_llm_explanation: bool,
        enable_online_info: bool,
        api_key_env: str,
        live_refiner_model: str,
        explanation_model: str,
        request_timeout: float,
    ) -> Dict[str, object]:
        row_index, row = self._lookup_row(stock_id=stock_id, trade_date=trade_date)
        stock_meta = self.stock_lookup.get(stock_id, {})
        component_probs = self._predict_components(row_index)
        committee = self._committee_summary(component_probs)
        b8_probs = normalize_probs(
            sum(self.component_models[alias].weight * probs for alias, probs in component_probs.items())
        )
        b8_argmax = label_id_to_name(int(np.argmax(b8_probs)))

        b14_label_id, b14_threshold_reason = apply_direction_threshold_rule(
            b8_probs,
            down_thr=float(self.b14_metrics["best_thresholds"]["down_thr"]),
            up_thr=float(self.b14_metrics["best_thresholds"]["up_thr"]),
        )
        b14_label_name = label_id_to_name(b14_label_id)

        refiner_result = self._historical_or_live_refiner(
            row=row,
            base_probs=b8_probs,
            enable_live_llm_refiner=enable_live_llm_refiner,
            api_key_env=api_key_env,
            live_model=live_refiner_model,
            request_timeout=request_timeout,
        )
        c3_probs, gate_passed = self._apply_refiner(b8_probs, refiner_result)
        c3_argmax = label_id_to_name(int(np.argmax(c3_probs)))

        final_label_id, c4_threshold_reason = apply_direction_threshold_rule(
            c3_probs,
            down_thr=float(self.c4_metrics["best_thresholds"]["down_thr"]),
            up_thr=float(self.c4_metrics["best_thresholds"]["up_thr"]),
        )
        final_label_name = label_id_to_name(final_label_id)
        decision_rule = "argmax"
        if c4_threshold_reason is not None:
            decision_rule = f"threshold_override_{label_id_to_name(final_label_id)}"

        z_map = self._zscore_map(row_index)
        signal_report = build_signal_report(row=row, z_map=z_map, decision_label=final_label_name)
        industry_context = self._industry_snapshot(row_index=row_index, row=row)
        online_info = self._online_info_snapshot(row=row, stock_meta=stock_meta, enabled=enable_online_info)

        if refiner_result.get("used"):
            refiner_result["gate_passed"] = bool(gate_passed)
        elif "gate_passed" not in refiner_result:
            refiner_result["gate_passed"] = False

        query_info = {
            "stock_id": stock_id,
            "stock_name": stock_meta.get("stock_name", ""),
            "industry_group": stock_meta.get("industry_group", ""),
            "trade_date": pd.to_datetime(trade_date).strftime("%Y-%m-%d"),
            "has_text": bool(int(row["has_text"])),
            "true_label_if_known": row.get("label_3c", ""),
            "next_day_return_if_known": round(float(row.get("ret_t1", np.nan)), 6) if np.isfinite(row.get("ret_t1", np.nan)) else None,
        }
        prediction_info = {
            "decision_label": final_label_name,
            "decision_label_cn": cn_label(final_label_name),
            "decision_rule": decision_rule,
            "probabilities": format_prob_triplet(c3_probs),
            "confidence": round(float(np.max(c3_probs)), 4),
            "margin": round(probability_margin(c3_probs), 4),
            "entropy": round(normalized_entropy(c3_probs), 4),
        }
        pipeline_info = {
            "b8_ensemble": {
                "argmax_label": b8_argmax,
                "argmax_label_cn": cn_label(b8_argmax),
                "probabilities": format_prob_triplet(b8_probs),
            },
            "b14_threshold": {
                "decision_label": b14_label_name,
                "decision_label_cn": cn_label(b14_label_name),
                "threshold_reason": b14_threshold_reason,
                "down_threshold": float(self.b14_metrics["best_thresholds"]["down_thr"]),
                "up_threshold": float(self.b14_metrics["best_thresholds"]["up_thr"]),
            },
            "c3_refiner_blend": {
                "used_llm": bool(refiner_result.get("used")),
                "gate_passed": bool(gate_passed),
                "alpha": float(self.c3_metrics["best_alpha_on_val"]),
                "argmax_label": c3_argmax,
                "argmax_label_cn": cn_label(c3_argmax),
                "probabilities": format_prob_triplet(c3_probs),
            },
            "c4_final_threshold": {
                "decision_label": final_label_name,
                "decision_label_cn": cn_label(final_label_name),
                "threshold_reason": c4_threshold_reason,
                "down_threshold": float(self.c4_metrics["best_thresholds"]["down_thr"]),
                "up_threshold": float(self.c4_metrics["best_thresholds"]["up_thr"]),
            },
        }

        if refiner_result.get("used"):
            refiner_public = {
                "used": True,
                "source": refiner_result.get("source", ""),
                "action": refiner_result.get("action", ""),
                "label_llm": refiner_result.get("label_llm", ""),
                "label_llm_cn": cn_label(str(refiner_result.get("label_llm", ""))) if refiner_result.get("label_llm") else "",
                "confidence": round(float(refiner_result.get("confidence", 0.0)), 4),
                "materiality": round(float(refiner_result.get("materiality", 0.0)), 4),
                "routine_flag": bool(refiner_result.get("routine_flag", False)),
                "event_type": str(refiner_result.get("event_type", "")),
                "rationale_short": str(refiner_result.get("rationale_short", "")),
                "gate_passed": bool(gate_passed),
                "llm_probabilities": format_prob_triplet(
                    np.array(
                        [
                            float(refiner_result.get("p_down", 1.0 / 3.0)),
                            float(refiner_result.get("p_neutral", 1.0 / 3.0)),
                            float(refiner_result.get("p_up", 1.0 / 3.0)),
                        ],
                        dtype=np.float64,
                    )
                ),
                "text_excerpt": head_tail_excerpt(str(row.get("disclosure_fulltext", ""))),
            }
        else:
            refiner_public = {
                "used": False,
                "source": refiner_result.get("source", "skipped"),
                "gate_passed": False,
                "skip_reason": refiner_result.get("skip_reason", "未调用文本修正。"),
                "text_excerpt": head_tail_excerpt(str(row.get("disclosure_fulltext", ""))),
            }

        result = {
            "query": query_info,
            "prediction": prediction_info,
            "committee": committee,
            "pipeline": pipeline_info,
            "price_signal_report": signal_report,
            "industry_context": industry_context,
            "online_info": online_info,
            "text_refiner": refiner_public,
            "meta": {
                "base_run_dir": str(self.b14_dir),
                "llm_fusion_run_dir": str(self.c3_dir),
                "final_run_dir": str(self.c4_dir),
                "historical_llm_cache_dir": str(self.historical_llm_dir),
                "online_cache_dir": str(self.online_cache_dir),
                "refiner_model": str(self.a18_metrics["model_name"]),
                "explanation_model": explanation_model if enable_llm_explanation else "",
            },
        }

        explanation_payload = {
            "query": query_info,
            "prediction": prediction_info,
            "committee": committee,
            "pipeline": pipeline_info,
            "price_signal_report": signal_report,
            "industry_context": industry_context,
            "online_info": build_explanation_online_info(online_info),
            "text_refiner": refiner_public,
        }
        base_narrative = build_finance_narrative(result)
        narrative = dict(base_narrative)
        if enable_llm_explanation:
            llm_narrative = self._call_explanation_llm(
                payload=explanation_payload,
                api_key_env=api_key_env,
                model_name=explanation_model,
                request_timeout=request_timeout,
            )
            if llm_narrative is not None:
                llm_narrative["summary"] = base_narrative["summary"]
                narrative = llm_narrative
                narrative["source"] = "llm"
            else:
                narrative["source"] = "template_fallback"
        else:
            narrative["source"] = "template"
        result["narrative"] = narrative
        result["narrative"]["suggestion"] = build_research_suggestion(
            final_label_name,
            decision_rule,
            c3_probs,
        )
        return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Single-stock single-day explainable prediction on top of the repo's best pipeline.")
    parser.add_argument("--stock_id", type=str, default="")
    parser.add_argument("--trade_date", type=str, default="")
    parser.add_argument("--data_path", type=str, default=str(DEFAULT_DATA_PATH))
    parser.add_argument("--stock_master_path", type=str, default=str(DEFAULT_STOCK_MASTER_PATH))
    parser.add_argument("--b8_dir", type=str, default=str(DEFAULT_B8_DIR))
    parser.add_argument("--b14_dir", type=str, default=str(DEFAULT_B14_DIR))
    parser.add_argument("--c3_dir", type=str, default=str(DEFAULT_C3_DIR))
    parser.add_argument("--c4_dir", type=str, default=str(DEFAULT_C4_DIR))
    parser.add_argument("--historical_llm_dir", type=str, default=str(DEFAULT_A18_DIR))
    parser.add_argument("--online_cache_dir", type=str, default=str(DEFAULT_ONLINE_CACHE_DIR))
    parser.add_argument("--api_key_env", type=str, default="DASHSCOPE_API_KEY")
    parser.add_argument("--live_refiner_model", type=str, default="qwen-turbo")
    parser.add_argument("--explanation_model", type=str, default="qwen-plus-latest")
    parser.add_argument("--request_timeout", type=float, default=60.0)
    parser.add_argument("--disable_live_llm_refiner", action="store_true")
    parser.add_argument("--disable_llm_explanation", action="store_true")
    parser.add_argument("--disable_online_info", action="store_true")
    parser.add_argument("--list_stocks", action="store_true")
    parser.add_argument("--save_dir", type=str, default="")
    return parser


def render_text_report(result: Dict[str, object]) -> str:
    q = result["query"]
    p = result["prediction"]
    committee = result["committee"]
    pipeline = result["pipeline"]
    industry = result.get("industry_context", {})
    online_info = result.get("online_info", {})
    refiner = result["text_refiner"]
    narrative = result["narrative"]

    lines = []
    lines.append(f"股票: {q['stock_name']} ({q['stock_id']})")
    lines.append(f"日期: {q['trade_date']}")
    lines.append(f"最终判断: {p['decision_label_cn']} ({p['decision_label']})")
    lines.append(
        "三分类概率: "
        f"下跌 {p['probabilities']['down']:.2%} | "
        f"中性 {p['probabilities']['neutral']:.2%} | "
        f"上涨 {p['probabilities']['up']:.2%}"
    )
    lines.append(f"决策方式: {p['decision_rule']}")
    lines.append(f"置信度: {p['confidence']:.4f} | 边际: {p['margin']:.4f} | 熵: {p['entropy']:.4f}")
    lines.append("")
    lines.append("价格委员会:")
    for member in committee["members"]:
        lines.append(
            f"- {member['alias']} 权重={member['weight']:.2f} 判断={member['label_cn']} "
            f"(down={member['probabilities']['down']:.2%}, neutral={member['probabilities']['neutral']:.2%}, up={member['probabilities']['up']:.2%})"
        )
    lines.append(
        f"- B8集成: {pipeline['b8_ensemble']['argmax_label_cn']} | "
        f"B14阈值层: {pipeline['b14_threshold']['decision_label_cn']} | "
        f"C4最终层: {pipeline['c4_final_threshold']['decision_label_cn']}"
    )
    if industry.get("industry_group"):
        lines.append(
            f"- 行业快照: {industry['industry_group']} | peer_count={industry.get('peer_count', 0)} | "
            f"bias={industry.get('bias', 'neutral')}"
        )
    if online_info.get("enabled"):
        lines.append(
            f"- 在线资讯: provider={online_info.get('provider', '')} | "
            f"stock_count={online_info.get('stock_news', {}).get('count', 0)} | "
            f"industry_count={online_info.get('industry_news', {}).get('count', 0)} | "
            f"reference_count={online_info.get('stock_news', {}).get('reference_count', 0)}"
        )
    lines.append("")
    lines.append("解释:")
    lines.append(narrative["summary"])
    if narrative.get("price_evidence"):
        lines.append("价格依据:")
        for item in narrative["price_evidence"]:
            lines.append(f"- {item}")
    if narrative.get("text_evidence"):
        lines.append("文本依据:")
        for item in narrative["text_evidence"]:
            lines.append(f"- {item}")
    if narrative.get("online_evidence"):
        lines.append("资讯参考（不并入主判断）:")
        for item in narrative["online_evidence"]:
            lines.append(f"- {item}")
    reference_lines = build_online_reference_lines(online_info)
    if reference_lines:
        lines.append("窗口新闻参考:")
        for item in reference_lines:
            lines.append(f"- {item}")
    if narrative.get("risks"):
        lines.append("风险提示:")
        for item in narrative["risks"]:
            lines.append(f"- {item}")
    lines.append(f"建议: {narrative['suggestion']}")
    lines.append("")
    lines.append("文本修正模块:")
    if refiner["used"]:
        lines.append(
            f"- source={refiner['source']} | action={refiner['action']} | event_type={refiner['event_type']} | "
            f"confidence={refiner['confidence']:.2f} | materiality={refiner['materiality']:.2f} | gate_passed={refiner['gate_passed']}"
        )
    else:
        lines.append(f"- 未启用，原因: {refiner['skip_reason']}")
    return "\n".join(lines)


def save_outputs(result: Dict[str, object], save_dir: Path) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    stock_id = result["query"]["stock_id"].replace(".", "_")
    trade_date = result["query"]["trade_date"]
    json_path = save_dir / f"{stock_id}_{trade_date}.json"
    txt_path = save_dir / f"{stock_id}_{trade_date}.txt"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    txt_path.write_text(render_text_report(result), encoding="utf-8")


def main() -> None:
    args = build_parser().parse_args()
    predictor = ExplainablePredictor(
        data_path=Path(args.data_path),
        stock_master_path=Path(args.stock_master_path),
        b8_dir=Path(args.b8_dir),
        b14_dir=Path(args.b14_dir),
        c3_dir=Path(args.c3_dir),
        c4_dir=Path(args.c4_dir),
        historical_llm_dir=Path(args.historical_llm_dir),
        online_cache_dir=Path(args.online_cache_dir),
    )

    if args.list_stocks:
        for row in predictor.available_stocks():
            print(f"{row['stock_id']}\t{row['stock_name']}\t{row['industry_group']}")
        return

    if not args.stock_id or not args.trade_date:
        raise SystemExit("必须同时提供 --stock_id 和 --trade_date，或使用 --list_stocks。")

    result = predictor.predict(
        stock_id=args.stock_id.strip(),
        trade_date=args.trade_date.strip(),
        enable_live_llm_refiner=not args.disable_live_llm_refiner,
        enable_llm_explanation=not args.disable_llm_explanation,
        enable_online_info=not args.disable_online_info,
        api_key_env=args.api_key_env,
        live_refiner_model=args.live_refiner_model,
        explanation_model=args.explanation_model,
        request_timeout=args.request_timeout,
    )

    print(render_text_report(result))
    if args.save_dir:
        save_outputs(result, Path(args.save_dir))


if __name__ == "__main__":
    main()
