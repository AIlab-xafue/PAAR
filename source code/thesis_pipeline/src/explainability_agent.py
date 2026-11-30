from __future__ import annotations

import argparse
import json
import math
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - optional runtime dependency
    OpenAI = None


ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_PREDICTION_DIR = ROOT_DIR / "results" / "thesis_pipeline" / "ui_predictions"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "results" / "thesis_pipeline" / "mae_agent_explanations"
LABEL_ORDER = ["down", "neutral", "up"]
LABEL_CN = {"down": "下跌", "neutral": "中性", "up": "上涨"}


def read_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        out = float(value)
        if math.isnan(out) or math.isinf(out):
            return default
        return out
    except (TypeError, ValueError):
        return default


def parse_date(value: Any) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.strptime(str(value)[:10], "%Y-%m-%d")
    except ValueError:
        return None


def compact_text(text: Any, max_chars: int = 500) -> str:
    text = str(text or "")
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head
    return text[:head].rstrip() + " ... " + text[-tail:].lstrip()


def prob_vector(result: Dict[str, Any], key_path: Tuple[str, ...] = ("prediction", "probabilities")) -> np.ndarray:
    node: Any = result
    for key in key_path:
        if not isinstance(node, dict):
            return np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float64)
        node = node.get(key, {})
    return np.array([safe_float(node.get(label), 1 / 3) for label in LABEL_ORDER], dtype=np.float64)


def label_name(label: Any) -> str:
    value = str(label or "").strip().lower()
    return value if value in LABEL_CN else "neutral"


def label_display(label: Any) -> str:
    label = label_name(label)
    return f"{LABEL_CN[label]}({label})"


def similarity_from_probs(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.sum() <= 0:
        a = np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float64)
    else:
        a = a / a.sum()
    if b.sum() <= 0:
        b = np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float64)
    else:
        b = b / b.sum()
    return float(max(0.0, 1.0 - np.abs(a - b).sum() / 2.0))


def result_identity(result: Dict[str, Any]) -> str:
    query = result.get("query", {})
    return f"{query.get('stock_id', '')}|{query.get('trade_date', '')}"


@dataclass
class MemoryCase:
    path: str
    stock_id: str
    trade_date: str
    industry_group: str
    prediction_label: str
    true_label: str
    score: float
    similarity: float
    reward: float
    reliability: float
    reasons: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "stock_id": self.stock_id,
            "trade_date": self.trade_date,
            "industry_group": self.industry_group,
            "prediction_label": self.prediction_label,
            "true_label": self.true_label,
            "score": round(self.score, 4),
            "similarity": round(self.similarity, 4),
            "reward": round(self.reward, 4),
            "reliability": round(self.reliability, 4),
            "reasons": self.reasons,
        }


def build_memory_cases(
    target: Dict[str, Any],
    memory_dir: Path,
    top_k: int = 5,
    allow_future_memory: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    target_id = result_identity(target)
    target_query = target.get("query", {})
    target_date = parse_date(target_query.get("trade_date"))
    target_probs = prob_vector(target)
    target_label = label_name(target.get("prediction", {}).get("decision_label"))
    target_industry = str(target_query.get("industry_group", ""))
    target_event = str(target.get("text_refiner", {}).get("event_type", "")).lower()

    candidates: List[MemoryCase] = []
    skipped_future = 0
    skipped_self = 0
    parse_errors = 0
    for path in sorted(memory_dir.glob("*.json")):
        try:
            item = read_json(path)
        except Exception:
            parse_errors += 1
            continue
        if result_identity(item) == target_id:
            skipped_self += 1
            continue
        query = item.get("query", {})
        item_date = parse_date(query.get("trade_date"))
        if target_date and item_date and item_date >= target_date and not allow_future_memory:
            skipped_future += 1
            continue
        item_probs = prob_vector(item)
        prob_sim = similarity_from_probs(target_probs, item_probs)
        item_label = label_name(item.get("prediction", {}).get("decision_label"))
        true_label = label_name(query.get("true_label_if_known"))
        industry_group = str(query.get("industry_group", ""))
        event_type = str(item.get("text_refiner", {}).get("event_type", "")).lower()

        label_match = 1.0 if item_label == target_label else 0.0
        industry_match = 1.0 if industry_group and industry_group == target_industry else 0.0
        event_match = 1.0 if target_event and event_type and event_type == target_event else 0.0
        reward = 0.0
        if true_label in LABEL_CN:
            reward = 1.0 if true_label == item_label else -1.0
        refiner = item.get("text_refiner", {})
        reliability = 0.45
        reliability += 0.20 if item.get("price_signal_report") else 0.0
        reliability += 0.15 if item.get("industry_context") else 0.0
        reliability += 0.10 if refiner.get("used") else 0.0
        reliability += 0.10 if query.get("true_label_if_known") else 0.0
        reliability = min(1.0, reliability)
        days_penalty = 0.0
        if target_date and item_date:
            days_penalty = min(0.20, abs((target_date - item_date).days) / 365.0 * 0.20)
        similarity = 0.62 * prob_sim + 0.14 * label_match + 0.14 * industry_match + 0.10 * event_match
        score = 0.68 * similarity + 0.18 * ((reward + 1.0) / 2.0) + 0.12 * reliability - 0.02 * days_penalty
        reasons = [f"概率结构相似度={prob_sim:.2f}"]
        if label_match:
            reasons.append(f"预测方向同为{label_display(target_label)}")
        if industry_match:
            reasons.append("行业分组一致")
        if event_match:
            reasons.append(f"事件类型同为{target_event}")
        if true_label in LABEL_CN:
            reasons.append(f"历史真实标签={label_display(true_label)}")
        candidates.append(
            MemoryCase(
                path=str(path),
                stock_id=str(query.get("stock_id", "")),
                trade_date=str(query.get("trade_date", "")),
                industry_group=industry_group,
                prediction_label=item_label,
                true_label=true_label if true_label in LABEL_CN else "",
                score=float(score),
                similarity=float(similarity),
                reward=float(reward),
                reliability=float(reliability),
                reasons=reasons,
            )
        )

    candidates.sort(key=lambda x: x.score, reverse=True)
    meta = {
        "memory_dir": str(memory_dir),
        "allow_future_memory": allow_future_memory,
        "candidate_count": len(candidates),
        "skipped_future": skipped_future,
        "skipped_self": skipped_self,
        "parse_errors": parse_errors,
        "top_k": top_k,
    }
    return [case.to_dict() for case in candidates[:top_k]], meta


def summarize_model_trace(result: Dict[str, Any]) -> Dict[str, Any]:
    prediction = result.get("prediction", {})
    committee = result.get("committee", {})
    pipeline = result.get("pipeline", {})
    members = []
    for member in committee.get("members", []):
        members.append(
            {
                "alias": member.get("alias", ""),
                "weight": safe_float(member.get("weight")),
                "label": label_name(member.get("label")),
                "confidence": round(safe_float(member.get("confidence")), 4),
                "probabilities": member.get("probabilities", {}),
            }
        )
    b14 = pipeline.get("b14_threshold", {})
    c4 = pipeline.get("c4_final_threshold", {})
    c3 = pipeline.get("c3_refiner_blend", {})
    return {
        "final_label": label_name(prediction.get("decision_label")),
        "final_probabilities": prediction.get("probabilities", {}),
        "confidence": safe_float(prediction.get("confidence")),
        "margin": safe_float(prediction.get("margin")),
        "entropy": safe_float(prediction.get("entropy")),
        "committee_members": members,
        "committee_vote_count": committee.get("vote_count", {}),
        "b8_label": label_name(pipeline.get("b8_ensemble", {}).get("argmax_label")),
        "b14_label": label_name(b14.get("decision_label")),
        "b14_threshold_reason": b14.get("threshold_reason"),
        "c3_used_llm": bool(c3.get("used_llm", False)),
        "c3_gate_passed": bool(c3.get("gate_passed", False)),
        "c3_alpha": safe_float(c3.get("alpha")),
        "c4_label": label_name(c4.get("decision_label")),
        "c4_threshold_reason": c4.get("threshold_reason"),
    }


def factor_to_text(factor: Dict[str, Any]) -> str:
    label = str(factor.get("label") or factor.get("feature") or "unknown")
    statement = str(factor.get("statement") or "").strip()
    zscore = safe_float(factor.get("zscore"))
    if statement:
        return f"{label}: {statement} (z={zscore:.2f})"
    value = safe_float(factor.get("value"))
    return f"{label}: value={value:.4f}, z={zscore:.2f}"


def build_structured_evidence(
    result: Dict[str, Any],
    memory_cases: List[Dict[str, Any]],
    memory_meta: Dict[str, Any],
    include_current_outcome: bool = False,
) -> Dict[str, Any]:
    query = result.get("query", {})
    prediction = result.get("prediction", {})
    price_report = result.get("price_signal_report", {})
    text_refiner = result.get("text_refiner", {})
    industry = result.get("industry_context", {})
    online = result.get("online_info", {})
    trace = summarize_model_trace(result)

    committee_labels = [member["label"] for member in trace["committee_members"]]
    unique_labels = sorted(set(committee_labels))
    agreement = "一致" if len(unique_labels) == 1 else "分歧"
    supporting = [factor_to_text(x) for x in price_report.get("supporting_factors", [])[:4]]
    opposing = [factor_to_text(x) for x in price_report.get("opposing_factors", [])[:4]]
    risks = [factor_to_text(x) if isinstance(x, dict) else str(x) for x in price_report.get("risk_flags", [])[:4]]

    llm_status: Dict[str, Any]
    if text_refiner.get("used"):
        llm_status = {
            "used": True,
            "source": text_refiner.get("source", ""),
            "action": text_refiner.get("action", ""),
            "label_llm": label_name(text_refiner.get("label_llm")),
            "confidence": safe_float(text_refiner.get("confidence")),
            "materiality": safe_float(text_refiner.get("materiality")),
            "event_type": text_refiner.get("event_type", ""),
            "routine_flag": bool(text_refiner.get("routine_flag", False)),
            "gate_passed": bool(text_refiner.get("gate_passed", False)),
            "rationale_short": text_refiner.get("rationale_short", ""),
            "text_excerpt": compact_text(text_refiner.get("text_excerpt", ""), 700),
        }
    else:
        llm_status = {
            "used": False,
            "source": text_refiner.get("source", "skipped"),
            "gate_passed": False,
            "skip_reason": text_refiner.get("skip_reason", "未满足低置信公告精修条件或文本缺失"),
            "text_excerpt": compact_text(text_refiner.get("text_excerpt", ""), 500),
        }

    online_brief = {
        "enabled": bool(online.get("enabled", False)),
        "stock_news_count": int(online.get("stock_news", {}).get("count", 0) or 0) if online else 0,
        "stock_news_bias": online.get("stock_news", {}).get("bias", "") if online else "",
        "industry_news_count": int(online.get("industry_news", {}).get("count", 0) or 0) if online else 0,
        "industry_news_bias": online.get("industry_news", {}).get("bias", "") if online else "",
    }
    query_payload = {
            "stock_id": query.get("stock_id", ""),
            "stock_name": query.get("stock_name", ""),
            "trade_date": query.get("trade_date", ""),
            "industry_group": query.get("industry_group", ""),
            "has_text": bool(query.get("has_text", False)),
        }
    if include_current_outcome:
        query_payload["true_label_if_known"] = query.get("true_label_if_known", "")
        query_payload["next_day_return_if_known"] = query.get("next_day_return_if_known")
    return {
        "query": query_payload,
        "prediction": {
            "label": trace["final_label"],
            "label_cn": LABEL_CN[trace["final_label"]],
            "probabilities": prediction.get("probabilities", {}),
            "confidence": round(trace["confidence"], 4),
            "margin": round(trace["margin"], 4),
            "entropy": round(trace["entropy"], 4),
        },
        "model_trace": trace,
        "price_evidence": {
            "expert_agreement": agreement,
            "committee_labels": committee_labels,
            "supporting_factors": supporting,
            "opposing_factors": opposing,
            "risk_flags": risks,
            "net_bullish_score": price_report.get("net_bullish_score"),
        },
        "text_evidence": llm_status,
        "industry_evidence": {
            "industry_group": industry.get("industry_group", ""),
            "peer_count": industry.get("peer_count", 0),
            "peer_ret_1_mean": industry.get("peer_ret_1_mean"),
            "peer_ret_5_mean": industry.get("peer_ret_5_mean"),
            "peer_positive_ratio": industry.get("peer_positive_ratio"),
            "target_ret_5_rank_pct": industry.get("target_ret_5_rank_pct"),
            "bias": industry.get("bias", ""),
        },
        "online_evidence": online_brief,
        "memory": {
            "cases": memory_cases,
            "meta": memory_meta,
        },
    }


def build_rule_based_agents(evidence: Dict[str, Any]) -> Dict[str, Any]:
    prediction = evidence["prediction"]
    model_trace = evidence["model_trace"]
    price = evidence["price_evidence"]
    text = evidence["text_evidence"]
    memory_cases = evidence["memory"]["cases"]

    support = []
    if price["expert_agreement"] == "一致":
        support.append(f"B3/B4/B7 三个价格专家方向一致，均支持 {label_display(prediction['label'])}。")
    else:
        support.append("价格专家之间存在分歧，最终结果主要依赖集成概率与阈值规则。")
    if model_trace.get("b14_threshold_reason"):
        support.append(f"B14 方向阈值触发：{model_trace['b14_threshold_reason']}。")
    if text.get("used") and text.get("gate_passed"):
        support.append("LLM 精修门控命中，文本概率以 25% 权重参与最终融合。")
    elif text.get("used"):
        support.append(f"LLM 已读取公告但门控未通过，action={text.get('action')}，materiality={text.get('materiality'):.2f}。")
    else:
        support.append("样本未进入 LLM 精修分支，解释以价格主干证据为主。")
    support.extend(price.get("supporting_factors") or [])

    opposing = []
    opposing.extend(price.get("opposing_factors") or [])
    if prediction["margin"] < 0.05:
        opposing.append(f"最终概率边际仅 {prediction['margin']:.4f}，方向优势较弱。")
    if prediction["entropy"] > 0.95:
        opposing.append(f"概率熵为 {prediction['entropy']:.4f}，说明三类概率较分散。")
    if text.get("used") and text.get("routine_flag"):
        opposing.append("公告被识别为 routine 或低实质性事件，不宜过度解释为强方向信号。")
    if memory_cases:
        disagree = [case for case in memory_cases if case.get("true_label") and case.get("true_label") != prediction["label"]]
        if disagree:
            opposing.append(f"相似历史案例中存在 {len(disagree)} 个真实方向不同的反例。")

    counterfactual = [
        "若最终最大类别概率与次大类别概率的边际进一步收窄，则该样本应提升人工复核优先级。",
        "若 B14 的 up/down 阈值条件不再满足，则由 neutral 改写为方向类的结论不会成立。",
    ]
    if text.get("used"):
        counterfactual.append("若 LLM 的 confidence 或 materiality 低于门控阈值，则文本分支不应改变价格主干。")
        counterfactual.append("若公告从 material event 被重新判定为 routine event，则文本证据权重应下降。")
    if prediction["label"] == "up":
        counterfactual.append("若 p_up 低于 0.38 或不再高于 p_down，则上涨判断会减弱。")
    elif prediction["label"] == "down":
        counterfactual.append("若 p_down 低于 0.41 或低于 p_up，则下跌判断会减弱。")

    reliability = 0.55
    reliability += 0.12 if price["expert_agreement"] == "一致" else -0.04
    reliability += 0.08 if price.get("supporting_factors") else 0.0
    reliability -= 0.10 if prediction["margin"] < 0.04 else 0.0
    reliability -= 0.08 if prediction["entropy"] > 0.96 else 0.0
    reliability += 0.05 if memory_cases else 0.0
    reliability = max(0.05, min(0.95, reliability))
    review_priority = "high" if reliability < 0.45 or prediction["margin"] < 0.03 else ("medium" if reliability < 0.65 else "low")

    final_explanation = (
        f"当前样本最终预测为{label_display(prediction['label'])}，"
        f"最大概率为 {prediction['confidence']:.4f}，边际为 {prediction['margin']:.4f}。"
        f"价格专家呈现{price['expert_agreement']}状态；"
        f"{'公告精修门控通过' if text.get('gate_passed') else '公告精修未改变最终主干'}。"
        "解释上应同时查看支持证据与反证信号，避免将弱相关公告直接解释为确定性原因。"
    )

    return {
        "explainer_agent": {
            "supporting_evidence": support[:6],
            "primary_reason": support[0] if support else "",
        },
        "adversarial_agent": {
            "opposing_evidence": opposing[:6],
            "conflict_points": [
                item for item in opposing if "边际" in item or "概率熵" in item or "反例" in item
            ][:4],
            "leakage_checks": ["在线资讯仅作为解释层补充，正式实验应确保不越过预测时点。"],
        },
        "counterfactual_agent": {
            "conditions": counterfactual[:6],
        },
        "judge_agent": {
            "final_explanation": final_explanation,
            "reliability_score": round(reliability, 4),
            "human_review_priority": review_priority,
            "caution_notes": opposing[:3],
        },
        "source": "rule_based",
    }


AGENT_SYSTEM_PROMPT = """你是一个严谨的A股短期方向预测可解释性审查器。
你只能使用输入JSON中的结构化证据，不能编造宏观政策、公司基本面或未来行情。
你的任务是模拟四个角色：
1. Explainer Agent：总结支持最终预测的证据；
2. Adversarial Agent：寻找反证、冲突点、过度解释和泄露风险；
3. Counterfactual Agent：给出可能导致预测翻转或门控失效的条件；
4. Judge Agent：综合裁决，生成克制的中文解释报告。
输出必须是JSON对象，不要输出Markdown。"""


def call_llm_agents(
    evidence: Dict[str, Any],
    model: str,
    base_url: str,
    api_key_env: str,
    timeout: float,
) -> Dict[str, Any]:
    if OpenAI is None:
        raise RuntimeError("openai package is not installed")
    api_key = os.environ.get(api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"environment variable {api_key_env} is not set")
    client = OpenAI(api_key=api_key, base_url=base_url)
    payload = {
        "instruction": "请基于证据生成四类Agent输出，保持审慎，不要夸大预测确定性。",
        "required_json_schema": {
            "explainer_agent": {
                "supporting_evidence": ["string"],
                "primary_reason": "string",
            },
            "adversarial_agent": {
                "opposing_evidence": ["string"],
                "conflict_points": ["string"],
                "leakage_checks": ["string"],
            },
            "counterfactual_agent": {
                "conditions": ["string"],
            },
            "judge_agent": {
                "final_explanation": "string",
                "reliability_score": "number from 0 to 1",
                "human_review_priority": "low|medium|high",
                "caution_notes": ["string"],
            },
        },
        "evidence": evidence,
    }
    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        "temperature": 0.1,
        "timeout": timeout,
        "extra_body": {"thinking": {"type": "disabled"}},
    }
    try:
        completion = client.chat.completions.create(
            **kwargs,
            response_format={"type": "json_object"},
        )
    except Exception:
        completion = client.chat.completions.create(**kwargs)
    content = completion.choices[0].message.content or "{}"
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, flags=re.S)
        if not match:
            raise
        parsed = json.loads(match.group(0))
    parsed["source"] = f"llm:{model}"
    return parsed


def render_markdown(result: Dict[str, Any]) -> str:
    evidence = result["structured_evidence"]
    agents = result["agents"]
    query = evidence["query"]
    prediction = evidence["prediction"]
    trace = evidence["model_trace"]
    lines: List[str] = []
    lines.append(f"# MAE-Agent 证据链解释报告")
    lines.append("")
    lines.append(f"- 股票: {query.get('stock_name') or query.get('stock_id')} ({query.get('stock_id')})")
    lines.append(f"- 交易日: {query.get('trade_date')}")
    lines.append(f"- 最终预测: {prediction['label_cn']} ({prediction['label']})")
    lines.append(
        "- 概率: "
        f"down={prediction['probabilities'].get('down', 0):.4f}, "
        f"neutral={prediction['probabilities'].get('neutral', 0):.4f}, "
        f"up={prediction['probabilities'].get('up', 0):.4f}"
    )
    lines.append(f"- 置信度/边际/熵: {prediction['confidence']:.4f} / {prediction['margin']:.4f} / {prediction['entropy']:.4f}")
    lines.append("")
    lines.append("## 模型路径")
    lines.append(f"- B8 标签: {label_display(trace['b8_label'])}")
    lines.append(f"- B14 标签: {label_display(trace['b14_label'])}; 阈值原因: {trace.get('b14_threshold_reason') or '未触发'}")
    lines.append(f"- C3 LLM 使用/门控: {trace['c3_used_llm']} / {trace['c3_gate_passed']}")
    lines.append(f"- C4 标签: {label_display(trace['c4_label'])}; 阈值原因: {trace.get('c4_threshold_reason') or '未触发'}")
    lines.append("")
    lines.append("## 支持证据")
    for item in agents.get("explainer_agent", {}).get("supporting_evidence", []):
        lines.append(f"- {item}")
    lines.append("")
    lines.append("## 反证与风险")
    for item in agents.get("adversarial_agent", {}).get("opposing_evidence", []):
        lines.append(f"- {item}")
    lines.append("")
    lines.append("## 相似历史案例")
    for case in evidence["memory"]["cases"]:
        reasons = "；".join(case.get("reasons", []))
        lines.append(
            f"- {case.get('stock_id')} {case.get('trade_date')}: "
            f"预测={label_display(case.get('prediction_label'))}, "
            f"真实={label_display(case.get('true_label')) if case.get('true_label') else '未知'}, "
            f"score={case.get('score')}; {reasons}"
        )
    if not evidence["memory"]["cases"]:
        lines.append("- 无可用历史记忆案例。")
    lines.append("")
    lines.append("## 反事实条件")
    for item in agents.get("counterfactual_agent", {}).get("conditions", []):
        lines.append(f"- {item}")
    lines.append("")
    judge = agents.get("judge_agent", {})
    lines.append("## 综合裁决")
    lines.append(judge.get("final_explanation", ""))
    lines.append("")
    lines.append(f"- 解释可信度: {judge.get('reliability_score', '')}")
    lines.append(f"- 人工复核优先级: {judge.get('human_review_priority', '')}")
    if judge.get("caution_notes"):
        lines.append("- 风险提示:")
        for note in judge.get("caution_notes", []):
            lines.append(f"  - {note}")
    return "\n".join(lines).rstrip() + "\n"


def analyze_one(
    prediction_json: Path,
    output_dir: Path,
    memory_dir: Path,
    top_k: int,
    use_llm: bool,
    model: str,
    base_url: str,
    api_key_env: str,
    timeout: float,
    allow_future_memory: bool,
    include_current_outcome: bool,
) -> Dict[str, Any]:
    source = read_json(prediction_json)
    memory_cases, memory_meta = build_memory_cases(
        source,
        memory_dir=memory_dir,
        top_k=top_k,
        allow_future_memory=allow_future_memory,
    )
    evidence = build_structured_evidence(
        source,
        memory_cases,
        memory_meta,
        include_current_outcome=include_current_outcome,
    )
    rule_agents = build_rule_based_agents(evidence)
    agents = rule_agents
    llm_error = ""
    if use_llm:
        try:
            llm_agents = call_llm_agents(
                evidence=evidence,
                model=model,
                base_url=base_url,
                api_key_env=api_key_env,
                timeout=timeout,
            )
            agents = merge_agent_outputs(rule_agents, llm_agents)
        except Exception as exc:
            llm_error = f"{type(exc).__name__}: {exc}"
            agents = rule_agents
            agents["llm_error"] = llm_error
    query = evidence["query"]
    stem = f"{str(query.get('stock_id', 'sample')).replace('.', '_')}_{query.get('trade_date', 'date')}"
    payload = {
        "source_prediction_json": str(prediction_json),
        "structured_evidence": evidence,
        "agents": agents,
        "llm": {
            "enabled": use_llm,
            "model": model if use_llm else "",
            "base_url": base_url if use_llm else "",
            "api_key_env": api_key_env if use_llm else "",
            "error": llm_error,
        },
    }
    json_path = output_dir / f"{stem}_mae_agent.json"
    md_path = output_dir / f"{stem}_mae_agent.md"
    write_json(json_path, payload)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_markdown(payload), encoding="utf-8")
    payload["output_json"] = str(json_path)
    payload["output_md"] = str(md_path)
    return payload


def merge_agent_outputs(rule_agents: Dict[str, Any], llm_agents: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(rule_agents)
    for key in ["explainer_agent", "adversarial_agent", "counterfactual_agent", "judge_agent"]:
        if isinstance(llm_agents.get(key), dict):
            merged[key] = llm_agents[key]
    merged["source"] = llm_agents.get("source", "llm")
    return merged


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Post-hoc MAE-Agent evidence-chain explanation for saved prediction JSONs.")
    parser.add_argument("--prediction_json", type=str, default="", help="A saved predict_explainable JSON file.")
    parser.add_argument("--prediction_dir", type=str, default=str(DEFAULT_PREDICTION_DIR), help="Directory of saved prediction JSON files.")
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--memory_dir", type=str, default=str(DEFAULT_PREDICTION_DIR))
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--batch_limit", type=int, default=0, help="If prediction_json is omitted, analyze this many files from prediction_dir.")
    parser.add_argument("--enable_llm_agents", action="store_true")
    parser.add_argument("--api_key_env", type=str, default="DEEPSEEK_API_KEY")
    parser.add_argument("--base_url", type=str, default="https://api.deepseek.com")
    parser.add_argument("--model", type=str, default="deepseek-v4-flash")
    parser.add_argument("--request_timeout", type=float, default=90.0)
    parser.add_argument("--allow_future_memory", action="store_true")
    parser.add_argument(
        "--include_current_outcome",
        action="store_true",
        help="Include current sample true label/next-day return for post-hoc error analysis only. Disabled by default to avoid leakage.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir)
    memory_dir = Path(args.memory_dir)
    if args.prediction_json:
        targets = [Path(args.prediction_json)]
    else:
        all_files = sorted(Path(args.prediction_dir).glob("*.json"))
        targets = all_files[: args.batch_limit] if args.batch_limit > 0 else all_files
    outputs = []
    for path in targets:
        payload = analyze_one(
            prediction_json=path,
            output_dir=output_dir,
            memory_dir=memory_dir,
            top_k=args.top_k,
            use_llm=args.enable_llm_agents,
            model=args.model,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            timeout=args.request_timeout,
            allow_future_memory=args.allow_future_memory,
            include_current_outcome=args.include_current_outcome,
        )
        outputs.append(
            {
                "source": str(path),
                "output_json": payload["output_json"],
                "output_md": payload["output_md"],
                "label": payload["structured_evidence"]["prediction"]["label"],
                "review_priority": payload["agents"].get("judge_agent", {}).get("human_review_priority", ""),
                "llm_error": payload["llm"].get("error", ""),
            }
        )
    summary = {
        "count": len(outputs),
        "outputs": outputs,
    }
    write_json(output_dir / "mae_agent_run_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
