from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List


ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_REPORT_DIR = ROOT_DIR / "results" / "thesis_pipeline" / "mae_agent_all_available_rule_noleak"

LABEL_CN = {"down": "下跌", "neutral": "中性", "up": "上涨"}


def read_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def clean_text(value: Any, max_chars: int = 700) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars // 2].rstrip() + " ... " + text[-max_chars // 2 :].lstrip()


def compact_report(report: Dict[str, Any]) -> Dict[str, Any]:
    evidence = report.get("structured_evidence", {})
    query = evidence.get("query", {})
    prediction = evidence.get("prediction", {})
    price = evidence.get("price_evidence", {})
    text = evidence.get("text_evidence", {})
    industry = evidence.get("industry_evidence", {})
    trace = evidence.get("model_trace", {})
    agents = report.get("agents", {})
    judge = agents.get("judge_agent", {})
    memory = evidence.get("memory", {}).get("cases", [])[:2]
    return {
        "stock": {
            "stock_id": query.get("stock_id", ""),
            "stock_name": query.get("stock_name", ""),
            "trade_date": query.get("trade_date", ""),
            "industry_group": query.get("industry_group", ""),
            "has_disclosure_text": query.get("has_text", False),
        },
        "prediction": {
            "label": prediction.get("label", ""),
            "label_cn": LABEL_CN.get(prediction.get("label", ""), prediction.get("label_cn", "")),
            "probabilities": prediction.get("probabilities", {}),
            "confidence": prediction.get("confidence"),
            "margin": prediction.get("margin"),
            "entropy": prediction.get("entropy"),
        },
        "model_path": {
            "expert_agreement": price.get("expert_agreement", ""),
            "committee_labels": price.get("committee_labels", []),
            "b8_label": trace.get("b8_label", ""),
            "b14_label": trace.get("b14_label", ""),
            "b14_threshold_reason": trace.get("b14_threshold_reason"),
            "c3_used_llm": trace.get("c3_used_llm", False),
            "c3_gate_passed": trace.get("c3_gate_passed", False),
            "c4_label": trace.get("c4_label", ""),
            "c4_threshold_reason": trace.get("c4_threshold_reason"),
        },
        "price_evidence": {
            "supporting_factors": price.get("supporting_factors", [])[:4],
            "opposing_factors": price.get("opposing_factors", [])[:4],
            "risk_flags": price.get("risk_flags", [])[:4],
            "net_bullish_score": price.get("net_bullish_score"),
        },
        "disclosure_evidence": {
            "used": text.get("used", False),
            "gate_passed": text.get("gate_passed", False),
            "action": text.get("action", ""),
            "event_type": text.get("event_type", ""),
            "confidence": text.get("confidence"),
            "materiality": text.get("materiality"),
            "skip_reason": text.get("skip_reason", ""),
            "rationale_short": text.get("rationale_short", ""),
            "text_excerpt": clean_text(text.get("text_excerpt", ""), 500),
        },
        "industry_context": {
            "industry_group": industry.get("industry_group", ""),
            "peer_count": industry.get("peer_count"),
            "peer_ret_1_mean": industry.get("peer_ret_1_mean"),
            "peer_ret_5_mean": industry.get("peer_ret_5_mean"),
            "peer_positive_ratio": industry.get("peer_positive_ratio"),
            "bias": industry.get("bias", ""),
        },
        "history_memory": [
            {
                "stock_id": item.get("stock_id", ""),
                "trade_date": item.get("trade_date", ""),
                "prediction_label": item.get("prediction_label", ""),
                "true_label": item.get("true_label", ""),
                "reasons": item.get("reasons", [])[:3],
            }
            for item in memory
        ],
        "existing_audit": {
            "review_priority": judge.get("human_review_priority", ""),
            "reliability_score": judge.get("reliability_score"),
            "caution_notes": judge.get("caution_notes", [])[:3],
        },
    }


SYSTEM_PROMPT = """你是一个面向A股短线方向预测的解释报告写作者。
你的读者不是量化工程师，而是答辩老师、普通投资者和有基础金融常识的散户。
你只能使用输入JSON里的证据，不能编造公司基本面、新闻、政策或未来走势。
你的目标是把模型输出解释得“专业但接地气”：像一位谨慎的投研助理在说明模型为什么这么判断。
不要给买入、卖出、持有等投资建议，不要承诺收益，不要把相关性写成确定因果。
输出必须是JSON，不要Markdown。"""


def build_user_prompt(compact: Dict[str, Any]) -> str:
    schema = {
        "headline": "一句话结论，20字以内，例如：短线偏震荡观望",
        "plain_summary": "一段普通人能看懂的解释，120到180字",
        "key_reasons": ["3到5条主要依据，每条尽量少用模型术语"],
        "risk_notes": ["2到4条风险或反向信号"],
        "what_to_watch": ["2到3条后续复核时应该重点看的信息"],
        "review_suggestion": "一句复核建议，强调用于辅助研判而非投资建议",
    }
    return json.dumps(
        {
            "task": "请基于evidence生成投资者可读的中文解释报告。语言要自然、有金融解释味道，但不能夸大确定性。",
            "required_json_schema": schema,
            "writing_constraints": [
                "不要出现B3、B4、B7、B8、B14、C4等内部编号，除非是在解释模型链路时必须提到。",
                "可以提到均线、RSI、MACD、成交量、公告、同行业表现等普通投资者熟悉的概念。",
                "如果公告信息不足，要明确说明文本侧证据不足。",
                "如果概率接近或风险信号明显，要主动提醒不确定性。",
                "不要使用“必然上涨”“确定下跌”“建议买入”等表达。",
            ],
            "evidence": compact,
        },
        ensure_ascii=False,
    )


def parse_json_object(text: str) -> Dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            raise
        return json.loads(match.group(0))


def call_deepseek(
    compact: Dict[str, Any],
    api_key: str,
    model: str,
    base_url: str,
    timeout: float,
    temperature: float,
    max_tokens: int,
    disable_thinking: bool,
) -> Dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(compact)},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    if disable_thinking:
        payload["thinking"] = {"type": "disabled"}
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        if "thinking" in detail and "thinking" in payload:
            payload.pop("thinking", None)
        elif "response_format" in detail:
            payload.pop("response_format", None)
        else:
            raise RuntimeError(f"HTTP {exc.code}: {detail[:500]}") from exc
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    parsed = json.loads(body)
    content = parsed["choices"][0]["message"]["content"]
    report = parse_json_object(content)
    usage = parsed.get("usage", {})
    return {
        "status": "ok",
        "source": "deepseek",
        "model": model,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "usage": usage,
        **report,
    }


def process_one(path: Path, args: argparse.Namespace, api_key: str) -> Dict[str, Any]:
    payload = read_json(path)
    existing = payload.get("llm_readable_report", {})
    if existing.get("status") == "ok" and not args.force:
        return {"path": str(path), "status": "skipped"}
    compact = compact_report(payload)
    last_error = ""
    for model in args.models:
        try:
            llm_report = call_deepseek(
                compact=compact,
                api_key=api_key,
                model=model,
                base_url=args.base_url,
                timeout=args.timeout,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                disable_thinking=args.disable_thinking,
            )
            payload["llm_readable_report"] = llm_report
            write_json(path, payload)
            return {
                "path": str(path),
                "status": "ok",
                "model": model,
                "usage": llm_report.get("usage", {}),
            }
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(args.retry_sleep)
    payload["llm_readable_report"] = {
        "status": "error",
        "source": "deepseek",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "error": last_error,
    }
    write_json(path, payload)
    return {"path": str(path), "status": "error", "error": last_error}


def priority_key(path: Path) -> tuple[int, str]:
    try:
        payload = read_json(path)
        priority = payload.get("agents", {}).get("judge_agent", {}).get("human_review_priority", "")
        order = {"high": 0, "medium": 1, "low": 2}
        return (order.get(priority, 3), path.name)
    except Exception:
        return (4, path.name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate DeepSeek-written investor-readable explanations for MAE-Agent JSON reports.")
    parser.add_argument("--report_dir", type=str, default=str(DEFAULT_REPORT_DIR))
    parser.add_argument("--api_key_env", type=str, default="DEEPSEEK_API_KEY")
    parser.add_argument("--base_url", type=str, default="https://api.deepseek.com")
    parser.add_argument("--models", nargs="+", default=["deepseek-v4-flash", "deepseek-chat"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--temperature", type=float, default=0.35)
    parser.add_argument("--max_tokens", type=int, default=900)
    parser.add_argument("--disable_thinking", action="store_true", default=True)
    parser.add_argument("--retry_sleep", type=float, default=1.5)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--high_priority_first", action="store_true")
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise SystemExit(f"Missing environment variable: {args.api_key_env}")

    paths = sorted(Path(args.report_dir).glob("*_mae_agent.json"))
    if args.high_priority_first:
        paths = sorted(paths, key=priority_key)
    if not args.force:
        paths = [path for path in paths if read_json(path).get("llm_readable_report", {}).get("status") != "ok"]
    if args.limit > 0:
        paths = paths[: args.limit]

    results: List[Dict[str, Any]] = []
    if args.workers <= 1:
        for path in paths:
            results.append(process_one(path, args, api_key))
            print(json.dumps(results[-1], ensure_ascii=False), flush=True)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            future_map = {executor.submit(process_one, path, args, api_key): path for path in paths}
            for future in as_completed(future_map):
                item = future.result()
                results.append(item)
                print(json.dumps(item, ensure_ascii=False), flush=True)

    ok = sum(1 for item in results if item.get("status") == "ok")
    skipped = sum(1 for item in results if item.get("status") == "skipped")
    errors = [item for item in results if item.get("status") == "error"]
    summary = {
        "processed": len(results),
        "ok": ok,
        "skipped": skipped,
        "error": len(errors),
        "report_dir": str(args.report_dir),
        "models": args.models,
    }
    summary_path = Path(args.report_dir) / "llm_readable_generation_summary.json"
    write_json(summary_path, {"summary": summary, "errors": errors[:50]})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
