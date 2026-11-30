from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List


ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_REPORT_DIR = ROOT_DIR / "results" / "thesis_pipeline" / "mae_agent_batch_deepseek_noleak"
WEB_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = WEB_DIR / "data" / "reports-index.js"
DEFAULT_REPORT_OUTPUT_DIR = WEB_DIR / "data" / "reports"


def load_report(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    evidence = payload.get("structured_evidence", {})
    query = evidence.get("query", {})
    report_id = f"{query.get('stock_id', path.stem)}_{query.get('trade_date', '')}".replace(".", "_")
    payload["id"] = report_id
    payload["report_file"] = str(path)
    return payload


def build_data(report_dir: Path) -> List[Dict[str, Any]]:
    reports: List[Dict[str, Any]] = []
    for path in sorted(report_dir.glob("*_mae_agent.json")):
        reports.append(load_report(path))
    return reports


def build_index(report_dir: Path, report_output_dir: Path | None = None) -> List[Dict[str, Any]]:
    reports: List[Dict[str, Any]] = []
    if report_output_dir:
        report_output_dir.mkdir(parents=True, exist_ok=True)
        for old in report_output_dir.glob("*.json"):
            old.unlink()
    for path in sorted(report_dir.glob("*_mae_agent.json")):
        payload = load_report(path)
        evidence = payload.get("structured_evidence", {})
        query = evidence.get("query", {})
        prediction = evidence.get("prediction", {})
        agents = payload.get("agents", {})
        judge = agents.get("judge_agent", {})
        text = evidence.get("text_evidence", {})
        memory = evidence.get("memory", {})
        llm_readable = payload.get("llm_readable_report", {})
        file_name = path.name
        report_url = f"data/reports/{file_name}" if report_output_dir else str(path)
        if report_output_dir:
            shutil.copy2(path, report_output_dir / file_name)
        reports.append(
            {
                "id": payload.get("id", path.stem),
                "report_url": report_url,
                "stock_id": query.get("stock_id", ""),
                "stock_name": query.get("stock_name", ""),
                "trade_date": query.get("trade_date", ""),
                "industry_group": query.get("industry_group", ""),
                "has_text": bool(query.get("has_text", False)),
                "label": prediction.get("label", ""),
                "confidence": prediction.get("confidence"),
                "margin": prediction.get("margin"),
                "entropy": prediction.get("entropy"),
                "review_priority": judge.get("human_review_priority", ""),
                "reliability_score": judge.get("reliability_score"),
                "llm_source": agents.get("source", payload.get("llm", {}).get("model", "")),
                "text_used": bool(text.get("used", False)),
                "text_gate_passed": bool(text.get("gate_passed", False)),
                "memory_case_count": len(memory.get("cases", []) or []),
                "llm_readable_ok": llm_readable.get("status") == "ok",
            }
        )
    return reports


def summarize_index(reports: List[Dict[str, Any]]) -> Dict[str, Any]:
    labels: Dict[str, int] = {}
    priorities: Dict[str, int] = {}
    stocks = set()
    dates = []
    text_count = 0
    llm_readable_count = 0
    for report in reports:
        labels[report.get("label") or "unknown"] = labels.get(report.get("label") or "unknown", 0) + 1
        priorities[report.get("review_priority") or "unknown"] = priorities.get(report.get("review_priority") or "unknown", 0) + 1
        if report.get("stock_id"):
            stocks.add(report["stock_id"])
        if report.get("trade_date"):
            dates.append(report["trade_date"])
        if report.get("has_text"):
            text_count += 1
        if report.get("llm_readable_ok"):
            llm_readable_count += 1
    return {
        "count": len(reports),
        "stock_count": len(stocks),
        "date_min": min(dates) if dates else "",
        "date_max": max(dates) if dates else "",
        "label_distribution": labels,
        "review_priority_distribution": priorities,
        "text_sample_count": text_count,
        "llm_readable_count": llm_readable_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build MAE-Agent dashboard JS data from explanation JSON reports.")
    parser.add_argument("--report_dir", type=str, default=str(DEFAULT_REPORT_DIR))
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--mode", choices=["index", "embed"], default="index")
    parser.add_argument("--copy_reports_to", type=str, default=str(DEFAULT_REPORT_OUTPUT_DIR))
    args = parser.parse_args()

    report_dir = Path(args.report_dir)
    output = Path(args.output)
    if args.mode == "embed":
        reports = build_data(report_dir)
        body = "window.MAE_AGENT_REPORTS = "
        body += json.dumps(reports, ensure_ascii=False, indent=2)
        body += ";\n"
        summary = {"count": len(reports), "mode": "embed"}
    else:
        copy_dir = Path(args.copy_reports_to) if args.copy_reports_to else None
        reports = build_index(report_dir, copy_dir)
        summary = summarize_index(reports)
        summary["mode"] = "index"
        body = "window.MAE_AGENT_REPORT_INDEX = "
        body += json.dumps(reports, ensure_ascii=False, indent=2)
        body += ";\nwindow.MAE_AGENT_SUMMARY = "
        body += json.dumps(summary, ensure_ascii=False, indent=2)
        body += ";\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        f.write(body)
    print(json.dumps({"report_dir": str(report_dir), "output": str(output), **summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
