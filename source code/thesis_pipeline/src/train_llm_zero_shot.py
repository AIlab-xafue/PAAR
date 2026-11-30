from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from openai import OpenAI
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score

from common import clean_text, load_dataset, maybe_get_title_col


LABEL2ID = {"down": 0, "neutral": 1, "up": 2}
LABEL_ORDER = ["down", "neutral", "up"]

SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": ["down", "neutral", "up"]},
        "prob_down": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "prob_neutral": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "prob_up": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "event_type": {"type": "string"},
        "rationale_short": {"type": "string"},
    },
    "required": ["label", "prob_down", "prob_neutral", "prob_up", "confidence", "event_type", "rationale_short"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = (
    "You are a strict A-share disclosure analyst. "
    "Judge only the likely next-trading-day direction caused by the disclosure text itself. "
    "Do not use outside knowledge, future prices, or generic optimism. "
    "If the disclosure is routine, mixed, or weakly informative, prefer neutral. "
    "Return short structured output only."
)

SYSTEM_PROMPT_EVENT_AWARE = (
    "You are a strict A-share disclosure analyst. "
    "First separate routine/procedural disclosures from material event disclosures. "
    "Routine examples include ordinary meeting notices, legal opinions, generic governance changes, routine dividends, "
    "ordinary financing rollovers, bond repayment/redemption notices, and no-change disclosures. "
    "Material examples include insider buy/sell, earnings surprises, major contracts, major litigation or penalties, "
    "actual repurchase progress, strategic investment, meaningful regulatory approvals, and clear financing/capital events "
    "that materially improve or worsen near-term expectations. "
    "If the disclosure is clearly material and directional, do not default to neutral. "
    "Judge only the likely next-trading-day direction caused by the disclosure text itself. "
    "Do not use outside knowledge or future prices. Return short structured output only."
)


class FatalAPIError(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run zero-shot LLM disclosure classification on val/test splits.")
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--model", type=str, default="gpt-5-mini")
    parser.add_argument("--provider", type=str, default="openai", choices=["openai", "dashscope"])
    parser.add_argument("--api_key_env", type=str, default="")
    parser.add_argument("--base_url", type=str, default="")
    parser.add_argument("--prompt_variant", type=str, default="base", choices=["base", "event_aware"])
    parser.add_argument("--train_end_date", type=str, default="2025-09-10")
    parser.add_argument("--val_end_date", type=str, default="2025-10-22")
    parser.add_argument("--max_chars", type=int, default=1200)
    parser.add_argument("--max_samples_per_split", type=int, default=0, help="0 means all text-present rows.")
    parser.add_argument("--keep_no_text_uniform", action="store_true")
    parser.add_argument("--sleep_seconds", type=float, default=0.0)
    parser.add_argument("--max_retries", type=int, default=4)
    parser.add_argument("--request_timeout", type=float, default=60.0)
    return parser.parse_args()


def ensure_dir(path: str) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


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
    return classification_report(y_true, y_pred, labels=[0, 1, 2], target_names=LABEL_ORDER, digits=4, zero_division=0)


def split_df(df: pd.DataFrame, train_end_date: str, val_end_date: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_end = pd.to_datetime(train_end_date)
    val_end = pd.to_datetime(val_end_date)
    train_df = df[df["trade_date"] <= train_end].copy()
    val_df = df[(df["trade_date"] > train_end) & (df["trade_date"] <= val_end)].copy()
    test_df = df[df["trade_date"] > val_end].copy()
    return train_df, val_df, test_df


def head_tail_text(text: str, max_chars: int) -> str:
    text = clean_text(text)
    if not text:
        return ""
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return text[:half] + " [SEP_TEXT] " + text[-half:]


def build_input_text(title: str, body: str, max_chars: int) -> str:
    title = clean_text(title)
    body = head_tail_text(body, max_chars=max_chars)
    parts = []
    if title:
        parts.append("[TITLE]\n" + title)
    if body:
        parts.append("[BODY]\n" + body)
    return "\n\n".join(parts).strip()


def sample_key(row: pd.Series) -> str:
    return f"{row['stock_id']}|{pd.to_datetime(row['trade_date']).strftime('%Y-%m-%d')}"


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


def append_cache(cache_path: Path, row: Dict[str, object]) -> None:
    with open(cache_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_probs(parsed: Dict[str, object]) -> np.ndarray:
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


def build_user_prompt(row: pd.Series, input_text: str) -> str:
    trade_date = pd.to_datetime(row["trade_date"]).strftime("%Y-%m-%d")
    return (
        "Task: predict the next-trading-day 3-class direction from this disclosure.\n"
        "Classes:\n"
        "- down: disclosure likely negative for next trading day\n"
        "- neutral: routine, mixed, or weak signal\n"
        "- up: disclosure likely positive for next trading day\n\n"
        f"stock_id: {row['stock_id']}\n"
        f"trade_date: {trade_date}\n\n"
        f"{input_text}\n\n"
        "Return probabilities for down, neutral, up that sum to 1. "
        "Keep rationale_short under 40 English words."
    )


def choose_system_prompt(prompt_variant: str) -> str:
    if prompt_variant == "event_aware":
        return SYSTEM_PROMPT_EVENT_AWARE
    return SYSTEM_PROMPT


def query_one(
    client: OpenAI,
    model: str,
    provider: str,
    prompt_variant: str,
    row: pd.Series,
    input_text: str,
    timeout: float,
    max_retries: int,
) -> Dict[str, object]:
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            if provider == "openai":
                response = client.responses.create(
                    model=model,
                    input=[
                        {"role": "system", "content": choose_system_prompt(prompt_variant)},
                        {"role": "user", "content": build_user_prompt(row, input_text)},
                    ],
                    text={
                        "format": {
                            "type": "json_schema",
                            "name": "disclosure_direction",
                            "strict": True,
                            "schema": SCHEMA,
                        }
                    },
                    max_output_tokens=220,
                    timeout=timeout,
                )
                output_text = response.output_text
            else:
                completion = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": choose_system_prompt(prompt_variant) + " Output must be valid JSON."},
                        {"role": "user", "content": build_user_prompt(row, input_text) + "\nPlease output JSON only."},
                    ],
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": "disclosure_direction",
                            "strict": True,
                            "schema": SCHEMA,
                        },
                    },
                    extra_body={"enable_thinking": False},
                    timeout=timeout,
                )
                output_text = completion.choices[0].message.content
            parsed = json.loads(output_text)
            probs = normalize_probs(parsed)
            label = str(parsed.get("label", "neutral")).strip().lower()
            if label not in LABEL2ID:
                label = LABEL_ORDER[int(probs.argmax())]
            return {
                "sample_key": sample_key(row),
                "stock_id": row["stock_id"],
                "trade_date": pd.to_datetime(row["trade_date"]).strftime("%Y-%m-%d"),
                "label_true": int(row["label_id"]),
                "label_llm": label,
                "confidence": float(parsed.get("confidence", float(probs.max()))),
                "event_type": str(parsed.get("event_type", "")),
                "rationale_short": str(parsed.get("rationale_short", "")),
                "p_down": float(probs[0]),
                "p_neutral": float(probs[1]),
                "p_up": float(probs[2]),
                "raw_output_text": output_text,
                "status": "ok",
            }
        except Exception as e:
            last_error = str(e)
            lower_err = last_error.lower()
            if any(
                flag in lower_err
                for flag in [
                    "insufficient_quota",
                    "invalid_api_key",
                    "incorrect_api_key",
                    "authentication",
                    "invalid api-key",
                    "api key",
                ]
            ):
                raise FatalAPIError(last_error) from e
            if attempt == max_retries:
                break
            time.sleep(min(5.0, 1.5 * attempt))
    return {
        "sample_key": sample_key(row),
        "stock_id": row["stock_id"],
        "trade_date": pd.to_datetime(row["trade_date"]).strftime("%Y-%m-%d"),
        "label_true": int(row["label_id"]),
        "label_llm": "neutral",
        "confidence": 0.0,
        "event_type": "",
        "rationale_short": "",
        "p_down": 1.0 / 3.0,
        "p_neutral": 1.0 / 3.0,
        "p_up": 1.0 / 3.0,
        "raw_output_text": "",
        "status": f"error: {last_error}",
    }


def fill_all_rows_predictions(full_df: pd.DataFrame, pred_df: pd.DataFrame, keep_no_text_uniform: bool) -> pd.DataFrame:
    out = full_df[["stock_id", "trade_date", "label_id", "label_3c", "has_text"]].copy().reset_index(drop=True)
    out = out.merge(pred_df[["stock_id", "trade_date", "p_down", "p_neutral", "p_up"]], on=["stock_id", "trade_date"], how="left")

    missing_pred = out["p_down"].isna().values
    if keep_no_text_uniform:
        out.loc[missing_pred, ["p_down", "p_neutral", "p_up"]] = 1.0 / 3.0
    else:
        out.loc[missing_pred, "p_down"] = 0.0
        out.loc[missing_pred, "p_neutral"] = 1.0
        out.loc[missing_pred, "p_up"] = 0.0

    out["label_true"] = out["label_id"].astype(int)
    out["label_pred"] = out[["p_down", "p_neutral", "p_up"]].to_numpy(dtype=np.float64).argmax(axis=1).astype(int)
    return out


def save_prediction_outputs(
    prefix: str,
    full_df: pd.DataFrame,
    pred_text_df: pd.DataFrame,
    outdir: Path,
    keep_no_text_uniform: bool,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    pred_sub = pred_text_df[["p_down", "p_neutral", "p_up"]].to_numpy(dtype=np.float64).argmax(axis=1)
    y_sub = pred_text_df["label_true"].to_numpy(dtype=np.int64)
    text_metrics = compute_metrics(y_sub, pred_sub)
    text_report = classification_report_text(y_sub, pred_sub)

    all_pred_df = fill_all_rows_predictions(full_df, pred_text_df, keep_no_text_uniform=keep_no_text_uniform)
    y_all = all_pred_df["label_true"].to_numpy(dtype=np.int64)
    pred_all = all_pred_df["label_pred"].to_numpy(dtype=np.int64)
    all_metrics = compute_metrics(y_all, pred_all)
    all_report = classification_report_text(y_all, pred_all)

    save_df = all_pred_df[["stock_id", "trade_date", "label_true", "label_pred", "p_down", "p_neutral", "p_up"]].copy()
    save_df["trade_date"] = pd.to_datetime(save_df["trade_date"]).dt.strftime("%Y-%m-%d")
    save_df.to_csv(outdir / f"{prefix}_predictions.csv", index=False, encoding="utf-8-sig")

    with open(outdir / f"{prefix}_classification_report.txt", "w", encoding="utf-8") as f:
        f.write("[all_days]\n")
        f.write(all_report)
        f.write("\n\n[text_present_only]\n")
        f.write(text_report)

    with open(outdir / f"{prefix}_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"all_days": all_metrics, "text_present_only": text_metrics}, f, ensure_ascii=False, indent=2)
    return all_metrics, text_metrics


def select_text_rows(df: pd.DataFrame, max_samples_per_split: int) -> pd.DataFrame:
    sub = df[df["has_text"] == 1].copy().sort_values(["trade_date", "stock_id"]).reset_index(drop=True)
    if max_samples_per_split and len(sub) > max_samples_per_split:
        return sub.iloc[:max_samples_per_split].copy().reset_index(drop=True)
    return sub


def main() -> None:
    args = parse_args()
    if not args.api_key_env:
        args.api_key_env = "OPENAI_API_KEY" if args.provider == "openai" else "DASHSCOPE_API_KEY"
    if not args.base_url and args.provider == "dashscope":
        args.base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise EnvironmentError(f"{args.api_key_env} is not set. Please set a fresh key in the environment before running.")

    outdir = ensure_dir(args.output_dir)
    cache_path = Path(outdir) / "llm_cache.jsonl"
    cache = load_cache(cache_path)

    df = load_dataset(args.data_path)
    train_df, val_df, test_df = split_df(df, args.train_end_date, args.val_end_date)
    del train_df

    title_col = maybe_get_title_col(df)
    if title_col and title_col not in df.columns:
        title_col = ""

    val_sub = select_text_rows(val_df, args.max_samples_per_split)
    test_sub = select_text_rows(test_df, args.max_samples_per_split)
    for frame in (val_sub, test_sub):
        titles = frame[title_col].fillna("").astype(str) if title_col else pd.Series([""] * len(frame), index=frame.index)
        frame["text_input"] = [
            build_input_text(title=title, body=text, max_chars=args.max_chars)
            for title, text in zip(titles.tolist(), frame["disclosure_fulltext"].tolist())
        ]
    if len(val_sub) == 0 or len(test_sub) == 0:
        raise ValueError("No text-present samples found in val/test.")

    client = OpenAI(api_key=api_key, base_url=args.base_url or None)
    pred_rows: List[Dict[str, object]] = []
    for split_name, frame in [("val", val_sub), ("test", test_sub)]:
        split_rows = []
        for _, row in frame.iterrows():
            key = sample_key(row)
            cached = cache.get(key)
            if cached is not None and str(cached.get("status", "")).startswith("ok"):
                split_rows.append(cached)
                continue
            try:
                result = query_one(
                    client=client,
                    model=args.model,
                    provider=args.provider,
                    prompt_variant=args.prompt_variant,
                    row=row,
                    input_text=row["text_input"],
                    timeout=args.request_timeout,
                    max_retries=args.max_retries,
                )
            except FatalAPIError as e:
                raise RuntimeError(f"Fatal OpenAI API error on {split_name} {sample_key(row)}: {e}") from e
            result["split"] = split_name
            append_cache(cache_path, result)
            cache[key] = result
            split_rows.append(result)
            if args.sleep_seconds > 0:
                time.sleep(args.sleep_seconds)
        pred_rows.extend(split_rows)

    pred_df = pd.DataFrame(pred_rows)
    pred_df["trade_date"] = pd.to_datetime(pred_df["trade_date"])
    pred_df.to_csv(Path(outdir) / "llm_text_present_predictions.csv", index=False, encoding="utf-8-sig")

    val_pred_text = pred_df[pred_df["split"] == "val"].copy().sort_values(["trade_date", "stock_id"]).reset_index(drop=True)
    test_pred_text = pred_df[pred_df["split"] == "test"].copy().sort_values(["trade_date", "stock_id"]).reset_index(drop=True)
    val_metrics_all, val_metrics_text_only = save_prediction_outputs(
        "val",
        val_df,
        val_pred_text,
        outdir,
        keep_no_text_uniform=args.keep_no_text_uniform,
    )
    test_metrics_all, test_metrics_text_only = save_prediction_outputs(
        "test",
        test_df,
        test_pred_text,
        outdir,
        keep_no_text_uniform=args.keep_no_text_uniform,
    )

    summary = {
        "model": "llm_zero_shot",
        "provider": args.provider,
        "model_name": args.model,
        "api_key_env": args.api_key_env,
        "base_url": args.base_url,
        "prompt_variant": args.prompt_variant,
        "max_chars": args.max_chars,
        "max_samples_per_split": args.max_samples_per_split,
        "keep_no_text_uniform": bool(args.keep_no_text_uniform),
        "val_samples_all": int(len(val_df)),
        "test_samples_all": int(len(test_df)),
        "val_samples_text_present": int(len(val_sub)),
        "test_samples_text_present": int(len(test_sub)),
        "val_metrics_all_days": val_metrics_all,
        "val_metrics_text_present_only": val_metrics_text_only,
        "test_metrics_all_days": test_metrics_all,
        "test_metrics_text_present_only": test_metrics_text_only,
    }
    with open(Path(outdir) / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    lines = [
        "# LLM Zero-Shot Disclosure Experiments",
        "",
        f"- Model: `{args.model}`",
        f"- Prompt variant: `{args.prompt_variant}`",
        f"- Val text-present rows: `{len(val_sub)}`",
        f"- Test text-present rows: `{len(test_sub)}`",
        f"- Max chars per sample: `{args.max_chars}`",
        "",
        "## Test Metrics",
        f"- all_days accuracy: `{test_metrics_all['accuracy']:.4f}`",
        f"- all_days macro-F1: `{test_metrics_all['macro_f1']:.4f}`",
        f"- all_days balanced_accuracy: `{test_metrics_all['balanced_accuracy']:.4f}`",
        f"- text_present_only macro-F1: `{test_metrics_text_only['macro_f1']:.4f}`",
    ]
    Path(outdir, "summary.md").write_text("\n".join(lines), encoding="utf-8")

    print("[OK] LLM zero-shot experiment complete")
    print(f"Output dir: {outdir}")
    print(f"Test all-days macro-F1 = {test_metrics_all['macro_f1']:.4f}")
    print(f"Test text-present-only macro-F1 = {test_metrics_text_only['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
