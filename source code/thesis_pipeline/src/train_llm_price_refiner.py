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

from common import clean_text, ensure_dir, load_dataset, maybe_get_title_col


LABEL2ID = {"down": 0, "neutral": 1, "up": 2}
LABEL_ORDER = ["down", "neutral", "up"]
PROB_COLS = ["p_down", "p_neutral", "p_up"]
KEY_COLS = ["stock_id", "trade_date"]

SCHEMA = {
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

SYSTEM_PROMPT = (
    "You are a strict A-share disclosure refinement analyst. "
    "You are given a strong price-only model prediction and the disclosure text. "
    "Your job is not to re-predict from scratch. Keep the price model unless the disclosure itself contains a clear, "
    "material, near-term directional event strong enough to justify changing the next-trading-day direction. "
    "Routine, procedural, weak, mixed, or low-materiality disclosures should keep the base model. "
    "Override only when the disclosure clearly provides stronger directional evidence than the base model. "
    "Return short structured JSON only."
)

SYSTEM_PROMPT_REACTION_STRICT = (
    "You are a strict A-share next-day reaction refinement analyst. "
    "You are given a strong price-only model prediction and the disclosure text. "
    "Your job is not to re-predict from scratch. Keep the base model unless the disclosure itself contains a clear, "
    "incremental, material event that is likely to move the stock on the next trading day. "
    "Do not confuse long-term fundamental positivity with immediate next-day price reaction. "
    "Routine or often-expected items such as ordinary dividends, standard regulatory approvals, plain debt repayment/redemption, "
    "routine financing rollovers, ordinary governance updates, and small or expected insider trades should usually keep the base model "
    "unless the text itself signals unusual magnitude, surprise, acceleration, or explicitly stronger-than-expected information. "
    "Override only when the disclosure clearly provides stronger near-term directional evidence than the base model. "
    "Return short structured JSON only."
)

SYSTEM_PROMPT_SURPRISE_SENSITIVE = (
    "You are a strict A-share next-day reaction refinement analyst. "
    "You are given a strong price-only model prediction and the disclosure text. "
    "Keep the base model unless the disclosure contains clear new information that is both material and likely to affect the next trading day. "
    "Focus on incremental surprise and trading relevance, not just whether the event sounds positive or negative in general. "
    "Ordinary dividends, standard regulatory approvals, routine debt repayment/redemption, ordinary governance updates, and small or scheduled insider trades "
    "should often stay with the base model unless the text itself indicates unusual scale, stronger-than-expected progress, acceleration, or explicit incremental impact. "
    "Events such as major insider trade changes, earnings/forecast shocks, major contracts, major penalties/litigation, restructuring, and clearly material approvals "
    "can justify override if the directional evidence is strong. "
    "Return short structured JSON only."
)


class FatalAPIError(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run price-aware LLM disclosure refinement on val/test text rows.")
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--base_pred_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--model", type=str, default="qwen-plus")
    parser.add_argument("--provider", type=str, default="dashscope", choices=["openai", "dashscope"])
    parser.add_argument("--api_key_env", type=str, default="")
    parser.add_argument("--base_url", type=str, default="")
    parser.add_argument("--prompt_variant", type=str, default="base", choices=["base", "reaction_strict", "surprise_sensitive"])
    parser.add_argument("--train_end_date", type=str, default="2025-09-10")
    parser.add_argument("--val_end_date", type=str, default="2025-10-22")
    parser.add_argument("--max_chars", type=int, default=900)
    parser.add_argument("--max_samples_per_split", type=int, default=0, help="0 means all text-present rows.")
    parser.add_argument("--base_conf_max", type=float, default=1.01, help="Only query rows with base max probability <= this value.")
    parser.add_argument("--only_base_neutral", action="store_true", help="Only query rows where the base price model predicts neutral.")
    parser.add_argument("--sort_by_base_conf", action="store_true", help="Sort candidate rows by ascending base confidence before truncation.")
    parser.add_argument("--sleep_seconds", type=float, default=0.0)
    parser.add_argument("--max_retries", type=int, default=4)
    parser.add_argument("--request_timeout", type=float, default=60.0)
    return parser.parse_args()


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


def load_pred_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    required = KEY_COLS + ["label_true"] + PROB_COLS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {path}: {missing}")
    return df[required].copy()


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


def build_user_prompt(row: pd.Series) -> str:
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


def choose_system_prompt(prompt_variant: str) -> str:
    if prompt_variant == "reaction_strict":
        return SYSTEM_PROMPT_REACTION_STRICT
    if prompt_variant == "surprise_sensitive":
        return SYSTEM_PROMPT_SURPRISE_SENSITIVE
    return SYSTEM_PROMPT


def select_text_rows(
    df: pd.DataFrame,
    pred_df: pd.DataFrame,
    max_samples_per_split: int,
    base_conf_max: float,
    only_base_neutral: bool,
    sort_by_base_conf: bool,
) -> pd.DataFrame:
    sub = df[df["has_text"] == 1].copy()
    sub = sub.merge(pred_df, on=KEY_COLS, how="inner")
    sub["base_conf"] = sub[PROB_COLS].max(axis=1)
    sub["base_pred"] = sub[PROB_COLS].to_numpy(dtype=np.float64).argmax(axis=1)
    if base_conf_max < 1.01:
        sub = sub[sub["base_conf"] <= base_conf_max].copy()
    if only_base_neutral:
        sub = sub[sub["base_pred"] == 1].copy()
    if sort_by_base_conf:
        sub = sub.sort_values(["base_conf", "trade_date", "stock_id"], ascending=[True, True, True]).reset_index(drop=True)
    else:
        sub = sub.sort_values(["trade_date", "stock_id"]).reset_index(drop=True)
    if max_samples_per_split and len(sub) > max_samples_per_split:
        return sub.iloc[:max_samples_per_split].copy().reset_index(drop=True)
    return sub


def query_one(
    client: OpenAI,
    model: str,
    provider: str,
    prompt_variant: str,
    row: pd.Series,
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
                        {"role": "user", "content": build_user_prompt(row)},
                    ],
                    text={
                        "format": {
                            "type": "json_schema",
                            "name": "disclosure_refinement",
                            "strict": True,
                            "schema": SCHEMA,
                        }
                    },
                    max_output_tokens=260,
                    timeout=timeout,
                )
                output_text = response.output_text
            else:
                completion = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": choose_system_prompt(prompt_variant) + " Output must be valid JSON."},
                        {"role": "user", "content": build_user_prompt(row) + "\nPlease output JSON only."},
                    ],
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": "disclosure_refinement",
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


def summarize_action_dist(pred_df: pd.DataFrame) -> Dict[str, int]:
    if len(pred_df) == 0 or "action" not in pred_df.columns:
        return {}
    return pred_df["action"].fillna("missing").astype(str).value_counts().to_dict()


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
    _, val_df, test_df = split_df(df, args.train_end_date, args.val_end_date)
    val_pred = load_pred_csv(Path(args.base_pred_dir) / "val_predictions.csv")
    test_pred = load_pred_csv(Path(args.base_pred_dir) / "test_predictions.csv")

    title_col = maybe_get_title_col(df)
    if title_col and title_col not in df.columns:
        title_col = ""

    val_sub = select_text_rows(
        val_df,
        val_pred,
        args.max_samples_per_split,
        args.base_conf_max,
        args.only_base_neutral,
        args.sort_by_base_conf,
    )
    test_sub = select_text_rows(
        test_df,
        test_pred,
        args.max_samples_per_split,
        args.base_conf_max,
        args.only_base_neutral,
        args.sort_by_base_conf,
    )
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
                    timeout=args.request_timeout,
                    max_retries=args.max_retries,
                )
            except FatalAPIError as e:
                raise RuntimeError(f"Fatal API error on {split_name} {sample_key(row)}: {e}") from e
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

    val_cache = pred_df[pred_df["split"] == "val"].copy()
    test_cache = pred_df[pred_df["split"] == "test"].copy()
    summary = {
        "model": "llm_price_refiner",
        "provider": args.provider,
        "model_name": args.model,
        "api_key_env": args.api_key_env,
        "base_url": args.base_url,
        "prompt_variant": args.prompt_variant,
        "base_pred_dir": args.base_pred_dir,
        "max_chars": args.max_chars,
        "max_samples_per_split": args.max_samples_per_split,
        "base_conf_max": args.base_conf_max,
        "only_base_neutral": bool(args.only_base_neutral),
        "sort_by_base_conf": bool(args.sort_by_base_conf),
        "val_samples_text_present": int(len(val_cache)),
        "test_samples_text_present": int(len(test_cache)),
        "val_action_distribution": summarize_action_dist(val_cache),
        "test_action_distribution": summarize_action_dist(test_cache),
    }
    with open(Path(outdir) / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    lines = [
        "# LLM Price Refiner",
        "",
        f"- Model: `{args.model}`",
        f"- Prompt variant: `{args.prompt_variant}`",
        f"- Base prediction dir: `{args.base_pred_dir}`",
        f"- Val text-present rows: `{len(val_cache)}`",
        f"- Test text-present rows: `{len(test_cache)}`",
        f"- Max chars per sample: `{args.max_chars}`",
        f"- Base confidence max: `{args.base_conf_max}`",
        f"- Only base neutral: `{bool(args.only_base_neutral)}`",
        f"- Sort by base confidence: `{bool(args.sort_by_base_conf)}`",
        f"- Val action distribution: `{summary['val_action_distribution']}`",
        f"- Test action distribution: `{summary['test_action_distribution']}`",
    ]
    Path(outdir, "summary.md").write_text("\n".join(lines), encoding="utf-8")

    print("[OK] LLM price refiner complete")
    print(f"Output dir: {outdir}")
    print(f"Val action distribution = {summary['val_action_distribution']}")
    print(f"Test action distribution = {summary['test_action_distribution']}")


if __name__ == "__main__":
    main()
