from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import requests
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/123.0.0.0 Safari/537.36"
    )
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Enrich sampled recent Guba raw posts with detail-page meta.")
    parser.add_argument("--raw_path", type=str, default=r"D:\project_gujia\data\interim\guba\guba_recent_raw.csv")
    parser.add_argument("--daily_path", type=str, default=r"D:\project_gujia\data\interim\guba\guba_recent_daily.csv")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--max_posts_per_day", type=int, default=10)
    parser.add_argument("--sleep", type=float, default=0.02)
    return parser.parse_args()


def ensure_dir(path: str) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def extract_js_object(text: str, marker: str) -> Optional[str]:
    idx = text.find(marker)
    if idx < 0:
        return None
    start = text.find("{", idx)
    if start < 0:
        return None
    depth = 0
    in_str = False
    escape = False
    for pos in range(start, len(text)):
        ch = text[pos]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : pos + 1]
    return None


def strip_html(html_text: str) -> str:
    if not html_text:
        return ""
    try:
        return BeautifulSoup(html_text, "lxml").get_text(" ", strip=True)
    except Exception:
        return str(html_text)


def fetch_post_meta(url: str, cache: Dict[str, Dict[str, object]]) -> Dict[str, object]:
    if url in cache:
        return cache[url]
    try:
        resp = requests.get(url, headers=HEADERS, timeout=20)
        resp.raise_for_status()
        obj_text = extract_js_object(resp.text, "var post_article=")
        if not obj_text:
            meta = {}
        else:
            obj = json.loads(obj_text)
            meta = {
                "post_publish_time_detail": obj.get("post_publish_time", "") or "",
                "post_click_count_detail": int(obj.get("post_click_count", 0) or 0),
                "post_comment_count_detail": int(obj.get("post_comment_count", 0) or 0),
                "post_like_count_detail": int(obj.get("post_like_count", 0) or 0),
                "post_from": obj.get("post_from", "") or "",
                "post_content_clean": strip_html(obj.get("post_content", "") or ""),
                "author_region": obj.get("post_ip", "") or "",
            }
    except Exception:
        meta = {}
    cache[url] = meta
    return meta


def main() -> None:
    args = parse_args()
    outdir = ensure_dir(args.output_dir)
    raw_path = Path(args.raw_path)
    daily_path = Path(args.daily_path)
    cache_path = outdir / "post_meta_cache.json"

    raw_df = pd.read_csv(raw_path)
    daily_df = pd.read_csv(daily_path)

    raw_df["url"] = raw_df["url"].astype(str)
    raw_df["publish_date"] = raw_df["publish_date"].astype(str)
    raw_df["time_hhmm"] = raw_df.get("time_hhmm", "").fillna("").astype(str)
    if "author" not in raw_df.columns:
        raw_df["author"] = ""
    raw_df = raw_df.drop_duplicates(subset=["stock_id", "publish_date", "url"]).copy()
    raw_df = raw_df.sort_values(["stock_id", "publish_date", "time_hhmm", "url"], ascending=[True, True, False, True])
    sampled_df = raw_df.groupby(["stock_id", "publish_date"], as_index=False, group_keys=False).head(args.max_posts_per_day).copy()

    if cache_path.exists():
        try:
            cache: Dict[str, Dict[str, object]] = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}
    else:
        cache = {}

    enriched_rows = []
    total = len(sampled_df)
    for i, row in enumerate(sampled_df.itertuples(index=False), start=1):
        meta = fetch_post_meta(str(row.url), cache)
        enriched_rows.append(
            {
                **row._asdict(),
                "post_publish_time_detail": meta.get("post_publish_time_detail", ""),
                "post_click_count_detail": int(meta.get("post_click_count_detail", 0) or 0),
                "post_comment_count_detail": int(meta.get("post_comment_count_detail", 0) or 0),
                "post_like_count_detail": int(meta.get("post_like_count_detail", 0) or 0),
                "post_from": meta.get("post_from", ""),
                "post_content_clean": meta.get("post_content_clean", ""),
                "author_region": meta.get("author_region", ""),
            }
        )
        if i % 200 == 0 or i == total:
            print(f"enriched {i}/{total}")
        if args.sleep > 0:
            time.sleep(args.sleep)

    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    enriched_df = pd.DataFrame(enriched_rows)
    enriched_df.to_csv(outdir / "guba_recent_raw_enriched_sampled.csv", index=False, encoding="utf-8-sig")

    enriched_df["post_content_clean"] = enriched_df["post_content_clean"].fillna("").astype(str)
    enriched_df["title"] = enriched_df["title"].fillna("").astype(str)
    enriched_df["author"] = enriched_df["author"].fillna("").astype(str)
    daily_enriched = (
        enriched_df.groupby(["stock_id", "publish_date"], as_index=False)
        .agg(
            guba_sampled_post_count=("url", "count"),
            guba_sampled_author_nunique=("author", "nunique"),
            guba_sampled_read_sum=("post_click_count_detail", "sum"),
            guba_sampled_reply_sum=("post_comment_count_detail", "sum"),
            guba_sampled_like_sum=("post_like_count_detail", "sum"),
            guba_sampled_text=("title", lambda s: "\n".join([x for x in s.astype(str).tolist() if x.strip()])),
            guba_sampled_content=("post_content_clean", lambda s: "\n".join([x for x in s.astype(str).tolist() if x.strip()])),
        )
        .sort_values(["publish_date", "stock_id"])
        .reset_index(drop=True)
    )
    for col in ["guba_sampled_post_count", "guba_sampled_author_nunique", "guba_sampled_read_sum", "guba_sampled_reply_sum", "guba_sampled_like_sum"]:
        daily_enriched[col] = pd.to_numeric(daily_enriched[col], errors="coerce").fillna(0)
    daily_enriched["guba_sampled_read_mean"] = daily_enriched["guba_sampled_read_sum"] / daily_enriched["guba_sampled_post_count"].replace(0, pd.NA)
    daily_enriched["guba_sampled_reply_mean"] = daily_enriched["guba_sampled_reply_sum"] / daily_enriched["guba_sampled_post_count"].replace(0, pd.NA)
    daily_enriched["guba_sampled_like_mean"] = daily_enriched["guba_sampled_like_sum"] / daily_enriched["guba_sampled_post_count"].replace(0, pd.NA)
    daily_enriched = daily_enriched.fillna(0)
    daily_enriched.to_csv(outdir / "guba_recent_daily_enriched_sampled.csv", index=False, encoding="utf-8-sig")

    merged_daily = daily_df.merge(daily_enriched, on=["stock_id", "publish_date"], how="left")
    if "guba_text" in merged_daily.columns and "guba_sampled_content" in merged_daily.columns:
        merged_daily["guba_text_enriched"] = (
            merged_daily["guba_text"].fillna("").astype(str)
            + "\n"
            + merged_daily["guba_sampled_content"].fillna("").astype(str)
        ).str.strip()
        empty_mask = merged_daily["guba_text_enriched"].eq("")
        merged_daily.loc[empty_mask, "guba_text_enriched"] = merged_daily.loc[empty_mask, "guba_text"].fillna("").astype(str)
    merged_daily.to_csv(outdir / "guba_recent_daily_merged_enriched.csv", index=False, encoding="utf-8-sig")

    summary = {
        "sampled_raw_rows": int(len(enriched_df)),
        "sampled_stock_days": int(len(daily_enriched)),
        "date_min": str(enriched_df["publish_date"].min()),
        "date_max": str(enriched_df["publish_date"].max()),
        "max_posts_per_day": int(args.max_posts_per_day),
    }
    (outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
