from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
INTERNAL_POST_RE = re.compile(r"(?:https?:)?//guba\.eastmoney\.com/(?:news|read),(\d{6}),(\d+)\.html|/(?:news|read),(\d{6}),(\d+)\.html")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch historical Guba title-level public-opinion data.")
    parser.add_argument("--stocks_csv", type=str, default=r"D:\project_gujia\data\reference\stocks_master.csv")
    parser.add_argument("--stock_ids", type=str, default="")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--start_date", type=str, default="2025-01-01")
    parser.add_argument("--end_date", type=str, default="2025-12-31")
    parser.add_argument("--start_page", type=int, default=1)
    parser.add_argument("--max_pages", type=int, default=320)
    parser.add_argument("--sleep", type=float, default=0.15)
    parser.add_argument("--limit_stocks", type=int, default=0)
    parser.add_argument("--probe_cache_path", type=str, default="")
    return parser.parse_args()


def ensure_dir(path: str) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def normalize_stock_id(x: str) -> str:
    x = str(x).strip()
    if "." in x:
        code, ex = x.split(".", 1)
        code = "".join(ch for ch in code if ch.isdigit()).zfill(6)
        ex = ex.upper()
        ex = "SH" if ex.startswith("SH") else ("SZ" if ex.startswith("SZ") else ("SH" if code.startswith("6") else "SZ"))
        return f"{code}.{ex}"
    code = "".join(ch for ch in x if ch.isdigit()).zfill(6)
    ex = "SH" if code.startswith("6") else "SZ"
    return f"{code}.{ex}"


def stock_id_to_code6(stock_id: str) -> str:
    return stock_id.split(".")[0].zfill(6)


def read_stock_ids(stocks_csv: str, stock_ids_text: str, limit_stocks: int) -> List[str]:
    if stock_ids_text.strip():
        ids = [normalize_stock_id(x) for x in stock_ids_text.split(",") if x.strip()]
    else:
        df = pd.read_csv(stocks_csv, dtype=str)
        ids = [normalize_stock_id(x) for x in df["stock_id"].dropna().tolist()]
    ids = list(dict.fromkeys(ids))
    if limit_stocks > 0:
        ids = ids[:limit_stocks]
    return ids


def make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(HEADERS)
    return session


def list_page_url(stock_id: str, page_no: int) -> str:
    code6 = stock_id_to_code6(stock_id)
    if page_no <= 1:
        return f"https://guba.eastmoney.com/list,{code6}.html"
    return f"https://guba.eastmoney.com/list,{code6}_{page_no}.html"


def extract_internal_href(href: str) -> str:
    href = str(href or "").strip()
    if href.startswith("//"):
        href = "https:" + href
    elif href.startswith("/"):
        href = "https://guba.eastmoney.com" + href
    return href


def parse_list_rows(html: str, stock_id: str, page_no: int) -> List[Dict[str, object]]:
    soup = BeautifulSoup(html, "lxml")
    rows = []
    for tr in soup.select("tbody.listbody tr.listitem"):
        tds = tr.find_all("td")
        if len(tds) < 5:
            continue
        link = tr.select_one("div.title a[href]")
        if link is None:
            continue
        href_raw = link.get("href", "")
        href = extract_internal_href(href_raw)
        m = INTERNAL_POST_RE.search(href)
        if not m:
            continue
        post_stock_code = m.group(1) or m.group(3)
        if post_stock_code != stock_id_to_code6(stock_id):
            continue
        read_text = tr.select_one("div.read")
        reply_text = tr.select_one("div.reply")
        author_node = tr.select_one("div.author a")
        update_node = tr.select_one("div.update")
        rows.append(
            {
                "stock_id": stock_id,
                "page_no": page_no,
                "page_href": list_page_url(stock_id, page_no),
                "post_id": int(link.get("data-postid", "0") or 0),
                "post_type": int(link.get("data-posttype", "0") or 0),
                "title": link.get_text(strip=True),
                "author": author_node.get_text(strip=True) if author_node else "",
                "read_count": int(pd.to_numeric(read_text.get_text(strip=True) if read_text else "0", errors="coerce") or 0),
                "reply_count": int(pd.to_numeric(reply_text.get_text(strip=True) if reply_text else "0", errors="coerce") or 0),
                "update_mmdd_hhmm": update_node.get_text(strip=True) if update_node else "",
                "url": href,
            }
        )
    return rows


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


def fetch_post_meta(session: requests.Session, url: str, cache: Dict[str, Dict[str, object]]) -> Optional[Dict[str, object]]:
    if url in cache:
        return cache[url]
    try:
        resp = session.get(url, timeout=20)
        resp.raise_for_status()
        obj_text = extract_js_object(resp.text, "var post_article=")
        if not obj_text:
            cache[url] = None
            return None
        obj = json.loads(obj_text)
        meta = {
            "publish_time": obj.get("post_publish_time", ""),
            "content": obj.get("post_content", "") or "",
            "click_count": int(obj.get("post_click_count", 0) or 0),
            "comment_count": int(obj.get("post_comment_count", 0) or 0),
            "like_count": int(obj.get("post_like_count", 0) or 0),
            "post_from": obj.get("post_from", "") or "",
            "author_region": obj.get("post_ip", "") or "",
        }
        cache[url] = meta
        return meta
    except Exception:
        cache[url] = None
        return None


def infer_row_dates(
    rows: List[Dict[str, object]],
    first_dt: pd.Timestamp,
    last_dt: pd.Timestamp,
    session: requests.Session,
    cache: Dict[str, Dict[str, object]],
) -> List[pd.Timestamp]:
    if first_dt.year == last_dt.year:
        out = []
        year = first_dt.year
        for row in rows:
            out.append(pd.to_datetime(f"{year}-{row['update_mmdd_hhmm']}", format="%Y-%m-%d %H:%M", errors="coerce"))
        return out

    # Year boundary page: resolve row-level publish_time exactly.
    out = []
    for row in rows:
        meta = fetch_post_meta(session, str(row["url"]), cache)
        publish_time = meta.get("publish_time", "") if meta else ""
        out.append(pd.to_datetime(publish_time, errors="coerce"))
    return out


def save_probe_cache(path: Path, cache: Dict[str, Dict[str, object]]) -> None:
    serializable = {k: v for k, v in cache.items() if v is not None}
    path.write_text(json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8")


def load_probe_cache(path: Path) -> Dict[str, Dict[str, object]]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def aggregate_daily(raw_df: pd.DataFrame) -> pd.DataFrame:
    daily = (
        raw_df.groupby(["stock_id", "publish_date"], as_index=False)
        .agg(
            guba_count=("title", "count"),
            guba_text=("title", lambda s: "\n".join([x for x in s.astype(str).tolist() if x.strip()])),
            guba_read_sum=("read_count", "sum"),
            guba_reply_sum=("reply_count", "sum"),
            guba_like_sum=("like_count", "sum"),
        )
        .sort_values(["publish_date", "stock_id"])
        .reset_index(drop=True)
    )
    return daily


def infer_descending_publish_time(
    update_mmdd_hhmm: str,
    current_year: int,
    prev_dt: Optional[pd.Timestamp],
) -> Tuple[Optional[pd.Timestamp], int]:
    try:
        candidate = datetime.strptime(f"{current_year}-{update_mmdd_hhmm}", "%Y-%m-%d %H:%M")
        dt = pd.Timestamp(candidate)
    except Exception:
        return None, current_year

    if prev_dt is None:
        return dt, current_year

    # Paging is reverse chronological. If the naive candidate jumps far into the future,
    # we likely crossed a year boundary and should roll the year back.
    while dt > prev_dt + pd.Timedelta(days=45):
        current_year -= 1
        try:
            dt = pd.Timestamp(datetime.strptime(f"{current_year}-{update_mmdd_hhmm}", "%Y-%m-%d %H:%M"))
        except Exception:
            return None, current_year
    return dt, current_year


def build_ts_from_update(update_mmdd_hhmm: str, year: int) -> Optional[pd.Timestamp]:
    try:
        return pd.Timestamp(datetime.strptime(f"{year}-{update_mmdd_hhmm}", "%Y-%m-%d %H:%M"))
    except Exception:
        return None


def infer_page_year(
    updates: List[str],
    current_year: int,
    prev_page_anchor: Optional[pd.Timestamp],
) -> Tuple[int, Optional[pd.Timestamp]]:
    valid = [u for u in updates if isinstance(u, str) and len(u) >= 11]
    if not valid:
        return current_year, None
    # Use the median row on the page as a robust anchor to avoid a few pinned outliers.
    anchor_update = valid[len(valid) // 2]
    anchor_dt = build_ts_from_update(anchor_update, current_year)
    if anchor_dt is None:
        return current_year, None
    if prev_page_anchor is not None:
        while anchor_dt > prev_page_anchor + pd.Timedelta(days=45):
            current_year -= 1
            anchor_dt = build_ts_from_update(anchor_update, current_year)
            if anchor_dt is None:
                break
    return current_year, anchor_dt


def assign_page_row_dates(
    updates: List[str],
    page_year: int,
    page_anchor: Optional[pd.Timestamp],
) -> List[Optional[pd.Timestamp]]:
    out: List[Optional[pd.Timestamp]] = []
    months = []
    for u in updates:
        try:
            months.append(int(str(u)[:2]))
        except Exception:
            pass
    boundary_page = bool(months) and (max(months) - min(months) >= 10) and page_anchor is not None

    for update in updates:
        dt = build_ts_from_update(update, page_year)
        if dt is None:
            out.append(None)
            continue
        if boundary_page and page_anchor is not None and dt > page_anchor + pd.Timedelta(days=180):
            dt = build_ts_from_update(update, page_year - 1)
        out.append(dt)
    return out


def main() -> None:
    args = parse_args()
    outdir = ensure_dir(args.output_dir)
    raw_path = outdir / "guba_historical_raw.csv"
    daily_path = outdir / "guba_historical_daily.csv"
    cache_path = Path(args.probe_cache_path) if args.probe_cache_path else outdir / "post_meta_cache.json"

    start_date = pd.Timestamp(args.start_date)
    end_date = pd.Timestamp(args.end_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    stock_ids = read_stock_ids(args.stocks_csv, args.stock_ids, args.limit_stocks)
    post_cache = load_probe_cache(cache_path)

    raw_rows: List[Dict[str, object]] = []

    for idx, stock_id in enumerate(stock_ids, start=1):
        print(f"[{idx}/{len(stock_ids)}] stock={stock_id}")
        older_page_streak = 0
        current_year = max(pd.Timestamp.today().year, end_date.year)
        prev_page_anchor: Optional[pd.Timestamp] = None
        page1_post_ids: set[int] = set()
        for page_no in range(args.start_page, args.max_pages + 1):
            url = list_page_url(stock_id, page_no)
            try:
                resp = requests.get(url, headers=HEADERS, timeout=20)
                resp.raise_for_status()
            except Exception as e:
                print(f"  page={page_no} fetch_error={e}")
                time.sleep(args.sleep)
                continue

            page_rows = parse_list_rows(resp.text, stock_id=stock_id, page_no=page_no)
            if not page_rows:
                print(f"  page={page_no} empty_rows stop")
                break

            current_post_ids = {int(r["post_id"]) for r in page_rows[:10]}
            if page_no == args.start_page:
                page1_post_ids = current_post_ids
            elif page_no > args.start_page + 20 and len(page1_post_ids & current_post_ids) >= 3:
                print(f"  page={page_no} recent_page_fallback stop")
                break

            page_year, page_anchor = infer_page_year(
                updates=[str(r["update_mmdd_hhmm"]) for r in page_rows],
                current_year=current_year,
                prev_page_anchor=prev_page_anchor,
            )
            row_dates = assign_page_row_dates(
                updates=[str(r["update_mmdd_hhmm"]) for r in page_rows],
                page_year=page_year,
                page_anchor=page_anchor,
            )

            kept = 0
            for row, publish_ts in zip(page_rows, row_dates):
                if pd.isna(publish_ts):
                    continue
                if publish_ts < start_date or publish_ts > end_date:
                    continue
                meta = post_cache.get(str(row["url"])) or {}
                raw_rows.append(
                    {
                        **row,
                        "publish_time": pd.Timestamp(publish_ts).strftime("%Y-%m-%d %H:%M:%S"),
                        "publish_date": pd.Timestamp(publish_ts).strftime("%Y-%m-%d"),
                        "content": "",
                        "like_count": 0,
                        "click_count_detail": 0,
                        "comment_count_detail": 0,
                        "post_from": "",
                        "author_region": "",
                    }
                )
                kept += 1

            valid_dates = [x for x in row_dates if x is not None]
            if not valid_dates:
                print(f"  page={page_no} no_valid_dates stop")
                break
            page_min = min(valid_dates)
            page_max = max(valid_dates)
            prev_page_anchor = page_anchor if page_anchor is not None else valid_dates[len(valid_dates) // 2]
            current_year = page_year
            print(
                f"  page={page_no} rows={len(page_rows)} kept={kept} "
                f"page_range=[{page_min.date()}..{page_max.date()}]"
            )

            if page_max < start_date:
                older_page_streak += 1
            else:
                older_page_streak = 0
            if older_page_streak >= 2:
                print(f"  page={page_no} older_page_streak={older_page_streak} stop")
                break

            if args.sleep > 0:
                time.sleep(args.sleep)

        save_probe_cache(cache_path, post_cache)

    raw_df = pd.DataFrame(raw_rows)
    if raw_df.empty:
        raw_df.to_csv(raw_path, index=False, encoding="utf-8-sig")
        pd.DataFrame(columns=["stock_id", "publish_date", "guba_count", "guba_text"]).to_csv(
            daily_path, index=False, encoding="utf-8-sig"
        )
        print("No rows kept in target date range.")
        return

    raw_df = raw_df.sort_values(["publish_time", "stock_id", "post_id"]).reset_index(drop=True)
    raw_df.to_csv(raw_path, index=False, encoding="utf-8-sig")
    daily_df = aggregate_daily(raw_df)
    daily_df.to_csv(daily_path, index=False, encoding="utf-8-sig")

    summary = {
        "stocks": sorted(raw_df["stock_id"].unique().tolist()),
        "n_rows": int(len(raw_df)),
        "n_stock_days": int(len(daily_df)),
        "date_min": str(raw_df["publish_date"].min()),
        "date_max": str(raw_df["publish_date"].max()),
    }
    (outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"raw_path={raw_path}")
    print(f"daily_path={daily_path}")


if __name__ == "__main__":
    main()
