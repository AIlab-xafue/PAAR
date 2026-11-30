# -*- coding: utf-8 -*-
# 姣忓ぉ璺戜竴娆★細鎶撳彇鑲″惂鍒楄〃椤电殑甯栧瓙鏍囬锛堝彲澧為噺锛夛紝鎸?stock_id, publish_date)鑱氬悎涓?guba_recent_daily.csv

import argparse
import re
import time
from pathlib import Path
from typing import List, Dict, Set, Tuple

import pandas as pd
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright, TimeoutError as PWTimeout

HHMM = re.compile(r"\b(\d{1,2}:\d{2})\b")
MMDD = re.compile(r"\b(\d{2}-\d{2})\b")
REL = re.compile(r"(刚刚|\d+\s*分钟前|\d+\s*小时前)")

def read_csv_safely(path: Path) -> pd.DataFrame:
    for enc in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
        try:
            return pd.read_csv(path, dtype=str, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, dtype=str, encoding="gb18030", errors="replace")

def normalize_stock_id(x: str) -> str:
    x = str(x).strip()
    if "." in x:
        code, ex = x.split(".", 1)
        code = "".join(ch for ch in code if ch.isdigit()).zfill(6)
        ex = ex.upper()
        ex2 = "SH" if ex.startswith("SH") else ("SZ" if ex.startswith("SZ") else ("SH" if code.startswith("6") else "SZ"))
        return f"{code}.{ex2}"
    code = "".join(ch for ch in x if ch.isdigit()).zfill(6)
    ex = "SH" if code.startswith("6") else "SZ"
    return f"{code}.{ex}"

def stock_id_to_code6(stock_id: str) -> str:
    return stock_id.split(".")[0].zfill(6)

def ensure_csv_with_header(path: Path, columns: List[str]):
    if path.exists():
        return
    pd.DataFrame(columns=columns).to_csv(path, index=False, encoding="utf-8-sig")

def save_debug(out_dir: Path, stock_id: str, page_no: int, page, html: str, tag: str):
    dbg = Path("results/debug_pages")
    dbg.mkdir(parents=True, exist_ok=True)
    # 淇濆瓨html
    (dbg / f"{tag}_{stock_id}_p{page_no}.html").write_text(html, encoding="utf-8", errors="ignore")
    # 淇濆瓨鎴浘锛堝鏋滃彲鐢級
    try:
        page.screenshot(path=str(dbg / f"{tag}_{stock_id}_p{page_no}.png"), full_page=True)
    except Exception:
        pass

def _extract_time_tokens(text: str) -> Dict[str, str]:
    if not text:
        return {"time_hhmm": "", "date_mmdd": "", "relative": ""}
    m = HHMM.search(text)
    if m:
        hhmm = m.group(1)
        if len(hhmm.split(":")[0]) == 1:
            hhmm = "0" + hhmm
        return {"time_hhmm": hhmm, "date_mmdd": "", "relative": ""}
    m = MMDD.search(text)
    if m:
        return {"time_hhmm": "", "date_mmdd": m.group(1), "relative": ""}
    m = REL.search(text)
    if m:
        return {"time_hhmm": "", "date_mmdd": "", "relative": m.group(1)}
    return {"time_hhmm": "", "date_mmdd": "", "relative": ""}

def find_time_token_near_link(a_tag) -> Dict[str, str]:
    cur = a_tag
    for _ in range(8):
        if cur is None:
            break
        if hasattr(cur, "get_text"):
            tok = _extract_time_tokens(cur.get_text(" ", strip=True))
            if tok["time_hhmm"] or tok["date_mmdd"] or tok["relative"]:
                return tok
        parent = getattr(cur, "parent", None)
        if parent is not None and hasattr(parent, "get_text"):
            tok = _extract_time_tokens(parent.get_text(" ", strip=True))
            if tok["time_hhmm"] or tok["date_mmdd"] or tok["relative"]:
                return tok
        cur = parent
    return {"time_hhmm": "", "date_mmdd": "", "relative": ""}

def parse_recent_posts_from_list(html: str) -> List[Dict[str, str]]:
    soup = BeautifulSoup(html, "lxml")
    out = []
    for a in soup.select("a[href]"):
        href = a.get("href", "")
        title = a.get_text(strip=True)
        if not title or len(title) < 2:
            continue
        is_post = (
            "/news," in href or "/read," in href or
            "guba.eastmoney.com/news," in href or "guba.eastmoney.com/read," in href
        )
        if not is_post:
            continue
        url = href
        if url.startswith("/"):
            url = "https://guba.eastmoney.com" + url
        tt = find_time_token_near_link(a)
        out.append({"title": title, "url": url, **tt})
    # url 鍘婚噸
    uniq = {}
    for it in out:
        uniq[it["url"]] = it
    return list(uniq.values())

def load_seen_urls(path: Path) -> Set[str]:
    if not path.exists():
        return set()
    try:
        df = read_csv_safely(path)
        if "url" in df.columns:
            return set(df["url"].astype(str).tolist())
    except Exception:
        pass
    return set()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stocks_csv", type=str, default="data/reference/stocks_master.csv")
    ap.add_argument("--out_dir", type=str, default="data/interim/guba")
    ap.add_argument("--storage_state", type=str, default="data/interim/guba/guba_storage_state.json")
    ap.add_argument("--pages", type=int, default=3)
    ap.add_argument("--sleep", type=float, default=2.0)
    ap.add_argument("--headless", type=int, default=0)
    ap.add_argument("--limit_stocks", type=int, default=0)
    ap.add_argument("--keep_without_time", type=int, default=1)
    ap.add_argument("--dedupe_scope", type=str, default="day", choices=["all", "day"])
    ap.add_argument("--goto_timeout", type=int, default=20000)
    ap.add_argument("--selector_timeout", type=int, default=12000)
    ap.add_argument("--retries", type=int, default=3)
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_path = out_dir / "guba_recent_raw.csv"
    daily_path = out_dir / "guba_recent_daily.csv"
    ensure_csv_with_header(raw_path, ["stock_id","publish_date","time_hhmm","date_mmdd","relative","title","url","source"])
    ensure_csv_with_header(daily_path, ["stock_id","publish_date","guba_count","guba_text"])

    stocks = read_csv_safely(Path(args.stocks_csv))
    stocks["stock_id"] = stocks["stock_id"].apply(normalize_stock_id)
    stock_ids = sorted(stocks["stock_id"].dropna().unique().tolist())
    if args.limit_stocks and args.limit_stocks > 0:
        stock_ids = stock_ids[: args.limit_stocks]

    today = pd.Timestamp.today().strftime("%Y-%m-%d")

    # 鍘婚噸闆嗗悎
    if args.dedupe_scope == "all":
        seen_urls = load_seen_urls(raw_path)
    else:
        seen_urls = set()
        if raw_path.exists():
            df_old = read_csv_safely(raw_path)
            if not df_old.empty and "publish_date" in df_old.columns and "url" in df_old.columns:
                df_old = df_old[df_old["publish_date"].astype(str) == today]
                seen_urls = set(df_old["url"].astype(str).tolist())

    rows = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=bool(args.headless), args=[
            "--disable-blink-features=AutomationControlled",
            "--no-sandbox",
        ])
        ctx = browser.new_context(storage_state=args.storage_state, viewport={"width": 1280, "height": 720})

        # 鉁?鍏抽敭锛氭嫤鎴祫婧愶紝鍑忓皯鍗′綇/瓒呮椂/椋庢帶姒傜巼
        def route_handler(route):
            r = route.request
            if r.resource_type in ("image", "font", "media"):
                return route.abort()
            url = r.url
            if any(k in url for k in ["google-analytics", "doubleclick", "googletagmanager", "baidu.com/hm", "cnzz"]):
                return route.abort()
            return route.continue_()

        ctx.route("**/*", route_handler)

        page = ctx.new_page()

        for sid in stock_ids:
            code6 = stock_id_to_code6(sid)

            for pno in range(1, args.pages + 1):
                list_url = f"https://guba.eastmoney.com/list,{code6}.html" if pno == 1 else f"https://guba.eastmoney.com/list,{code6}_{pno}.html"

                ok = False
                last_html = ""
                for attempt in range(1, args.retries + 1):
                    try:
                        page.goto(list_url, wait_until="domcontentloaded", timeout=args.goto_timeout)

                        # 鉁?涓嶇瓑 networkidle锛岀洿鎺ョ瓑鈥滃笘瀛愰摼鎺ュ嚭鐜扳€?
                        # 鑲″惂甯栧瓙閾炬帴閫氬父鍖呭惈 /read, 鎴?/news,
                        page.wait_for_selector('a[href*="/read,"],a[href*="/news,"]', timeout=args.selector_timeout)

                        # 杞婚噺婊氬姩瑙﹀彂鎳掑姞杞?
                        page.mouse.wheel(0, 1200)
                        time.sleep(0.3)

                        last_html = page.content()
                        ok = True
                        break
                    except PWTimeout:
                        last_html = page.content()
                        save_debug(out_dir, sid, pno, page, last_html, tag=f"timeout_try{attempt}")
                        backoff = args.sleep * attempt * 1.8
                        print(f"鈿狅笍 timeout: {sid} p{pno} try{attempt}/{args.retries}  backoff={backoff:.1f}s")
                        time.sleep(backoff)
                    except Exception as e:
                        last_html = page.content()
                        save_debug(out_dir, sid, pno, page, last_html, tag=f"error_try{attempt}")
                        backoff = args.sleep * attempt * 1.8
                        print(f"鈿狅笍 error: {sid} p{pno} try{attempt}/{args.retries}  {e}  backoff={backoff:.1f}s")
                        time.sleep(backoff)

                if not ok:
                    # 璺宠繃杩欎竴椤?
                    continue

                items = parse_recent_posts_from_list(last_html)

                new_rows_page = 0
                for it in items:
                    has_time = bool(it["time_hhmm"] or it["date_mmdd"] or it["relative"])
                    if (not has_time) and (not args.keep_without_time):
                        continue
                    if it["url"] in seen_urls:
                        continue
                    seen_urls.add(it["url"])
                    rows.append({
                        "stock_id": sid,
                        "publish_date": today,
                        "time_hhmm": it["time_hhmm"],
                        "date_mmdd": it["date_mmdd"],
                        "relative": it["relative"],
                        "title": it["title"],
                        "url": it["url"],
                        "source": "eastmoney_guba_recent",
                    })
                    new_rows_page += 1

                print(f"{sid} p{pno}: links={len(items)} new_rows_page={new_rows_page} new_rows_total={len(rows)}")
                time.sleep(args.sleep)

        ctx.storage_state(path=args.storage_state)
        ctx.close()
        browser.close()

    if rows:
        pd.DataFrame(rows).to_csv(raw_path, mode="a", header=False, index=False, encoding="utf-8-sig")

    df = read_csv_safely(raw_path)
    if not df.empty:
        daily = df.groupby(["stock_id", "publish_date"], as_index=False).agg(
            guba_count=("title", "count"),
            guba_text=("title", lambda s: "\n".join([x for x in s if isinstance(x, str) and x.strip()])),
        )
        daily.to_csv(daily_path, index=False, encoding="utf-8-sig")

    print("\n鉁?Done.")
    print(f"New rows appended today: {len(rows)}")
    print(f"Raw: {raw_path}")
    print(f"Daily: {daily_path}")
    print(f"Debug: {(Path('results/debug_pages')).resolve()}")

if __name__ == "__main__":
    main()

#鍓嶇疆锛?python guba_login_once.py
#娴嬭瘯锛歱ython step2_guba_daily_incremental.py --limit_stocks 1 --pages 1 --headless 0 --dedupe_scope day
#鍏ㄩ噺锛歱ython step2_guba_daily_incremental.py --pages 2 --headless 0 --dedupe_scope day --sleep 4.0




