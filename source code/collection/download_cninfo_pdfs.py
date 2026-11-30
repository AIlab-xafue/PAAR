import argparse
import hashlib
import re
import time
from pathlib import Path

import pandas as pd
from playwright.sync_api import TimeoutError as PWTimeout
from playwright.sync_api import sync_playwright
from tqdm import tqdm


def read_csv_safely(path: Path) -> pd.DataFrame:
    for enc in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
        try:
            return pd.read_csv(path, dtype=str, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, dtype=str, encoding="gb18030", errors="replace")


def safe_filename(value: str, maxlen: int = 120) -> str:
    value = re.sub(r"[\\/:*?\"<>|]+", "_", str(value or ""))
    value = value.strip().strip("_")
    return value[:maxlen] if value else "untitled"


def url_hash(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]


def download_one(page, url: str, out_pdf: Path, timeout_ms: int = 30000) -> bool:
    page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
    page.wait_for_timeout(800)

    selectors = [
        'text=公告下载',
        'text=下载公告',
        'a:has-text("公告下载")',
        'button:has-text("公告下载")',
        'a:has-text("下载")',
        'button:has-text("下载")',
    ]

    for selector in selectors:
        try:
            locator = page.locator(selector).first
            if locator.count() == 0:
                continue
            with page.expect_download(timeout=timeout_ms) as download_info:
                locator.click(timeout=timeout_ms)
            download = download_info.value
            out_pdf.parent.mkdir(parents=True, exist_ok=True)
            download.save_as(str(out_pdf))
            return out_pdf.exists() and out_pdf.stat().st_size > 0
        except PWTimeout:
            continue
        except Exception:
            continue
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--disclosure_raw", default="data/interim/disclosure_raw.csv")
    ap.add_argument("--out_dir", default="data/raw/cninfo_pdfs")
    ap.add_argument("--headless", type=int, default=1, help="1=headless, 0=visible browser")
    ap.add_argument("--sleep", type=float, default=0.5, help="Sleep seconds between downloads")
    ap.add_argument("--max", type=int, default=0, help="Only download the first N rows; 0 means all")
    args = ap.parse_args()

    df = read_csv_safely(Path(args.disclosure_raw))
    required = {"url", "title", "stock_id", "trade_date"}
    if not required.issubset(df.columns):
        raise ValueError(f"{args.disclosure_raw} must contain columns {sorted(required)}")

    df = df.dropna(subset=["url"]).copy()
    df["url"] = df["url"].astype(str).str.strip()
    df["title"] = df["title"].fillna("").astype(str)
    if args.max and args.max > 0:
        df = df.head(args.max).copy()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def output_path(row: pd.Series) -> Path:
        return out_dir / str(row["stock_id"]) / str(row["trade_date"]) / f"{url_hash(row['url'])}_{safe_filename(row['title'])}.pdf"

    success = 0
    failed = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=bool(args.headless))
        context = browser.new_context(accept_downloads=True)
        page = context.new_page()

        for _, row in tqdm(df.iterrows(), total=len(df), desc="Downloading CNINFO PDFs"):
            pdf_path = output_path(row)
            if pdf_path.exists() and pdf_path.stat().st_size > 0:
                success += 1
                continue

            try:
                ok = download_one(page, row["url"], pdf_path)
                if ok:
                    success += 1
                else:
                    failed.append((row["stock_id"], row["trade_date"], row["url"], "download_button_not_found"))
            except Exception as exc:
                failed.append((row["stock_id"], row["trade_date"], row["url"], str(exc)))

            time.sleep(args.sleep)

        context.close()
        browser.close()

    if failed:
        pd.DataFrame(failed, columns=["stock_id", "trade_date", "url", "reason"]).to_csv(
            out_dir / "download_failed.csv", index=False, encoding="utf-8-sig"
        )

    print(f"done: {success}/{len(df)} downloaded")


if __name__ == "__main__":
    main()
