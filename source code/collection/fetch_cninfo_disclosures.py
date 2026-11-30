import argparse
import time
from bisect import bisect_left
from pathlib import Path

import akshare as ak
import pandas as pd
from tqdm import tqdm


def read_csv_safely(path: Path) -> pd.DataFrame:
    for enc in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
        try:
            return pd.read_csv(path, dtype=str, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, dtype=str, encoding="gb18030", errors="replace")


def normalize_stock_id(value: str) -> str:
    value = str(value or "").strip()
    if not value:
        return ""
    if "." in value:
        code, exchange = value.split(".", 1)
        code = "".join(ch for ch in code if ch.isdigit()).zfill(6)
        exchange = exchange.upper()
        if exchange.startswith("SH"):
            return f"{code}.SH"
        if exchange.startswith("SZ"):
            return f"{code}.SZ"
        return f"{code}.{'SH' if code.startswith('6') else 'SZ'}"
    code = "".join(ch for ch in value if ch.isdigit()).zfill(6)
    return f"{code}.{'SH' if code.startswith('6') else 'SZ'}"


def stock_id_to_code(stock_id: str) -> str:
    return stock_id.split(".")[0].zfill(6)


def build_trade_calendar(prices_csv: Path) -> dict[str, list[pd.Timestamp]]:
    prices = read_csv_safely(prices_csv)
    prices["trade_date"] = pd.to_datetime(prices["trade_date"], errors="coerce").dt.normalize()
    prices = prices.dropna(subset=["stock_id", "trade_date"])
    return {sid: sorted(group["trade_date"].unique()) for sid, group in prices.groupby("stock_id")}


def align_to_next_trade_day(dt: pd.Timestamp, trade_days: list[pd.Timestamp]) -> pd.Timestamp | None:
    if dt is None or pd.isna(dt):
        return None
    dt = pd.Timestamp(dt).normalize()
    idx = bisect_left(trade_days, dt)
    if idx >= len(trade_days):
        return None
    return trade_days[idx]


def pick_col(df: pd.DataFrame, candidates: list[str]) -> str:
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(f"Cannot find any of columns: {candidates}. Actual columns: {list(df.columns)}")


def fetch_cninfo_one(symbol6: str, start_yyyymmdd: str, end_yyyymmdd: str, market: str, retries: int, sleep: float) -> pd.DataFrame:
    last_error = None
    for attempt in range(retries):
        try:
            df = ak.stock_zh_a_disclosure_report_cninfo(
                symbol=symbol6,
                market=market,
                keyword="",
                category="",
                start_date=start_yyyymmdd,
                end_date=end_yyyymmdd,
            )
            return df if df is not None else pd.DataFrame()
        except Exception as exc:
            last_error = exc
            time.sleep(sleep * (attempt + 1))
    raise RuntimeError(f"CNINFO fetch failed for {symbol6}: {last_error}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stocks_csv", default="data/reference/stocks_master.csv")
    ap.add_argument("--prices_csv", default="data/interim/prices_master.csv")
    ap.add_argument("--out_dir", default="data/interim")
    ap.add_argument("--start", default="20250101")
    ap.add_argument("--end", default="20251231")
    ap.add_argument("--market", default="沪深京")
    ap.add_argument("--sleep", type=float, default=1.0)
    ap.add_argument("--retries", type=int, default=3)
    args = ap.parse_args()

    stocks = read_csv_safely(Path(args.stocks_csv))
    if "stock_id" not in stocks.columns:
        raise ValueError(f"{args.stocks_csv} must contain stock_id column")

    stock_ids = sorted({normalize_stock_id(v) for v in stocks["stock_id"].dropna().tolist() if normalize_stock_id(v)})
    trade_calendar = build_trade_calendar(Path(args.prices_csv))

    rows = []
    failed = []

    for stock_id in tqdm(stock_ids, desc="Fetching CNINFO disclosures"):
        if stock_id not in trade_calendar:
            failed.append((stock_id, "missing_trade_calendar"))
            continue

        try:
            df = fetch_cninfo_one(
                symbol6=stock_id_to_code(stock_id),
                start_yyyymmdd=args.start,
                end_yyyymmdd=args.end,
                market=args.market,
                retries=args.retries,
                sleep=args.sleep,
            )
            if df.empty:
                continue

            title_col = pick_col(df, ["公告标题", "标题", "公告名称"])
            time_col = pick_col(df, ["公告时间", "发布时间", "时间"])
            url_col = pick_col(df, ["公告链接", "链接", "URL", "url"])

            df = df[[title_col, time_col, url_col]].copy()
            df.columns = ["title", "publish_time", "url"]
            df["publish_time"] = pd.to_datetime(df["publish_time"], errors="coerce")
            df = df.dropna(subset=["publish_time", "url"])
            df["trade_date"] = df["publish_time"].apply(lambda x: align_to_next_trade_day(x, trade_calendar[stock_id]))
            df = df.dropna(subset=["trade_date"])
            df["stock_id"] = stock_id
            rows.append(df[["stock_id", "trade_date", "publish_time", "title", "url"]])
            time.sleep(args.sleep)
        except Exception as exc:
            failed.append((stock_id, str(exc)))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if rows:
        raw = pd.concat(rows, ignore_index=True).sort_values(["stock_id", "trade_date", "publish_time"])
    else:
        raw = pd.DataFrame(columns=["stock_id", "trade_date", "publish_time", "title", "url"])

    raw.to_csv(out_dir / "disclosure_raw.csv", index=False, encoding="utf-8-sig")

    daily = (
        raw.groupby(["stock_id", "trade_date"], dropna=False)
        .agg(
            disclosure_count=("url", "count"),
            title_concat=("title", lambda s: " [SEP] ".join(pd.Series(s).fillna("").astype(str).tolist())),
        )
        .reset_index()
    )
    daily.to_csv(out_dir / "disclosure_daily.csv", index=False, encoding="utf-8-sig")

    if failed:
        pd.DataFrame(failed, columns=["stock_id", "reason"]).to_csv(
            out_dir / "disclosure_failed.csv", index=False, encoding="utf-8-sig"
        )

    print(f"saved raw -> {out_dir / 'disclosure_raw.csv'}")
    print(f"saved daily -> {out_dir / 'disclosure_daily.csv'}")


if __name__ == "__main__":
    main()
