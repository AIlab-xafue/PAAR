import argparse
import time
from pathlib import Path

import akshare as ak
import pandas as pd
from tqdm import tqdm


COLUMN_MAP = {
    "日期": "trade_date",
    "开盘": "open",
    "收盘": "close",
    "最高": "high",
    "最低": "low",
    "成交量": "volume",
    "成交额": "amount",
    "振幅": "amplitude",
    "涨跌幅": "pct_chg",
    "涨跌额": "change",
    "换手率": "turnover",
}


def read_csv_safely(path: Path) -> pd.DataFrame:
    for enc in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
        try:
            return pd.read_csv(path, dtype=str, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, dtype=str, encoding="gb18030", errors="replace")


def detect_stock_col(df: pd.DataFrame) -> str:
    candidates = ["stock_id", "StockID", "symbol", "代码", "股票代码", "证券代码", "ts_code"]
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(f"Cannot find stock code column. Columns: {list(df.columns)}")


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


def stock_id_to_symbol(stock_id: str) -> str:
    return stock_id.split(".")[0].zfill(6)


def fetch_one(symbol: str, start_yyyymmdd: str, end_yyyymmdd: str, adjust: str, retries: int, sleep: float) -> pd.DataFrame:
    last_error = None
    for attempt in range(retries):
        try:
            df = ak.stock_zh_a_hist(
                symbol=symbol,
                period="daily",
                start_date=start_yyyymmdd,
                end_date=end_yyyymmdd,
                adjust=adjust,
            )
            return df if df is not None else pd.DataFrame()
        except Exception as exc:
            last_error = exc
            time.sleep(sleep * (attempt + 1))
    raise RuntimeError(f"Fetch failed for {symbol}: {last_error}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stocks_csv", default="data/reference/stocks_master.csv")
    ap.add_argument("--start", default="20250101")
    ap.add_argument("--end", default="20251231")
    ap.add_argument("--adjust", default="qfq")
    ap.add_argument("--thr", type=float, default=0.01)
    ap.add_argument("--out_dir", default="data/interim")
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--sleep", type=float, default=1.0)
    args = ap.parse_args()

    stocks = read_csv_safely(Path(args.stocks_csv))
    stock_col = detect_stock_col(stocks)
    stock_ids = sorted({normalize_stock_id(v) for v in stocks[stock_col].dropna().tolist() if normalize_stock_id(v)})
    if not stock_ids:
        raise RuntimeError(f"No valid stock ids found in {args.stocks_csv}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    failed = []

    for stock_id in tqdm(stock_ids, desc="Fetching price history"):
        try:
            df = fetch_one(
                symbol=stock_id_to_symbol(stock_id),
                start_yyyymmdd=args.start,
                end_yyyymmdd=args.end,
                adjust=args.adjust,
                retries=args.retries,
                sleep=args.sleep,
            )
            if df.empty:
                failed.append((stock_id, "empty"))
                continue

            df = df.rename(columns=COLUMN_MAP)
            keep_cols = [c for c in ["trade_date", "open", "high", "low", "close", "volume", "amount"] if c in df.columns]
            df = df[keep_cols].copy()
            df["stock_id"] = stock_id
            df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")
            for col in ["open", "high", "low", "close", "volume", "amount"]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            df = df.dropna(subset=["trade_date", "close"]).sort_values("trade_date")
            all_rows.append(df)
        except Exception as exc:
            failed.append((stock_id, str(exc)))

    if not all_rows:
        raise RuntimeError("No price rows fetched.")

    prices = pd.concat(all_rows, ignore_index=True).sort_values(["stock_id", "trade_date"]).reset_index(drop=True)
    prices["close_t1"] = prices.groupby("stock_id")["close"].shift(-1)
    prices["ret_t1"] = (prices["close_t1"] - prices["close"]) / prices["close"]
    prices["label_3c"] = "neutral"
    prices.loc[prices["ret_t1"] > args.thr, "label_3c"] = "up"
    prices.loc[prices["ret_t1"] < -args.thr, "label_3c"] = "down"
    prices = prices.dropna(subset=["ret_t1"]).reset_index(drop=True)

    csv_path = out_dir / "prices_master.csv"
    parquet_path = out_dir / "prices_master.parquet"
    prices.to_csv(csv_path, index=False, encoding="utf-8-sig")
    prices.to_parquet(parquet_path, index=False)

    if failed:
        pd.DataFrame(failed, columns=["stock_id", "reason"]).to_csv(
            out_dir / "prices_failed.csv", index=False, encoding="utf-8-sig"
        )

    print(f"saved {len(prices):,} rows -> {csv_path}")
    print(f"saved parquet -> {parquet_path}")


if __name__ == "__main__":
    main()
