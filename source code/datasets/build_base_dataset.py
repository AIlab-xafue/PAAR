import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prices_csv", default="data/interim/prices_master.csv")
    ap.add_argument("--disclosure_csv", default="data/interim/disclosure_fulltext_daily.csv")
    ap.add_argument("--out_csv", default="data/final/dataset_2025_base.csv")
    args = ap.parse_args()

    prices_path = Path(args.prices_csv)
    disclosure_path = Path(args.disclosure_csv)
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prices = pd.read_csv(prices_path, dtype=str)
    prices["trade_date"] = pd.to_datetime(prices["trade_date"], errors="coerce")

    disclosure = pd.read_csv(disclosure_path, dtype=str, encoding="utf-8-sig")
    disclosure["trade_date"] = pd.to_datetime(disclosure["trade_date"], errors="coerce")

    merged = prices.merge(
        disclosure[["stock_id", "trade_date", "disclosure_fulltext", "pdf_count", "need_ocr_count"]],
        on=["stock_id", "trade_date"],
        how="left",
    )

    merged["disclosure_fulltext"] = merged["disclosure_fulltext"].fillna("")
    for col in ["pdf_count", "need_ocr_count"]:
        merged[col] = pd.to_numeric(merged[col], errors="coerce").fillna(0).astype(int)

    merged.to_csv(out_path, index=False, encoding="utf-8-sig")

    print(f"saved {len(merged):,} rows -> {out_path}")
    ratio = (merged["disclosure_fulltext"].str.len() > 0).mean()
    print(f"with_disclosure={ratio:.4f}")


if __name__ == "__main__":
    main()
