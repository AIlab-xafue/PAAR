import argparse
from pathlib import Path
import re
import csv

import pandas as pd
from tqdm import tqdm
import pdfplumber


def clean_text(s: str) -> str:
    """
    鏇磋€愯剰锛氭竻鐞嗘帶鍒跺瓧绗︺€佺粺涓€鎹㈣銆佸帇缂╁浣欑┖鐧?
    """
    if s is None:
        return ""
    s = str(s)

    # 娓呯悊甯歌鈥滆剰瀛楃鈥?
    s = s.replace("\x00", "")  # NULL
    s = s.replace("\r\n", "\n").replace("\r", "\n")

    # 鍘嬬缉绌虹櫧
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r"\n[ \t]+\n", "\n\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)

    # 鍘绘帀琛屽熬澶氫綑绌烘牸
    s = "\n".join([line.rstrip() for line in s.split("\n")])

    return s.strip()


def extract_pdf_text(pdf_path: Path, max_pages: int = 60) -> str:
    parts = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        n = min(len(pdf.pages), max_pages)
        for i in range(n):
            t = pdf.pages[i].extract_text() or ""
            if t.strip():
                parts.append(t)
    return clean_text("\n".join(parts))


def write_cache_csv(df: pd.DataFrame, path: Path):
    """
    CSV 鍐欏叆鍔?escapechar/quoting锛岄伩鍏?_csv.Error 宕╂簝
    """
    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
        quoting=csv.QUOTE_MINIMAL,
        escapechar="\\",
        lineterminator="\n",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf_root", type=str, default="data/raw/cninfo_pdfs")
    ap.add_argument("--out_dir", type=str, default="data/interim")
    ap.add_argument("--max_pages", type=int, default=60)
    ap.add_argument("--min_chars", type=int, default=80)
    ap.add_argument("--flush_every", type=int, default=200, help="Flush cache every N PDFs")
    args = ap.parse_args()

    pdf_root = Path(args.pdf_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_csv = out_dir / "disclosure_pdf_text_cache.csv"        # 鏂偣缂撳瓨锛圕SV锛?
    cache_parquet = out_dir / "disclosure_pdf_text_cache.parquet"  # 鏂偣缂撳瓨锛圥arquet锛屾帹鑽愶級
    daily_csv = out_dir / "disclosure_fulltext_daily.csv"
    daily_parquet = out_dir / "disclosure_fulltext_daily.parquet"

    pdf_files = list(pdf_root.rglob("*.pdf"))
    if not pdf_files:
        raise RuntimeError(f"鏈湪 {pdf_root} 涓嬫壘鍒颁换浣?PDF")

    # --- 璇诲彇缂撳瓨锛氫紭鍏?parquet锛堟洿绋筹級锛屾病鏈夊啀璇?CSV ---
    cache_df = None
    done = set()

    if cache_parquet.exists():
        try:
            cache_df = pd.read_parquet(cache_parquet)
        except Exception:
            cache_df = None

    if cache_df is None and cache_csv.exists():
        # 璇?CSV 鏃朵篃瑕佸閿欑紪鐮?
        for enc in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
            try:
                cache_df = pd.read_csv(cache_csv, dtype=str, encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        if cache_df is None:
            cache_df = pd.read_csv(cache_csv, dtype=str, encoding="gb18030", errors="replace")

    if cache_df is None:
        cache_df = pd.DataFrame(columns=[
            "stock_id", "trade_date", "pdf_path", "text", "text_len", "need_ocr", "extract_error"
        ])

    if "pdf_path" in cache_df.columns:
        done = set(cache_df["pdf_path"].astype(str).tolist())
    else:
        done = set()

    # 淇濊瘉鏁板€煎垪鍙敤
    for c in ["text_len", "need_ocr"]:
        if c in cache_df.columns:
            cache_df[c] = pd.to_numeric(cache_df[c], errors="coerce")

    rows = []
    processed = 0

    for p in tqdm(pdf_files, desc="Extracting (resume)"):
        sp = str(p)
        if sp in done:
            continue

        # 鐩綍缁撴瀯锛歝ninfo_pdfs/<stock_id>/<trade_date>/<xxx>.pdf
        try:
            stock_id = p.parents[1].name
            trade_date = p.parents[0].name
        except Exception:
            stock_id = ""
            trade_date = ""

        extract_error = ""
        try:
            text = extract_pdf_text(p, max_pages=args.max_pages)
        except Exception as e:
            text = ""
            extract_error = repr(e)

        # 鍐嶆竻鐞嗕竴娆★紝閬垮厤鏋佺瀛楃
        text = clean_text(text)

        need_ocr = 1 if len(text) < args.min_chars else 0

        rows.append({
            "stock_id": stock_id,
            "trade_date": trade_date,
            "pdf_path": sp,
            "text": text,
            "text_len": len(text),
            "need_ocr": need_ocr,
            "extract_error": extract_error,
        })
        processed += 1

        # 鉁?瀹氭湡钀界洏锛氬厛鎷兼帴锛屽啀鍚屾椂鍐?parquet + csv
        if processed % args.flush_every == 0:
            cache_df = pd.concat([cache_df, pd.DataFrame(rows)], ignore_index=True)
            rows = []

            # 绫诲瀷瑙勬暣
            cache_df["text_len"] = pd.to_numeric(cache_df["text_len"], errors="coerce").fillna(0).astype(int)
            cache_df["need_ocr"] = pd.to_numeric(cache_df["need_ocr"], errors="coerce").fillna(0).astype(int)

            # 鍐?parquet锛堟帹鑽愶級
            cache_df.to_parquet(cache_parquet, index=False)

            # 鍐?csv锛堝吋瀹癸級
            write_cache_csv(cache_df, cache_csv)

    # 鏀跺熬钀界洏
    if rows:
        cache_df = pd.concat([cache_df, pd.DataFrame(rows)], ignore_index=True)
        rows = []

        cache_df["text_len"] = pd.to_numeric(cache_df["text_len"], errors="coerce").fillna(0).astype(int)
        cache_df["need_ocr"] = pd.to_numeric(cache_df["need_ocr"], errors="coerce").fillna(0).astype(int)

        cache_df.to_parquet(cache_parquet, index=False)
        write_cache_csv(cache_df, cache_csv)

    # --- 鐢熸垚鑱氬悎 daily ---
    if "text_len" not in cache_df.columns:
        cache_df["text_len"] = 0
    if "need_ocr" not in cache_df.columns:
        cache_df["need_ocr"] = 0

    cache_df["text_len"] = pd.to_numeric(cache_df["text_len"], errors="coerce").fillna(0).astype(int)
    cache_df["need_ocr"] = pd.to_numeric(cache_df["need_ocr"], errors="coerce").fillna(0).astype(int)

    def join_text(series: pd.Series) -> str:
        xs = [x for x in series.tolist() if isinstance(x, str) and x.strip()]
        return "\n\n".join(xs)

    daily = cache_df.groupby(["stock_id", "trade_date"], as_index=False).agg(
        pdf_count=("pdf_path", "count"),
        disclosure_fulltext=("text", join_text),
        total_text_len=("text_len", "sum"),
        need_ocr_count=("need_ocr", "sum"),
        error_count=("extract_error", lambda s: int(sum(1 for x in s.tolist() if isinstance(x, str) and x.strip()))),
    )

    daily.to_csv(daily_csv, index=False, encoding="utf-8-sig")
    daily.to_parquet(daily_parquet, index=False)

    print("\n鉁?Done (resume, robust).")
    print(f"cache rows={len(cache_df):,}  daily rows={len(daily):,}")
    print(f"Saved cache: {cache_csv}")
    print(f"Saved cache: {cache_parquet}")
    print(f"Saved: {daily_csv}")
    print(f"Saved: {daily_parquet}")


if __name__ == "__main__":
    main()

#杩愯锛歱ython step2_6_extract_pdf_text_resume.py --pdf_root cninfo_pdfs --out_dir . --max_pages 60 --flush_every 200

