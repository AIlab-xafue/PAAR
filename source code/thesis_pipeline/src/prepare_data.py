import argparse
from pathlib import Path

from common import ensure_dir, load_dataset, save_json, summarize_split, time_split_by_global_date


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.2)
    args = parser.parse_args()

    outdir = ensure_dir(args.output_dir)
    df = load_dataset(args.data_path)
    splits = time_split_by_global_date(df, args.train_ratio, args.val_ratio, args.test_ratio)

    split_info = {
        "data_path": args.data_path,
        "n_rows": int(len(df)),
        "n_stocks": int(df["stock_id"].nunique()),
        "n_dates": int(df["trade_date"].nunique()),
        "global_date_min": str(df["trade_date"].min().date()),
        "global_date_max": str(df["trade_date"].max().date()),
        "train": summarize_split(df, splits["train"]),
        "val": summarize_split(df, splits["val"]),
        "test": summarize_split(df, splits["test"]),
    }
    save_json(split_info, str(Path(outdir) / "split_info.json"))

    df_out = df[[
        "stock_id", "trade_date", "label_3c", "label_id", "has_text", "text_len", "pdf_count",
        "need_ocr_count", "ocr_ratio", "keyword_hits"
    ]].copy()
    df_out["split"] = ""
    for split_name, mask in splits.items():
        df_out.loc[mask, "split"] = split_name
    df_out.to_csv(Path(outdir) / "split_assignments.csv", index=False, encoding="utf-8-sig")

    print("[OK] 数据预处理完成")
    print(f"输出目录: {outdir}")
    print("请先打开 split_info.json 检查时间切分是否正确。")


if __name__ == "__main__":
    main()
