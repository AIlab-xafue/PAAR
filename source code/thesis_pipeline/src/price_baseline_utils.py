from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

B1_NUMERIC_COLS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "ret_1",
    "ret_2",
    "ret_3",
    "ret_5",
    "hl_spread",
    "oc_spread",
    "vol_chg_1",
    "amt_chg_1",
    "ma5_gap",
    "ma10_gap",
    "ret_vol_5",
    "ret_vol_10",
    "volume_z_5",
    "amount_z_5",
    "log_volume",
    "log_amount",
    "pdf_count",
    "ocr_ratio",
    "has_text",
    "text_len",
    "keyword_hits",
]

DEEP_STATIC_NUMERIC_COLS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "log_volume",
    "log_amount",
    "ret_1",
    "ret_2",
    "ret_3",
    "ret_5",
    "ret_10",
    "ret_20",
    "hl_spread",
    "oc_spread",
    "open_gap",
    "vol_chg_1",
    "amt_chg_1",
    "ma5_gap",
    "ma10_gap",
    "ma20_gap",
    "ret_vol_5",
    "ret_vol_10",
    "ret_vol_20",
    "volume_z_5",
    "volume_z_10",
    "amount_z_5",
    "amount_z_10",
    "rsi14",
    "macd",
    "macd_signal",
    "macd_hist",
    "bb_width",
    "atr14",
    "pdf_count",
    "ocr_ratio",
    "has_text",
    "text_len",
    "keyword_hits",
]

DEEP_SEQUENCE_FEATURE_COLS = [
    "ret_1",
    "ret_2",
    "ret_3",
    "ret_5",
    "ret_10",
    "ret_20",
    "hl_spread",
    "oc_spread",
    "open_gap",
    "vol_chg_1",
    "amt_chg_1",
    "ma5_gap",
    "ma10_gap",
    "ma20_gap",
    "ret_vol_5",
    "ret_vol_10",
    "ret_vol_20",
    "volume_z_5",
    "volume_z_10",
    "amount_z_5",
    "amount_z_10",
    "rsi14",
    "macd",
    "macd_signal",
    "macd_hist",
    "bb_width",
    "atr14",
]

PRICE_CAT_COLS = ["stock_id"]
MODEL_NAME_MAP = {
    "mlp": "B2_price_mlp",
    "lstm": "B3_price_lstm",
    "gru": "B4_price_gru",
    "tcn": "B5_price_tcn",
    "transformer": "B6_price_transformer",
    "lstm_attn": "B7_price_lstm_attn",
    "gru_attn": "B13_price_gru_attn",
    "informer": "B15_price_informer",
}


def _safe_pct_change(series: pd.Series, periods: int = 1) -> pd.Series:
    return series.pct_change(periods=periods).replace([np.inf, -np.inf], np.nan)


def _rolling_ratio(series: pd.Series, window: int) -> pd.Series:
    baseline = series.rolling(window, min_periods=max(2, window // 2)).mean()
    return series / baseline.replace(0, np.nan) - 1.0


def _rolling_vol(close_series: pd.Series, window: int) -> pd.Series:
    return close_series.pct_change().rolling(window, min_periods=max(2, window // 2)).std()


def build_price_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["stock_id", "trade_date"]).copy()
    g = df.groupby("stock_id", group_keys=False)

    prev_close = g["close"].shift(1)
    close_diff = g["close"].diff()
    gain = close_diff.clip(lower=0.0)
    loss = -close_diff.clip(upper=0.0)

    df["ret_1"] = _safe_pct_change(g["close"], 1)
    df["ret_2"] = _safe_pct_change(g["close"], 2)
    df["ret_3"] = _safe_pct_change(g["close"], 3)
    df["ret_5"] = _safe_pct_change(g["close"], 5)
    df["ret_10"] = _safe_pct_change(g["close"], 10)
    df["ret_20"] = _safe_pct_change(g["close"], 20)

    df["hl_spread"] = (df["high"] - df["low"]) / df["close"].replace(0, np.nan)
    df["oc_spread"] = (df["close"] - df["open"]) / df["open"].replace(0, np.nan)
    df["open_gap"] = (df["open"] - prev_close) / prev_close.replace(0, np.nan)
    df["vol_chg_1"] = _safe_pct_change(g["volume"], 1)
    df["amt_chg_1"] = _safe_pct_change(g["amount"], 1)

    ma5 = g["close"].transform(lambda s: s.rolling(5, min_periods=2).mean())
    ma10 = g["close"].transform(lambda s: s.rolling(10, min_periods=3).mean())
    ma20 = g["close"].transform(lambda s: s.rolling(20, min_periods=5).mean())
    df["ma5_gap"] = df["close"] / ma5.replace(0, np.nan) - 1.0
    df["ma10_gap"] = df["close"] / ma10.replace(0, np.nan) - 1.0
    df["ma20_gap"] = df["close"] / ma20.replace(0, np.nan) - 1.0

    df["ret_vol_5"] = g["close"].transform(lambda s: _rolling_vol(s, 5))
    df["ret_vol_10"] = g["close"].transform(lambda s: _rolling_vol(s, 10))
    df["ret_vol_20"] = g["close"].transform(lambda s: _rolling_vol(s, 20))
    df["volume_z_5"] = g["volume"].transform(lambda s: _rolling_ratio(s, 5))
    df["volume_z_10"] = g["volume"].transform(lambda s: _rolling_ratio(s, 10))
    df["amount_z_5"] = g["amount"].transform(lambda s: _rolling_ratio(s, 5))
    df["amount_z_10"] = g["amount"].transform(lambda s: _rolling_ratio(s, 10))

    df["log_volume"] = np.log1p(df["volume"])
    df["log_amount"] = np.log1p(df["amount"])

    avg_gain = gain.groupby(df["stock_id"]).transform(lambda s: s.rolling(14, min_periods=3).mean())
    avg_loss = loss.groupby(df["stock_id"]).transform(lambda s: s.rolling(14, min_periods=3).mean())
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi14"] = 100.0 - (100.0 / (1.0 + rs))
    df["rsi14"] = df["rsi14"].fillna(50.0) / 100.0

    ema12 = g["close"].transform(lambda s: s.ewm(span=12, adjust=False).mean())
    ema26 = g["close"].transform(lambda s: s.ewm(span=26, adjust=False).mean())
    macd_raw = ema12 - ema26
    macd_signal_raw = macd_raw.groupby(df["stock_id"]).transform(lambda s: s.ewm(span=9, adjust=False).mean())
    close_safe = df["close"].replace(0, np.nan)
    df["macd"] = macd_raw / close_safe
    df["macd_signal"] = macd_signal_raw / close_safe
    df["macd_hist"] = (macd_raw - macd_signal_raw) / close_safe

    std20 = g["close"].transform(lambda s: s.rolling(20, min_periods=5).std())
    df["bb_width"] = (4.0 * std20) / ma20.replace(0, np.nan)

    true_range = pd.concat(
        [
            (df["high"] - df["low"]).abs(),
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = true_range.groupby(df["stock_id"]).transform(lambda s: s.rolling(14, min_periods=3).mean())
    df["atr14"] = atr14 / close_safe

    feature_cols = set(B1_NUMERIC_COLS + DEEP_STATIC_NUMERIC_COLS + DEEP_SEQUENCE_FEATURE_COLS)
    for col in feature_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return df


def assign_split_column(df: pd.DataFrame, splits: Dict[str, pd.Series]) -> pd.DataFrame:
    out = df.copy()
    out["split"] = ""
    for split_name, mask in splits.items():
        out.loc[mask, "split"] = split_name
    return out


def fit_standardizer(df: pd.DataFrame, feature_cols: List[str], train_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    arr = df[feature_cols].to_numpy(dtype=np.float32)
    train_arr = arr[train_mask]
    mean = np.nanmean(train_arr, axis=0)
    std = np.nanstd(train_arr, axis=0)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    std = np.where(np.isfinite(std) & (std >= 1e-6), std, 1.0)
    return mean.astype(np.float32), std.astype(np.float32)


def transform_features(df: pd.DataFrame, feature_cols: List[str], mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    arr = df[feature_cols].to_numpy(dtype=np.float32)
    arr = np.where(np.isfinite(arr), arr, mean)
    return ((arr - mean) / std).astype(np.float32)


def build_sequence_array(
    df: pd.DataFrame,
    seq_values: np.ndarray,
    seq_len: int,
) -> Tuple[np.ndarray, np.ndarray]:
    n_rows, feat_dim = seq_values.shape
    seq_arr = np.zeros((n_rows, seq_len, feat_dim), dtype=np.float32)
    seq_mask = np.zeros((n_rows, seq_len), dtype=bool)

    for _, idx in df.groupby("stock_id").indices.items():
        positions = np.asarray(idx)
        stock_seq = seq_values[positions]
        for local_pos, global_pos in enumerate(positions):
            start = max(0, local_pos - seq_len + 1)
            window = stock_seq[start : local_pos + 1]
            length = len(window)
            seq_arr[global_pos, :length, :] = window
            seq_mask[global_pos, :length] = True
    return seq_arr, seq_mask


def save_predictions(df_sub: pd.DataFrame, probs: np.ndarray, out_path: Path) -> None:
    pred = probs.argmax(axis=1)
    out = pd.DataFrame(
        {
            "stock_id": df_sub["stock_id"].values,
            "trade_date": df_sub["trade_date"].dt.strftime("%Y-%m-%d").values,
            "label_true": df_sub["label_id"].values,
            "label_pred": pred,
            "p_down": probs[:, 0],
            "p_neutral": probs[:, 1],
            "p_up": probs[:, 2],
        }
    )
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
