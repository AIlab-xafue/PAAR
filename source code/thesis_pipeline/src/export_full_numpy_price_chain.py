from __future__ import annotations

import argparse
import ast
import pickle
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import numpy as np
import pandas as pd

from price_baseline_utils import (
    DEEP_SEQUENCE_FEATURE_COLS,
    DEEP_STATIC_NUMERIC_COLS,
    build_price_features,
    build_sequence_array,
    fit_standardizer,
    save_predictions,
    transform_features,
)


ROOT_DIR = Path(__file__).resolve().parents[3]
RESULTS_ROOT = ROOT_DIR / "results" / "thesis_pipeline"
DATA_PATH = ROOT_DIR / "data" / "final" / "dataset_2025_base.csv"
COMMON_PATH = Path(__file__).resolve().with_name("common.py")

LABEL2ID = {"down": 0, "neutral": 1, "up": 2}
PROB_COLS = ["p_down", "p_neutral", "p_up"]


class _StorageRef:
    def __init__(self, payload: tuple[Any, ...]) -> None:
        self.payload = payload


class _TensorRef:
    def __init__(self, *args: Any) -> None:
        self.args = args


class _FakeStorage:
    pass


def _rebuild_tensor(*args: Any) -> _TensorRef:
    return _TensorRef(*args)


class _TorchZipUnpickler(pickle.Unpickler):
    def persistent_load(self, pid: tuple[Any, ...]) -> _StorageRef:
        return _StorageRef(pid)

    def find_class(self, module: str, name: str) -> Any:
        if module == "torch._utils" and name.startswith("_rebuild_tensor"):
            return _rebuild_tensor
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        if module == "torch" and name.endswith("Storage"):
            return type(name, (_FakeStorage,), {})
        return super().find_class(module, name)


def _load_literal_from_common(name: str) -> Any:
    tree = ast.parse(COMMON_PATH.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return ast.literal_eval(node.value)
    raise KeyError(name)


def count_finance_keywords(text: Any, keywords: Iterable[str]) -> int:
    value = str(text or "")
    return int(sum(value.count(keyword) for keyword in keywords))


def load_dataset_no_sklearn(data_path: Path) -> pd.DataFrame:
    keywords = _load_literal_from_common("FINANCE_KEYWORDS")
    df = pd.read_csv(data_path)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values(["trade_date", "stock_id"]).reset_index(drop=True)
    df["disclosure_fulltext"] = df["disclosure_fulltext"].fillna("")
    df["pdf_count"] = pd.to_numeric(df["pdf_count"], errors="coerce").fillna(0).astype(int)
    df["need_ocr_count"] = pd.to_numeric(df["need_ocr_count"], errors="coerce").fillna(0).astype(int)
    df["has_text"] = (df["disclosure_fulltext"].str.len() > 0).astype(int)
    df["ocr_ratio"] = np.where(df["pdf_count"] > 0, df["need_ocr_count"] / df["pdf_count"], 0.0)
    df["text_len"] = df["disclosure_fulltext"].str.len()
    df["keyword_hits"] = df["disclosure_fulltext"].apply(lambda text: count_finance_keywords(text, keywords))
    df["label_id"] = df["label_3c"].map(LABEL2ID).astype(int)
    return df


def time_split_by_global_date(
    df: pd.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
) -> Dict[str, pd.Series]:
    del test_ratio
    unique_dates = sorted(df["trade_date"].dropna().unique())
    n_dates = len(unique_dates)
    train_end = int(n_dates * train_ratio)
    val_end = int(n_dates * (train_ratio + val_ratio))
    train_dates = set(unique_dates[:train_end])
    val_dates = set(unique_dates[train_end:val_end])
    splits = {
        "train": df["trade_date"].isin(train_dates),
        "val": df["trade_date"].isin(val_dates),
    }
    splits["test"] = ~(splits["train"] | splits["val"])
    return splits


def build_stock_mapping(df: pd.DataFrame) -> Tuple[Dict[str, int], np.ndarray]:
    stocks = sorted(df["stock_id"].unique().tolist())
    stock_to_idx = {stock_id: idx for idx, stock_id in enumerate(stocks)}
    return stock_to_idx, df["stock_id"].map(stock_to_idx).to_numpy(dtype=np.int64)


def build_bundle(data_path: Path, seq_len: int) -> Dict[str, Any]:
    df = load_dataset_no_sklearn(data_path)
    df = build_price_features(df)
    splits = time_split_by_global_date(df)
    df = df.copy()
    df["split"] = ""
    for split_name, mask in splits.items():
        df.loc[mask, "split"] = split_name
    df = df.sort_values(["stock_id", "trade_date"]).reset_index(drop=True)

    _, stock_idx = build_stock_mapping(df)
    train_mask = df["split"].eq("train").to_numpy()
    static_mean, static_std = fit_standardizer(df, DEEP_STATIC_NUMERIC_COLS, train_mask)
    seq_mean, seq_std = fit_standardizer(df, DEEP_SEQUENCE_FEATURE_COLS, train_mask)
    static_x = transform_features(df, DEEP_STATIC_NUMERIC_COLS, static_mean, static_std)
    seq_source = transform_features(df, DEEP_SEQUENCE_FEATURE_COLS, seq_mean, seq_std)
    seq_x, seq_mask = build_sequence_array(df, seq_source, seq_len)
    split_index = {split: np.flatnonzero(df["split"].eq(split).to_numpy()) for split in ["train", "val", "test"]}
    return {
        "df": df,
        "stock_idx": stock_idx,
        "static_x": static_x,
        "seq_x": seq_x,
        "seq_mask": seq_mask,
        "split_index": split_index,
    }


def load_torch_zip_state_dict(model_path: Path) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    with zipfile.ZipFile(model_path) as zf:
        obj = _TorchZipUnpickler(zf.open("model/data.pkl")).load()
        state: Dict[str, np.ndarray] = {}
        for key, tensor in obj["model_state_dict"].items():
            storage, storage_offset, shape, strides = tensor.args[:4]
            _, storage_type, storage_key, _, storage_size = storage.payload
            if not storage_type.__name__.endswith("FloatStorage"):
                raise TypeError(f"Unsupported storage type for {key}: {storage_type}")
            raw = zf.read(f"model/data/{storage_key}")
            arr = np.frombuffer(raw, dtype="<f4", count=int(storage_size)).copy()
            shape = tuple(int(x) for x in shape)
            strides = tuple(int(x) for x in strides)
            if storage_offset:
                arr = arr[int(storage_offset) :]
            expected_contiguous = tuple(np.cumprod((1,) + shape[:0:-1])[::-1]) if len(shape) > 1 else (1,)
            if len(shape) == 0:
                state[key] = arr[:1].reshape(())
            elif strides == expected_contiguous:
                state[key] = arr[: int(np.prod(shape))].reshape(shape)
            else:
                base = arr.reshape(-1)
                view = np.lib.stride_tricks.as_strided(
                    base,
                    shape=shape,
                    strides=tuple(stride * base.itemsize for stride in strides),
                )
                state[key] = np.array(view, copy=True)
        return state, obj["args"]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=axis, keepdims=True)


def linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return x @ weight.T + bias


def layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


def mlp_block(state: Dict[str, np.ndarray], prefix: str, x: np.ndarray) -> np.ndarray:
    x = linear(x, state[f"{prefix}.net.0.weight"], state[f"{prefix}.net.0.bias"])
    x = np.maximum(x, 0.0)
    x = layer_norm(x, state[f"{prefix}.net.2.weight"], state[f"{prefix}.net.2.bias"])
    x = linear(x, state[f"{prefix}.net.4.weight"], state[f"{prefix}.net.4.bias"])
    x = np.maximum(x, 0.0)
    x = layer_norm(x, state[f"{prefix}.net.6.weight"], state[f"{prefix}.net.6.bias"])
    return x


def lstm_layer(
    x: np.ndarray,
    mask: np.ndarray,
    weight_ih: np.ndarray,
    weight_hh: np.ndarray,
    bias_ih: np.ndarray,
    bias_hh: np.ndarray,
    reverse: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    n_rows, seq_len, _ = x.shape
    hidden_dim = weight_hh.shape[1]
    h = np.zeros((n_rows, hidden_dim), dtype=np.float32)
    c = np.zeros((n_rows, hidden_dim), dtype=np.float32)
    out = np.zeros((n_rows, seq_len, hidden_dim), dtype=np.float32)
    steps = range(seq_len - 1, -1, -1) if reverse else range(seq_len)
    for t in steps:
        active = mask[:, t]
        if not active.any():
            continue
        xt = x[active, t, :]
        gates = xt @ weight_ih.T + bias_ih + h[active] @ weight_hh.T + bias_hh
        i, f, g, o = np.split(gates, 4, axis=1)
        i = sigmoid(i)
        f = sigmoid(f)
        g = np.tanh(g)
        o = sigmoid(o)
        c_new = f * c[active] + i * g
        h_new = o * np.tanh(c_new)
        h[active] = h_new.astype(np.float32)
        c[active] = c_new.astype(np.float32)
        out[active, t, :] = h_new.astype(np.float32)
    return out, h


def gru_layer(
    x: np.ndarray,
    mask: np.ndarray,
    weight_ih: np.ndarray,
    weight_hh: np.ndarray,
    bias_ih: np.ndarray,
    bias_hh: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    n_rows, seq_len, _ = x.shape
    hidden_dim = weight_hh.shape[1]
    h = np.zeros((n_rows, hidden_dim), dtype=np.float32)
    out = np.zeros((n_rows, seq_len, hidden_dim), dtype=np.float32)
    w_ir, w_iz, w_in = np.split(weight_ih, 3, axis=0)
    w_hr, w_hz, w_hn = np.split(weight_hh, 3, axis=0)
    b_ir, b_iz, b_in = np.split(bias_ih, 3)
    b_hr, b_hz, b_hn = np.split(bias_hh, 3)
    for t in range(seq_len):
        active = mask[:, t]
        if not active.any():
            continue
        xt = x[active, t, :]
        hp = h[active]
        r = sigmoid(xt @ w_ir.T + b_ir + hp @ w_hr.T + b_hr)
        z = sigmoid(xt @ w_iz.T + b_iz + hp @ w_hz.T + b_hz)
        n = np.tanh(xt @ w_in.T + b_in + r * (hp @ w_hn.T + b_hn))
        h_new = (1.0 - z) * n + z * hp
        h[active] = h_new.astype(np.float32)
        out[active, t, :] = h_new.astype(np.float32)
    return out, h


def recurrent_logits(
    state: Dict[str, np.ndarray],
    seq_x: np.ndarray,
    seq_mask: np.ndarray,
    static_x: np.ndarray,
    stock_idx: np.ndarray,
    cell_type: str,
) -> np.ndarray:
    x = seq_x.astype(np.float32, copy=False)
    last_h = None
    for layer in range(2):
        if cell_type == "lstm":
            x, last_h = lstm_layer(
                x,
                seq_mask,
                state[f"rnn.weight_ih_l{layer}"],
                state[f"rnn.weight_hh_l{layer}"],
                state[f"rnn.bias_ih_l{layer}"],
                state[f"rnn.bias_hh_l{layer}"],
            )
        elif cell_type == "gru":
            x, last_h = gru_layer(
                x,
                seq_mask,
                state[f"rnn.weight_ih_l{layer}"],
                state[f"rnn.weight_hh_l{layer}"],
                state[f"rnn.bias_ih_l{layer}"],
                state[f"rnn.bias_hh_l{layer}"],
            )
        else:
            raise ValueError(cell_type)
    assert last_h is not None
    static_repr = mlp_block(state, "static_encoder", static_x)
    emb = state["stock_emb.weight"][stock_idx]
    features = np.concatenate([last_h, static_repr, emb], axis=1)
    x = linear(features, state["classifier.0.weight"], state["classifier.0.bias"])
    x = np.maximum(x, 0.0)
    return linear(x, state["classifier.3.weight"], state["classifier.3.bias"])


def bidirectional_lstm_logits(
    state: Dict[str, np.ndarray],
    seq_x: np.ndarray,
    seq_mask: np.ndarray,
    static_x: np.ndarray,
    stock_idx: np.ndarray,
) -> np.ndarray:
    x = seq_x.astype(np.float32, copy=False)
    hidden_pairs: list[Tuple[np.ndarray, np.ndarray]] = []
    for layer in range(2):
        fw_out, fw_h = lstm_layer(
            x,
            seq_mask,
            state[f"rnn.weight_ih_l{layer}"],
            state[f"rnn.weight_hh_l{layer}"],
            state[f"rnn.bias_ih_l{layer}"],
            state[f"rnn.bias_hh_l{layer}"],
        )
        bw_out, bw_h = lstm_layer(
            x,
            seq_mask,
            state[f"rnn.weight_ih_l{layer}_reverse"],
            state[f"rnn.weight_hh_l{layer}_reverse"],
            state[f"rnn.bias_ih_l{layer}_reverse"],
            state[f"rnn.bias_hh_l{layer}_reverse"],
            reverse=True,
        )
        hidden_pairs.append((fw_h, bw_h))
        x = np.concatenate([fw_out, bw_out], axis=2)

    logits = linear(x.reshape(-1, x.shape[-1]), state["attn_pool.score.weight"], state["attn_pool.score.bias"]).reshape(
        x.shape[0], x.shape[1]
    )
    logits = np.where(seq_mask, logits, -1e30)
    weights = softmax(logits, axis=1)
    weights = np.where(seq_mask, weights, 0.0)
    weights = weights / np.clip(weights.sum(axis=1, keepdims=True), 1e-6, None)
    seq_repr_attn = np.sum(x * weights[:, :, None], axis=1)
    seq_repr_last = np.concatenate(hidden_pairs[-1], axis=1)
    seq_repr = 0.5 * (seq_repr_attn + seq_repr_last)

    static_repr = mlp_block(state, "static_encoder", static_x)
    emb = state["stock_emb.weight"][stock_idx]
    features = np.concatenate([seq_repr, static_repr, emb], axis=1)
    x = linear(features, state["classifier.0.weight"], state["classifier.0.bias"])
    x = np.maximum(x, 0.0)
    return linear(x, state["classifier.3.weight"], state["classifier.3.bias"])


def predict_probs(
    model_dir: Path,
    bundle: Dict[str, Any],
    model_kind: str,
    batch_size: int,
) -> np.ndarray:
    state, _ = load_torch_zip_state_dict(model_dir / "model.pt")
    n_rows = len(bundle["df"])
    probs = np.zeros((n_rows, 3), dtype=np.float32)
    for start in range(0, n_rows, batch_size):
        end = min(start + batch_size, n_rows)
        seq_x = bundle["seq_x"][start:end]
        seq_mask = bundle["seq_mask"][start:end]
        static_x = bundle["static_x"][start:end]
        stock_idx = bundle["stock_idx"][start:end]
        if model_kind == "lstm_attn":
            logits = bidirectional_lstm_logits(state, seq_x, seq_mask, static_x, stock_idx)
        else:
            logits = recurrent_logits(state, seq_x, seq_mask, static_x, stock_idx, model_kind)
        probs[start:end] = softmax(logits, axis=1).astype(np.float32)
    return probs


def save_all_splits(df: pd.DataFrame, probs: np.ndarray, out_dir: Path, split_index: Dict[str, np.ndarray]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ["train", "val", "test"]:
        idx = split_index[split]
        save_predictions(df.iloc[idx].copy(), probs[idx], out_dir / f"{split}_predictions.csv")
    save_predictions(df.copy(), probs, out_dir / "all_predictions.csv")


def check_against_saved(out_dir: Path, split: str, probs: np.ndarray, df: pd.DataFrame, idx: np.ndarray) -> Dict[str, float]:
    saved_path = out_dir / f"{split}_predictions.csv"
    if not saved_path.exists():
        return {"rows": float(len(idx)), "max_abs_diff": float("nan"), "label_mismatch": float("nan")}
    saved = pd.read_csv(saved_path)
    current = pd.DataFrame(
        {
            "stock_id": df.iloc[idx]["stock_id"].values,
            "trade_date": df.iloc[idx]["trade_date"].dt.strftime("%Y-%m-%d").values,
            "p_down": probs[idx, 0],
            "p_neutral": probs[idx, 1],
            "p_up": probs[idx, 2],
            "label_pred": probs[idx].argmax(axis=1),
        }
    )
    merged = saved.merge(current, on=["stock_id", "trade_date"], suffixes=("_saved", "_numpy"), validate="one_to_one")
    diff = np.max(
        np.abs(
            merged[["p_down_saved", "p_neutral_saved", "p_up_saved"]].to_numpy(dtype=np.float64)
            - merged[["p_down_numpy", "p_neutral_numpy", "p_up_numpy"]].to_numpy(dtype=np.float64)
        )
    )
    mismatch = int((merged["label_pred_saved"] != merged["label_pred_numpy"]).sum())
    return {"rows": float(len(merged)), "max_abs_diff": float(diff), "label_mismatch": float(mismatch)}


def blend_probs(parts: Dict[str, np.ndarray], weights: Dict[str, float]) -> np.ndarray:
    out = np.zeros_like(next(iter(parts.values())), dtype=np.float64)
    for alias, weight in weights.items():
        out += float(weight) * parts[alias]
    return out.astype(np.float32)


def read_json(path: Path) -> Dict[str, Any]:
    import json

    return json.loads(path.read_text(encoding="utf-8"))


def apply_threshold_rule(probs: np.ndarray, down_thr: float, up_thr: float) -> np.ndarray:
    pred = probs.argmax(axis=1)
    neutral = pred == 1
    down = neutral & (probs[:, 0] >= down_thr) & (probs[:, 0] >= probs[:, 2])
    up = neutral & (probs[:, 2] >= up_thr) & (probs[:, 2] > probs[:, 0])
    pred = pred.copy()
    pred[down] = 0
    pred[up] = 2
    return pred


def write_threshold_predictions(df: pd.DataFrame, probs: np.ndarray, pred: np.ndarray, out_path: Path) -> None:
    out = pd.DataFrame(
        {
            "stock_id": df["stock_id"].values,
            "trade_date": df["trade_date"].dt.strftime("%Y-%m-%d").values,
            "label_true": df["label_id"].values,
            "label_pred": pred.astype(int),
            "p_down": probs[:, 0],
            "p_neutral": probs[:, 1],
            "p_up": probs[:, 2],
        }
    )
    out.to_csv(out_path, index=False, encoding="utf-8-sig")


def save_threshold_splits(df: pd.DataFrame, probs: np.ndarray, pred: np.ndarray, out_dir: Path, split_index: Dict[str, np.ndarray]) -> None:
    for split in ["train", "val", "test"]:
        idx = split_index[split]
        write_threshold_predictions(df.iloc[idx], probs[idx], pred[idx], out_dir / f"{split}_predictions.csv")
    write_threshold_predictions(df, probs, pred, out_dir / "all_predictions.csv")


def splice_train_with_existing_eval(
    train_df: pd.DataFrame,
    train_probs: np.ndarray,
    train_pred: np.ndarray,
    eval_dir: Path,
    out_dir: Path,
) -> None:
    write_threshold_predictions(train_df, train_probs, train_pred, out_dir / "train_predictions.csv")
    frames = [pd.read_csv(out_dir / "train_predictions.csv")]
    for split in ["val", "test"]:
        src = eval_dir / f"{split}_predictions.csv"
        dst = out_dir / f"{split}_predictions.csv"
        if not dst.exists() or src.read_bytes() != dst.read_bytes():
            dst.write_bytes(src.read_bytes())
        frames.append(pd.read_csv(dst))
    all_df = pd.concat(frames, ignore_index=True).sort_values(["trade_date", "stock_id"])
    all_df.to_csv(out_dir / "all_predictions.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=Path, default=DATA_PATH)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--strict_check", action="store_true")
    args = parser.parse_args()

    bundle = build_bundle(args.data_path, seq_len=20)
    df = bundle["df"]
    split_index = bundle["split_index"]
    model_specs = {
        "b3": ("lstm", RESULTS_ROOT / "b3_lstm"),
        "b4": ("gru", RESULTS_ROOT / "b4_gru"),
        "b7": ("lstm_attn", RESULTS_ROOT / "b7_lstm_attn"),
    }
    probs_by_alias: Dict[str, np.ndarray] = {}
    for alias, (kind, out_dir) in model_specs.items():
        probs = predict_probs(out_dir, bundle, kind, args.batch_size)
        probs_by_alias[alias] = probs
        print(f"[{alias}] numpy inference complete")
        for split in ["val", "test"]:
            stats = check_against_saved(out_dir, split, probs, df, split_index[split])
            print(
                f"[{alias}] check {split}: rows={int(stats['rows'])} "
                f"max_abs_diff={stats['max_abs_diff']:.8f} label_mismatch={int(stats['label_mismatch'])}"
            )
            if args.strict_check and (stats["max_abs_diff"] > 1e-4 or stats["label_mismatch"] > 0):
                raise RuntimeError(f"{alias} {split} check failed: {stats}")
        save_all_splits(df, probs, out_dir, split_index)

    b8_dir = RESULTS_ROOT / "b8_price_ensemble_b3_b4_b7"
    weights = read_json(b8_dir / "metrics.json")["best_weights"]
    b8_probs = blend_probs(probs_by_alias, weights)
    save_all_splits(df, b8_probs, b8_dir, split_index)
    for split in ["val", "test"]:
        stats = check_against_saved(b8_dir, split, b8_probs, df, split_index[split])
        print(
            f"[b8] check {split}: rows={int(stats['rows'])} "
            f"max_abs_diff={stats['max_abs_diff']:.8f} label_mismatch={int(stats['label_mismatch'])}"
        )

    b14_dir = RESULTS_ROOT / "b14_price_ensemble_b8_threshold_tuned"
    thresholds = read_json(b14_dir / "metrics.json")["best_thresholds"]
    b14_pred = apply_threshold_rule(b8_probs, thresholds["down_thr"], thresholds["up_thr"])
    save_threshold_splits(df, b8_probs, b14_pred, b14_dir, split_index)

    c3_dir = RESULTS_ROOT / "c3_b14_llm_price_refiner_qwenturbo_unc045_advgrid"
    c4_dir = RESULTS_ROOT / "c4_b14_qwenturbo_refiner_unc045_threshold_tuned"
    train_idx = split_index["train"]
    train_df = df.iloc[train_idx].copy()
    train_probs = b8_probs[train_idx]
    train_pred = b14_pred[train_idx]
    splice_train_with_existing_eval(train_df, train_probs, train_pred, c3_dir, c3_dir)
    splice_train_with_existing_eval(train_df, train_probs, train_pred, c4_dir, c4_dir)
    print("[OK] full-year train/all prediction CSVs exported for B3/B4/B7/B8/B14/C3/C4")


if __name__ == "__main__":
    main()
