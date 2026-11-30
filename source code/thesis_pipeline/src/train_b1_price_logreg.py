import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import build_metrics, ensure_dir, load_dataset, save_json, save_report, set_seed, time_split_by_global_date
from price_baseline_utils import B1_NUMERIC_COLS, PRICE_CAT_COLS, build_price_features, save_predictions

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--c", type=float, default=3.0)
    args = parser.parse_args()

    set_seed(args.seed)
    outdir = ensure_dir(args.output_dir)
    df = load_dataset(args.data_path)
    df = build_price_features(df)
    splits = time_split_by_global_date(df, args.train_ratio, args.val_ratio, args.test_ratio)

    numeric_cols = B1_NUMERIC_COLS
    cat_cols = PRICE_CAT_COLS

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                numeric_cols,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    clf = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        C=args.c,
        n_jobs=None,
    )
    pipe = Pipeline(steps=[("prep", preprocessor), ("clf", clf)])

    train_df = df.loc[splits["train"]].copy()
    val_df = df.loc[splits["val"]].copy()
    test_df = df.loc[splits["test"]].copy()

    X_train = train_df[numeric_cols + cat_cols]
    y_train = train_df["label_id"]
    X_val = val_df[numeric_cols + cat_cols]
    y_val = val_df["label_id"]
    X_test = test_df[numeric_cols + cat_cols]
    y_test = test_df["label_id"]

    pipe.fit(X_train, y_train)

    val_probs = pipe.predict_proba(X_val)
    test_probs = pipe.predict_proba(X_test)
    val_pred = val_probs.argmax(axis=1)
    test_pred = test_probs.argmax(axis=1)

    val_metrics = build_metrics(y_val.values, val_pred)
    test_metrics = build_metrics(y_test.values, test_pred)
    summary = {
        "model": "B1_price_logreg",
        "data_path": args.data_path,
        "numeric_cols": numeric_cols,
        "cat_cols": cat_cols,
        "val": {k: v for k, v in val_metrics.items() if k != "classification_report"},
        "test": {k: v for k, v in test_metrics.items() if k != "classification_report"},
    }

    save_json(summary, str(Path(outdir) / "metrics.json"))
    save_report(test_metrics, str(Path(outdir) / "classification_report.txt"))
    save_predictions(val_df, val_probs, Path(outdir) / "val_predictions.csv")
    save_predictions(test_df, test_probs, Path(outdir) / "test_predictions.csv")
    joblib.dump(pipe, Path(outdir) / "model.joblib")

    coef_names = pipe.named_steps["prep"].get_feature_names_out().tolist()
    coef = pipe.named_steps["clf"].coef_
    coef_df = pd.DataFrame(coef.T, index=coef_names, columns=["coef_down", "coef_neutral", "coef_up"])
    coef_df.to_csv(Path(outdir) / "feature_coefficients.csv", encoding="utf-8-sig")

    print("[OK] B1 训练完成")
    print(f"Test macro-F1: {test_metrics['macro_f1']:.4f}")
    print(f"结果目录: {outdir}")


if __name__ == "__main__":
    main()
