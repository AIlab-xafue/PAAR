import argparse
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.pipeline import Pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default="data/final/dataset_2025_base.csv")
    ap.add_argument("--only_nonempty", type=int, default=1, help="1=只用有公告正文的样本")
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_features", type=int, default=80000)
    args = ap.parse_args()

    df = pd.read_csv(args.csv, dtype=str, encoding="utf-8-sig")
    df["text"] = df.get("disclosure_fulltext", "").fillna("").astype(str)
    df["label"] = df["label_3c"].astype(str)

    if args.only_nonempty == 1:
        df = df[df["text"].str.len() > 0].copy()
    else:
        df.loc[df["text"].str.len() == 0, "text"] = "[NO_DISCLOSURE]"

    # 去掉异常/空标签
    df = df[df["label"].isin(["up", "down", "neutral"])].copy()

    print(f"rows={len(df):,}")
    print("label dist:\n", df["label"].value_counts(normalize=True).round(4))

    # 简单随机切分（够用于周报基线）
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"],
        test_size=args.test_size,
        random_state=args.seed,
        stratify=df["label"]
    )

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="char",          # 中文先用字符 ngram，稳且无需分词
            ngram_range=(2, 4),
            max_features=args.max_features,
            min_df=2
        )),
        ("clf", LogisticRegression(
            max_iter=2000,
            n_jobs=None,
            class_weight="balanced"   # 类别不平衡时更稳
        ))
    ])

    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)

    print("\n=== Accuracy ===")
    print(accuracy_score(y_test, pred))

    print("\n=== Confusion Matrix (rows=true, cols=pred) ===")
    print(confusion_matrix(y_test, pred, labels=["down", "neutral", "up"]))

    print("\n=== Classification Report ===")
    print(classification_report(y_test, pred, digits=4))


if __name__ == "__main__":
    main()

#实验A（只有文本的）：python baseline_textclf.py --csv dataset_2025_base.csv --only_nonempty 1
#实验B（所有样本）：python baseline_textclf.py --csv dataset_2025_base.csv --only_nonempty 0
