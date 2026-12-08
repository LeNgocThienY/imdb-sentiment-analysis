"""TF-IDF + Logistic Regression baseline.

    python src/baseline.py
"""
import json
import time

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

from config import OUT
from data import load_hard_set, load_splits
from preprocess import tokenize


def build_pipeline():
    return make_pipeline(
        TfidfVectorizer(tokenizer=tokenize, token_pattern=None, ngram_range=(1, 2),
                        min_df=2, sublinear_tf=True),
        LogisticRegression(C=4, max_iter=2000),
    )


def main() -> None:
    OUT.mkdir(exist_ok=True)
    train, val, test = load_splits()
    hard = load_hard_set()

    model = build_pipeline()
    start = time.time()
    model.fit(train["text"], train["label"])
    train_seconds = time.time() - start

    test_pred = model.predict(test["text"])
    metrics = {
        "model": "tfidf_logreg",
        "val_acc": accuracy_score(val["label"], model.predict(val["text"])),
        "test_acc": accuracy_score(test["label"], test_pred),
        "test_f1": f1_score(test["label"], test_pred),
        "hard_acc": accuracy_score(hard["label"], model.predict(hard["text"])),
        "train_seconds": round(train_seconds, 1),
    }
    print(json.dumps(metrics, indent=2))
    (OUT / "metrics_tfidf.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump(model, OUT / "tfidf_logreg.joblib")


if __name__ == "__main__":
    main()
