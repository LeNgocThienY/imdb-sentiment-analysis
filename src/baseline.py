"""TF-IDF + Logistic Regression baseline."""
import json
import time
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

from data import load_hard_set, load_splits
from preprocess import tokenize

OUT = Path(__file__).resolve().parent.parent / "outputs"


def build():
    return make_pipeline(
        TfidfVectorizer(tokenizer=tokenize, token_pattern=None, ngram_range=(1, 2),
                        min_df=2, sublinear_tf=True),
        LogisticRegression(C=4, max_iter=2000),
    )


def main():
    OUT.mkdir(exist_ok=True)
    train, val, test = load_splits()
    model = build()
    t0 = time.time()
    model.fit(train["text"], train["label"])
    secs = time.time() - t0
    hard = load_hard_set()
    res = {
        "model": "tfidf_logreg",
        "val_acc": accuracy_score(val["label"], model.predict(val["text"])),
        "test_acc": accuracy_score(test["label"], model.predict(test["text"])),
        "test_f1": f1_score(test["label"], model.predict(test["text"])),
        "hard_acc": accuracy_score(hard["label"], model.predict(hard["text"])),
        "train_seconds": round(secs, 1),
    }
    print(json.dumps(res, indent=2))
    (OUT / "metrics_tfidf.json").write_text(json.dumps(res, indent=2))
    joblib.dump(model, OUT / "tfidf_logreg.joblib")


if __name__ == "__main__":
    main()
