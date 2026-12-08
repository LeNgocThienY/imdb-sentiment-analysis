"""Run every trained model on the hard set and report where each one fails.

Writes outputs/hard_set_predictions.csv (one column of P(positive) per model)
and outputs/hard_set_by_category.md (accuracy per category and model).
"""
import pandas as pd

from data import load_hard_set
from predict import OUT, predict_bert, predict_rnn, predict_tfidf

MODELS = {
    "tfidf": (lambda t: predict_tfidf(t), "tfidf_logreg.joblib"),
    "lstm": (lambda t: predict_rnn(t, "lstm"), "lstm.pt"),
    "gru": (lambda t: predict_rnn(t, "gru"), "gru.pt"),
    "bilstm": (lambda t: predict_rnn(t, "bilstm"), "bilstm.pt"),
    "distilbert": (lambda t: predict_bert(t, "distilbert"), "distilbert_final"),
    "roberta": (lambda t: predict_bert(t, "roberta"), "roberta_final"),
}


def main():
    hard = load_hard_set()
    acc = {}
    for name, (fn, artifact) in MODELS.items():
        if not (OUT / artifact).exists():
            continue
        hard[name] = [fn(t) for t in hard["text"]]
        correct = (hard[name] >= 0.5).astype(int) == hard["label"]
        acc[name] = correct.groupby(hard["category"]).mean()
        acc[name]["all"] = ((hard[name] >= 0.5).astype(int) == hard["label"]).mean()
    hard.to_csv(OUT / "hard_set_predictions.csv", index=False)
    table = pd.DataFrame(acc).round(2)
    md = table.to_markdown() if hasattr(table, "to_markdown") else table.to_string()
    (OUT / "hard_set_by_category.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
