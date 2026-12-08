"""Predict sentiment of one review with any trained model.

    python src/predict.py --model tfidf "I did not hate it"
    python src/predict.py --model bilstm "..."
    python src/predict.py --model distilbert "..."   # or roberta
"""
import argparse
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "outputs"


def predict_tfidf(text):
    import joblib

    return float(joblib.load(OUT / "tfidf_logreg.joblib").predict_proba([text])[0, 1])


def predict_rnn(text, name):
    import torch

    from models import SentimentRNN
    from train_rnn import encode

    ck = torch.load(OUT / f"{name}.pt")
    a = ck["args"]
    model = SentimentRNN(len(ck["vocab"]), a["cell"], a["bidirectional"])
    model.load_state_dict(ck["state"])
    model.eval()
    ids = encode(text, ck["vocab"], a["max_len"])
    with torch.no_grad():
        logit = model(torch.tensor([ids]), torch.tensor([len(ids)]))
    return float(torch.sigmoid(logit))


def predict_bert(text, name="distilbert"):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    path = OUT / f"{name}_final"
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).eval()
    with torch.no_grad():
        logits = model(**tok(text, return_tensors="pt", truncation=True, max_length=256)).logits
    return float(logits.softmax(-1)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["tfidf", "lstm", "gru", "bilstm", "bigru", "distilbert", "roberta"],
                    default="tfidf")
    ap.add_argument("text")
    a = ap.parse_args()
    if a.model == "tfidf":
        p = predict_tfidf(a.text)
    elif a.model in ("distilbert", "roberta"):
        p = predict_bert(a.text, a.model)
    else:
        p = predict_rnn(a.text, a.model)
    print(f"P(positive) = {p:.3f} -> {'positive' if p >= 0.5 else 'negative'}")


if __name__ == "__main__":
    main()
