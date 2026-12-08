"""Predict the sentiment of a review with any trained model.

    python src/predict.py --model tfidf "I can't say that I didn't like it"
    python src/predict.py --model bilstm "..."
    python src/predict.py --model roberta "..."
"""
import argparse
from collections.abc import Callable

from config import OUT, TRANSFORMERS

RNN_MODELS = ["lstm", "gru", "bilstm", "bigru"]
MODELS = ["tfidf", *RNN_MODELS, *TRANSFORMERS]


def artifact_path(name: str):
    """File or folder written by the training script of ``name``."""
    if name == "tfidf":
        return OUT / "tfidf_logreg.joblib"
    if name in TRANSFORMERS:
        return OUT / f"{name}_final"
    return OUT / f"{name}.pt"


def load_predictor(name: str) -> Callable[[str], float]:
    """Load a trained model and return a function text -> P(positive)."""
    if name == "tfidf":
        import joblib

        pipeline = joblib.load(artifact_path(name))
        return lambda text: float(pipeline.predict_proba([text])[0, 1])

    if name in TRANSFORMERS:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(artifact_path(name))
        model = AutoModelForSequenceClassification.from_pretrained(artifact_path(name)).eval()

        def predict_transformer(text: str) -> float:
            inputs = tokenizer(text, return_tensors="pt", truncation=True,
                               max_length=tokenizer.model_max_length)
            with torch.no_grad():
                return float(model(**inputs).logits.softmax(-1)[0, 1])

        return predict_transformer

    import torch

    from models import SentimentRNN
    from rnn_data import encode

    checkpoint = torch.load(artifact_path(name))
    args = checkpoint["args"]
    vocab = checkpoint["vocab"]
    model = SentimentRNN(len(vocab), args["cell"], args["bidirectional"])
    model.load_state_dict(checkpoint["state"])
    model.eval()

    def predict_rnn(text: str) -> float:
        ids = encode(text, vocab, args["max_len"])
        with torch.no_grad():
            logit = model(torch.tensor([ids]), torch.tensor([len(ids)]))
        return float(torch.sigmoid(logit))

    return predict_rnn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="tfidf")
    parser.add_argument("text")
    args = parser.parse_args()
    probability = load_predictor(args.model)(args.text)
    label = "positive" if probability >= 0.5 else "negative"
    print(f"P(positive) = {probability:.3f} -> {label}")


if __name__ == "__main__":
    main()
