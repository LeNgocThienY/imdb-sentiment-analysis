"""Evaluate every trained model on the hard set, per sentence and per category.

Writes ``outputs/hard_set_predictions.csv`` (P(positive) per model) and
``outputs/hard_set_by_category.md`` (accuracy per category and model).
"""
import pandas as pd

from config import OUT
from data import load_hard_set
from predict import MODELS, artifact_path, load_predictor


def main() -> None:
    hard = load_hard_set()
    accuracy = {}
    for name in MODELS:
        if not artifact_path(name).exists():
            continue
        predict = load_predictor(name)
        hard[name] = [predict(text) for text in hard["text"]]
        correct = (hard[name] >= 0.5).astype(int) == hard["label"]
        accuracy[name] = correct.groupby(hard["category"]).mean()
        accuracy[name]["all"] = correct.mean()

    OUT.mkdir(exist_ok=True)
    hard.to_csv(OUT / "hard_set_predictions.csv", index=False)
    table = pd.DataFrame(accuracy).round(2).to_markdown()
    (OUT / "hard_set_by_category.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
