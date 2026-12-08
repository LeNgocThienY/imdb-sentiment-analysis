"""Collect outputs/metrics_*.json into a markdown table (results.md)."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "outputs"
ORDER = ["tfidf_logreg", "lstm", "gru", "bilstm", "bigru", "distilbert", "roberta"]


def main():
    rows = {}
    for f in OUT.glob("metrics_*.json"):
        d = json.loads(f.read_text())
        rows[d["model"]] = d
    lines = [
        "| Model | Test acc | Test F1 | Hard-set acc | Train time (s) |",
        "|---|---|---|---|---|",
    ]
    for m in ORDER:
        if m in rows:
            d = rows[m]
            lines.append(f"| {m} | {d['test_acc']:.4f} | {d['test_f1']:.4f} | "
                         f"{d['hard_acc']:.2f} | {d['train_seconds']} |")
    text = "\n".join(lines)
    print(text)
    (OUT / "results.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
