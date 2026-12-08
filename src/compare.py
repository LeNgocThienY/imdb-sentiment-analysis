"""Collect ``outputs/metrics_*.json`` into a markdown table (``outputs/results.md``)."""
import json

from config import OUT

ORDER = ["tfidf_logreg", "lstm", "gru", "bilstm", "bigru", "distilbert", "roberta"]


def main() -> None:
    rows = {}
    for path in OUT.glob("metrics_*.json"):
        metrics = json.loads(path.read_text())
        rows[metrics["model"]] = metrics

    lines = [
        "| Model | Test acc | Test F1 | Hard-set acc | Train time (s) |",
        "|---|---|---|---|---|",
    ]
    for name in ORDER:
        if name in rows:
            m = rows[name]
            lines.append(f"| {name} | {m['test_acc']:.4f} | {m['test_f1']:.4f} | "
                         f"{m['hard_acc']:.2f} | {m['train_seconds']} |")
    table = "\n".join(lines)
    print(table)
    (OUT / "results.md").write_text(table + "\n")


if __name__ == "__main__":
    main()
