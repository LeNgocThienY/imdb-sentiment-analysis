"""Draw the README figures from the files in results/ (run from the repository root).

    python scripts/make_figures.py        # writes .github/assets/*.png (English and Vietnamese)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS = Path("results")
ASSETS = Path(".github/assets")
NAMES = {"tfidf": "TF-IDF + LogReg", "lstm": "LSTM", "gru": "GRU", "bilstm": "BiLSTM",
         "distilbert": "DistilBERT", "roberta": "RoBERTa"}
TRANSFORMERS = ("distilbert", "roberta")
SUFFIX = {"en": "", "vi": "_vi"}
BLUE, GRAY, INK, MUTED, GRID = "#257de0", "#b4b4b4", "#191919", "#666666", "#e6e6e6"
TEXT = {
    "en": {
        "test": "Accuracy on the test set", "hard": "Accuracy on the hard set",
        "results_note": "Test set: 25,000 reviews. Hard set: 50 hand-written sentences. One run "
                        "per model (seed 42). Blue = transformers. Axes do not start at zero.",
        "rows": {"negation": "Negation (15)", "sarcasm": "Sarcasm (10)",
                 "contrast": "Contrast (10)", "plain": "Plain (15)", "all": "All 50"},
        "hard_note": "Accuracy on 50 hand-written sentences. One sentence = 7-10 points in a "
                     "category.",
        "cost": "Training time (seconds, log scale)", "cost_y": "Test accuracy",
        "cost_note": "One T4 GPU, one run per model. Blue = transformers.",
    },
    "vi": {
        "test": "Độ chính xác trên tập test", "hard": "Độ chính xác trên bộ câu khó",
        "results_note": "Tập test: 25.000 review. Bộ câu khó: 50 câu viết tay. Mỗi mô hình chạy "
                        "một lần (seed 42). Màu xanh = Transformer. Trục không bắt đầu từ 0.",
        "rows": {"negation": "Phủ định (15)", "sarcasm": "Mỉa mai (10)",
                 "contrast": "Đối lập (10)", "plain": "Câu thường (15)", "all": "Cả 50 câu"},
        "hard_note": "Độ chính xác trên 50 câu viết tay. Một câu = 7-10 điểm trong một nhóm.",
        "cost": "Thời gian huấn luyện (giây, thang log)", "cost_y": "Độ chính xác trên tập test",
        "cost_note": "Một GPU T4, mỗi mô hình chạy một lần. Màu xanh = Transformer.",
    },
}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def num(value: float, digits: int, lang: str) -> str:
    text = f"{value:.{digits}f}"
    return text.replace(".", ",") if lang == "vi" else text


def load_runs() -> pd.DataFrame:
    runs = pd.DataFrame([json.loads(p.read_text()) for p in RESULTS.glob("metrics_*.json")])
    runs["model"] = runs["model"].replace({"tfidf_logreg": "tfidf"})
    return runs.set_index("model").loc[list(NAMES)]


def read_table(path: Path) -> pd.DataFrame:
    rows = [[c.strip() for c in line.strip("|\n").split("|")]
            for line in path.read_text().splitlines()
            if line.startswith("|") and not line.startswith("|:")]
    return pd.DataFrame(rows[1:], columns=rows[0]).set_index("category").astype(float)


def results_figure(runs: pd.DataFrame, lang: str) -> None:
    """Test accuracy and hard-set accuracy per model, best at the top."""
    order = runs["test_acc"].sort_values().index
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    y = np.arange(len(order))
    for ax, column, key, limits, digits in [(axes[0], "test_acc", "test", (0.84, 0.97), 3),
                                            (axes[1], "hard_acc", "hard", (0.5, 1.0), 2)]:
        values = runs.loc[order, column]
        for yi, model in zip(y, order):
            color = BLUE if model in TRANSFORMERS else GRAY
            ax.plot([limits[0], values[model]], [yi, yi], color=color, linewidth=1.5, alpha=0.5)
            ax.plot(values[model], yi, "o", color=color, markersize=9, markeredgecolor="white",
                    markeredgewidth=2)
            ax.text(values[model], yi + 0.32, num(values[model], digits, lang), ha="center",
                    fontsize=9)
        ax.set_xlim(*limits)
        ax.set_ylim(-0.6, len(order) - 0.3)
        ax.set_title(TEXT[lang][key], loc="left", fontsize=11, fontweight="bold")
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, [NAMES[m] for m in order])
    fig.text(0.01, 0.01, TEXT[lang]["results_note"], fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(ASSETS / f"results{SUFFIX[lang]}.png", dpi=200)


def hard_set_figure(lang: str) -> None:
    table = read_table(RESULTS / "hard_set_by_category.md")
    table = table.loc[list(TEXT[lang]["rows"])][list(NAMES)]
    fig, ax = plt.subplots(figsize=(8.2, 3.3))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue", ["#eef4fc", "#b9d4f3", "#6aa6ea", "#257de0", "#154a8a"])
    ax.imshow(table.values, cmap=cmap, vmin=0.2, vmax=1.0, aspect="auto")
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.values[i, j]
            ax.text(j, i, num(v, 2, lang), ha="center", va="center", fontsize=10,
                    color="white" if v >= 0.88 else INK,
                    fontweight="bold" if i == table.shape[0] - 1 else "normal")
    ax.set_xticks(range(table.shape[1]), [NAMES[m] for m in table.columns])
    ax.set_yticks(range(table.shape[0]), list(TEXT[lang]["rows"].values()))
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xticks(np.arange(-0.5, table.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, table.shape[0]), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    fig.text(0.01, 0.01, TEXT[lang]["hard_note"], fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(ASSETS / f"hard_set{SUFFIX[lang]}.png", dpi=200)


def cost_figure(runs: pd.DataFrame, lang: str) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    offsets = {"tfidf": (8, -14), "lstm": (8, 4), "gru": (-8, -14), "bilstm": (8, -14),
               "distilbert": (-10, 8), "roberta": (-10, 8)}
    for model in NAMES:
        x, y = runs.loc[model, "train_seconds"], runs.loc[model, "test_acc"]
        color = BLUE if model in TRANSFORMERS else GRAY
        ax.plot(x, y, "o", color=color, markersize=10, markeredgecolor="white", markeredgewidth=2)
        dx, dy = offsets[model]
        ax.annotate(f"{NAMES[model]}  {num(y, 3, lang)}", (x, y), textcoords="offset points",
                    xytext=(dx, dy), ha="left" if dx > 0 else "right", fontsize=9)
    ax.set_xscale("log")
    ax.set_xlim(8, 9000)
    ax.set_ylim(0.84, 0.97)
    ax.set_xlabel(TEXT[lang]["cost"])
    ax.set_ylabel(TEXT[lang]["cost_y"])
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.text(0.01, 0.01, TEXT[lang]["cost_note"], fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(ASSETS / f"cost{SUFFIX[lang]}.png", dpi=200)


if __name__ == "__main__":
    ASSETS.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    for language in TEXT:
        results_figure(runs, language)
        hard_set_figure(language)
        cost_figure(runs, language)
