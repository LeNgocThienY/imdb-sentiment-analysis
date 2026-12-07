"""Load IMDB data: local CSVs (columns: text,label) or the Hugging Face copy."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SEED = 42


def _load_hf() -> tuple[pd.DataFrame, pd.DataFrame]:
    from datasets import load_dataset

    try:
        ds = load_dataset("stanfordnlp/imdb")
    except Exception:  # older `datasets` versions still resolve the short name
        ds = load_dataset("imdb")
    return ds["train"].to_pandas(), ds["test"].to_pandas()


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    tr, te = DATA_DIR / "train.csv", DATA_DIR / "test.csv"
    if tr.exists() and te.exists():
        return pd.read_csv(tr), pd.read_csv(te)
    return _load_hf()


def load_splits(val_size: float = 0.2, seed: int = SEED):
    """Return train / val / test frames.

    Duplicates inside train are dropped, and train reviews that also occur
    in test are removed so test results are not inflated.
    """
    train, test = load_raw()
    train = train.drop_duplicates("text")
    train = train[~train["text"].isin(set(test["text"]))]
    tr, va = train_test_split(
        train, test_size=val_size, random_state=seed, stratify=train["label"]
    )
    return tr.reset_index(drop=True), va.reset_index(drop=True), test.reset_index(drop=True)


def load_hard_set() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "hard_set.csv")
