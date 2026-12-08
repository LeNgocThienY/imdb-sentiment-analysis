"""Load IMDB data and build train / validation / test splits."""
import pandas as pd
from sklearn.model_selection import train_test_split

from config import DATA_DIR, SEED


def _load_hf() -> tuple[pd.DataFrame, pd.DataFrame]:
    from datasets import load_dataset

    try:
        ds = load_dataset("stanfordnlp/imdb")
    except Exception:  # older `datasets` versions only know the short name
        ds = load_dataset("imdb")
    return ds["train"].to_pandas(), ds["test"].to_pandas()


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read ``data/train.csv`` and ``data/test.csv`` (columns ``text,label``) or download IMDB."""
    train_csv, test_csv = DATA_DIR / "train.csv", DATA_DIR / "test.csv"
    if train_csv.exists() and test_csv.exists():
        return pd.read_csv(train_csv), pd.read_csv(test_csv)
    return _load_hf()


def clean_train(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate train reviews and reviews that also occur in the test set."""
    train = train.drop_duplicates("text")
    return train[~train["text"].isin(set(test["text"]))]


def load_splits(val_size: float = 0.2, seed: int = SEED):
    """Return (train, validation, test) frames; train/validation split is stratified."""
    train, test = load_raw()
    train = clean_train(train, test)
    train, val = train_test_split(
        train, test_size=val_size, random_state=seed, stratify=train["label"]
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def load_hard_set() -> pd.DataFrame:
    """Hand-written sentences with columns ``text,label,category``."""
    return pd.read_csv(DATA_DIR / "hard_set.csv")
