import pandas as pd

from data import clean_train


def test_clean_train_drops_duplicates_and_test_overlap():
    train = pd.DataFrame({
        "text": ["a good film", "a good film", "a bad film", "seen in test"],
        "label": [1, 1, 0, 1],
    })
    test = pd.DataFrame({"text": ["seen in test", "other"], "label": [1, 0]})
    cleaned = clean_train(train, test)
    assert cleaned["text"].tolist() == ["a good film", "a bad film"]
