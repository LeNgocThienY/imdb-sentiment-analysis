from preprocess import tokenize


def test_negation_kept():
    assert "not" in tokenize("This is not good")
    assert "didn't" in tokenize("I didn't like it")


def test_html_removed_and_lowercased():
    assert tokenize("Great<br /><br />Movie") == ["great", "movie"]


def test_exclamation_kept():
    assert tokenize("Wow!") == ["wow", "!"]
