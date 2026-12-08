"""Text preprocessing shared by training and inference.

Stopwords are kept on purpose: negation words ("not", "no", "n't") change the
meaning of a sentence and must reach the model.
"""
import re

_HTML = re.compile(r"<[^>]+>")
_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[!?]")


def tokenize(text: str) -> list[str]:
    """Strip HTML, lowercase and split into word tokens (keeps ``!`` and ``?``)."""
    return _TOKEN.findall(_HTML.sub(" ", text).lower())
