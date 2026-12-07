"""Text preprocessing shared by training and inference.

Negation words ("not", "no", "n't") are kept on purpose: removing them
flips the meaning of a sentence and was the main cause of errors in the
first version of this project.
"""
import re

_HTML = re.compile(r"<[^>]+>")
_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[!?]")


def clean(text: str) -> str:
    return _HTML.sub(" ", text).lower()


def tokenize(text: str) -> list[str]:
    """Lowercase, strip HTML, split into word tokens (keeps ! and ?)."""
    return _TOKEN.findall(clean(text))
