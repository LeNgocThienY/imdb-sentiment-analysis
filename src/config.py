"""Paths and constants shared by all scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT = ROOT / "outputs"

SEED = 42

# Hugging Face checkpoints for the transformer models.
TRANSFORMERS = {"distilbert": "distilbert-base-uncased", "roberta": "roberta-base"}
