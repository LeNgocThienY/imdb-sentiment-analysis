"""Fine-tune DistilBERT or RoBERTa on IMDB (run on a GPU, e.g. Kaggle or Colab).

    python src/train_bert.py --model distilbert
    python src/train_bert.py --model roberta
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments, set_seed)

from data import SEED, load_hard_set, load_splits

OUT = Path(__file__).resolve().parent.parent / "outputs"
CHECKPOINTS = {"distilbert": "distilbert-base-uncased", "roberta": "roberta-base"}


def metrics_fn(p):
    pred = p.predictions.argmax(-1)
    return {"acc": accuracy_score(p.label_ids, pred), "f1": f1_score(p.label_ids, pred)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(CHECKPOINTS), default="distilbert")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--limit", type=int, default=0, help="use N train rows (smoke test)")
    args = ap.parse_args()

    set_seed(args.seed)
    OUT.mkdir(exist_ok=True)
    train, val, test = load_splits()
    if args.limit:
        train, val, test = train[: args.limit], val[: args.limit // 4], test[: args.limit // 4]
    name = args.model
    ckpt = CHECKPOINTS[name]
    tok = AutoTokenizer.from_pretrained(ckpt)

    def prep(df):
        ds = Dataset.from_pandas(df[["text", "label"]])
        return ds.map(lambda b: tok(b["text"], truncation=True, max_length=args.max_len),
                      batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(ckpt, num_labels=2)
    targs = TrainingArguments(
        output_dir=str(OUT / f"{name}_run"), num_train_epochs=args.epochs,
        learning_rate=args.lr, per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2, eval_strategy="epoch",
        save_strategy="epoch", load_best_model_at_end=True, metric_for_best_model="acc",
        fp16=torch.cuda.is_available(), report_to="none", seed=args.seed, save_total_limit=1,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=prep(train),
                      eval_dataset=prep(val), processing_class=tok,
                      compute_metrics=metrics_fn)
    t0 = time.time()
    trainer.train()
    secs = time.time() - t0

    test_out = trainer.predict(prep(test))
    hard = load_hard_set()
    hard_out = trainer.predict(prep(hard))
    res = {
        "model": name,
        "seed": args.seed,
        "test_acc": float(test_out.metrics["test_acc"]),
        "test_f1": float(test_out.metrics["test_f1"]),
        "hard_acc": float(accuracy_score(hard["label"], hard_out.predictions.argmax(-1))),
        "train_seconds": round(secs, 1),
    }
    print(json.dumps(res, indent=2))
    (OUT / f"metrics_{name}.json").write_text(json.dumps(res, indent=2))
    trainer.save_model(str(OUT / f"{name}_final"))
    tok.save_pretrained(str(OUT / f"{name}_final"))


if __name__ == "__main__":
    main()
