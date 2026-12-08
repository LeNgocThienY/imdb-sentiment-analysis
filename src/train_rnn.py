"""Train an LSTM or GRU classifier (optionally bidirectional).

    python src/train_rnn.py --cell lstm
    python src/train_rnn.py --cell lstm --bidirectional
"""
import argparse
import json
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader

from config import OUT, SEED
from data import load_hard_set, load_splits
from models import SentimentRNN
from rnn_data import ReviewDataset, build_vocab, collate

WEIGHT_DECAY = 1e-5
GRAD_CLIP = 5.0


@torch.no_grad()
def evaluate(model, loader, device, loss_fn):
    """Return (mean loss, predictions, labels) over a loader."""
    model.eval()
    total_loss, preds, labels = 0.0, [], []
    for x, lengths, y in loader:
        logits = model(x.to(device), lengths)
        total_loss += loss_fn(logits, y.to(device)).item() * len(y)
        preds += (logits > 0).int().cpu().tolist()
        labels += y.int().tolist()
    return total_loss / len(labels), preds, labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", choices=["lstm", "gru"], default="lstm")
    parser.add_argument("--bidirectional", action="store_true")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-len", type=int, default=400)
    parser.add_argument("--patience", type=int, default=2,
                        help="epochs without validation improvement before stopping")
    parser.add_argument("--limit", type=int, default=0,
                        help="use only N training rows (quick check)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = ("bi" if args.bidirectional else "") + args.cell
    OUT.mkdir(exist_ok=True)

    train, val, test = load_splits()
    if args.limit:
        train, val, test = train[: args.limit], val[: args.limit // 4], test[: args.limit // 4]
    vocab = build_vocab(train["text"])

    def make_loader(df, shuffle=False):
        dataset = ReviewDataset(df, vocab, args.max_len)
        return DataLoader(dataset, args.batch_size, shuffle=shuffle, collate_fn=collate)

    train_loader, val_loader = make_loader(train, shuffle=True), make_loader(val)
    test_loader, hard_loader = make_loader(test), make_loader(load_hard_set())

    model = SentimentRNN(len(vocab), args.cell, args.bidirectional).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.BCEWithLogitsLoss()
    checkpoint = OUT / f"{name}.pt"
    best_loss, stale_epochs, start = float("inf"), 0, time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, lengths, y in train_loader:
            optimizer.zero_grad()
            loss_fn(model(x.to(device), lengths), y.to(device)).backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

        val_loss, val_pred, val_true = evaluate(model, val_loader, device, loss_fn)
        print(f"epoch {epoch}: val_loss={val_loss:.4f} "
              f"val_acc={accuracy_score(val_true, val_pred):.4f}")
        if val_loss < best_loss:
            best_loss, stale_epochs = val_loss, 0
            torch.save({"state": model.state_dict(), "vocab": vocab, "args": vars(args)},
                       checkpoint)
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                break
    train_seconds = time.time() - start

    model.load_state_dict(torch.load(checkpoint)["state"])
    test_loss, test_pred, test_true = evaluate(model, test_loader, device, loss_fn)
    _, hard_pred, hard_true = evaluate(model, hard_loader, device, loss_fn)
    metrics = {
        "model": name,
        "test_loss": test_loss,
        "test_acc": accuracy_score(test_true, test_pred),
        "test_f1": f1_score(test_true, test_pred),
        "hard_acc": accuracy_score(hard_true, hard_pred),
        "train_seconds": round(train_seconds, 1),
    }
    print(json.dumps(metrics, indent=2))
    (OUT / f"metrics_{name}.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
