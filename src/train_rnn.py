"""Train LSTM / GRU / BiLSTM / BiGRU on IMDB.

    python src/train_rnn.py --cell lstm --bidirectional
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

from data import SEED, load_hard_set, load_splits
from models import PAD, UNK, SentimentRNN
from preprocess import tokenize

OUT = Path(__file__).resolve().parent.parent / "outputs"


def build_vocab(texts, min_freq=5):
    counts = Counter(t for x in texts for t in tokenize(x))
    vocab = {"<pad>": PAD, "<unk>": UNK}
    for w, c in counts.items():
        if c >= min_freq:
            vocab[w] = len(vocab)
    return vocab


def encode(text, vocab, max_len):
    ids = [vocab.get(t, UNK) for t in tokenize(text)][:max_len]
    return ids or [UNK]


class ReviewDS(Dataset):
    def __init__(self, df, vocab, max_len):
        self.x = [encode(t, vocab, max_len) for t in df["text"]]
        self.y = df["label"].tolist()

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def collate(batch):
    lengths = torch.tensor([len(x) for x, _ in batch])
    x = torch.zeros(len(batch), int(lengths.max()), dtype=torch.long)
    for i, (ids, _) in enumerate(batch):
        x[i, : len(ids)] = torch.tensor(ids)
    return x, lengths, torch.tensor([y for _, y in batch], dtype=torch.float)


@torch.no_grad()
def evaluate(model, loader, device, loss_fn):
    model.eval()
    losses, preds, labels = [], [], []
    for x, lengths, y in loader:
        out = model(x.to(device), lengths)
        losses.append(loss_fn(out, y.to(device)).item() * len(y))
        preds += (out > 0).int().cpu().tolist()
        labels += y.int().tolist()
    return sum(losses) / len(labels), preds, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", choices=["lstm", "gru"], default="lstm")
    ap.add_argument("--bidirectional", action="store_true")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-len", type=int, default=400)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="use N train rows (smoke test)")
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = ("bi" if args.bidirectional else "") + args.cell
    OUT.mkdir(exist_ok=True)

    train, val, test = load_splits()
    if args.limit:
        train, val, test = train[: args.limit], val[: args.limit // 4], test[: args.limit // 4]
    vocab = build_vocab(train["text"])

    def mk(df, shuffle):
        return DataLoader(ReviewDS(df, vocab, args.max_len), args.batch_size,
                          shuffle=shuffle, collate_fn=collate)

    tl, vl, el = mk(train, True), mk(val, False), mk(test, False)

    model = SentimentRNN(len(vocab), args.cell, args.bidirectional).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    loss_fn = nn.BCEWithLogitsLoss()
    best, bad, ckpt, t0 = 1e9, 0, OUT / f"{name}.pt", time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        for x, lengths, y in tl:
            opt.zero_grad()
            loss_fn(model(x.to(device), lengths), y.to(device)).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        vloss, vp, vy = evaluate(model, vl, device, loss_fn)
        print(f"epoch {ep}: val_loss={vloss:.4f} val_acc={accuracy_score(vy, vp):.4f}")
        if vloss < best:
            best, bad = vloss, 0
            torch.save({"state": model.state_dict(), "vocab": vocab, "args": vars(args)}, ckpt)
        else:
            bad += 1
            if bad >= args.patience:
                break
    secs = time.time() - t0

    model.load_state_dict(torch.load(ckpt)["state"])
    tloss, tp, ty = evaluate(model, el, device, loss_fn)
    hard = load_hard_set()
    hl = DataLoader(ReviewDS(hard, vocab, args.max_len), 64, collate_fn=collate)
    _, hp, hy = evaluate(model, hl, device, loss_fn)
    res = {"model": name, "test_loss": tloss, "test_acc": accuracy_score(ty, tp),
           "test_f1": f1_score(ty, tp), "hard_acc": accuracy_score(hy, hp),
           "train_seconds": round(secs, 1)}
    print(json.dumps(res, indent=2))
    (OUT / f"metrics_{name}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
