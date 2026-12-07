"""One recurrent classifier; the cell type and direction are configurable."""
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

PAD, UNK = 0, 1


class SentimentRNN(nn.Module):
    """Embedding -> (Bi)LSTM/GRU over packed sequences -> max+mean pooling -> linear.

    Packing makes the RNN skip padding, so the result does not depend on how
    much padding a batch has. Pooling is masked for the same reason.
    """

    def __init__(self, vocab_size, cell="lstm", bidirectional=False, emb_dim=128,
                 hidden=128, layers=2, dropout=0.4):
        super().__init__()
        rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.rnn = rnn(emb_dim, hidden, num_layers=layers, batch_first=True,
                       bidirectional=bidirectional, dropout=dropout if layers > 1 else 0.0)
        out_dim = hidden * (2 if bidirectional else 1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(out_dim * 2, 1)

    def forward(self, x, lengths):
        e = self.drop(self.emb(x))
        packed = pack_padded_sequence(e, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        mask = (x != PAD).unsqueeze(-1)
        mx = out.masked_fill(~mask, float("-inf")).max(1).values
        mean = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.fc(self.drop(torch.cat([mx, mean], dim=1))).squeeze(1)
