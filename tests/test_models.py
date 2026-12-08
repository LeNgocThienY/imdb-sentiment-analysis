import torch

from models import SentimentRNN


def _batch():
    x = torch.tensor([[5, 6, 7, 0, 0], [3, 4, 5, 6, 7]])
    return x, torch.tensor([3, 5])


def test_output_shape_all_variants():
    x, lengths = _batch()
    for cell in ("lstm", "gru"):
        for bi in (False, True):
            m = SentimentRNN(20, cell, bi, emb_dim=8, hidden=8)
            assert m(x, lengths).shape == (2,)


def test_padding_does_not_change_output():
    m = SentimentRNN(20, "lstm", True, emb_dim=8, hidden=8).eval()
    short = torch.tensor([[5, 6, 7]])
    padded = torch.tensor([[5, 6, 7, 0, 0, 0]])
    with torch.no_grad():
        a = m(short, torch.tensor([3]))
        b = m(padded, torch.tensor([3]))
    assert torch.allclose(a, b, atol=1e-5)
