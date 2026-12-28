"""Step 21: BiLSTM + Attention model."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from dataset import VOCAB_SIZE, make_loader


class BiLSTMAttention(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, embed_dim=32, hidden=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden, batch_first=True,
                            bidirectional=True)
        self.attention = nn.Linear(hidden * 2, 1)
        self.classifier = nn.Linear(hidden * 2, 1)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.embedding(x), lengths.cpu(),
                                      batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)  # the LSTM skips the padding
        out, _ = pad_packed_sequence(out, batch_first=True,
                                     total_length=x.size(1))
        scores = self.attention(out).squeeze(-1)
        scores = scores.masked_fill(x == 0, float("-inf"))  # ignore padding
        weights = torch.softmax(scores, dim=1)
        context = (out * weights.unsqueeze(-1)).sum(dim=1)
        return self.classifier(context).squeeze(-1), weights


if __name__ == "__main__":
    torch.manual_seed(42)
    model = BiLSTMAttention()
    x, lengths, y = next(iter(make_loader("val")))
    logits, weights = model(x, lengths)
    print("logits:", tuple(logits.shape))
    print("weights:", tuple(weights.shape))
    print("weights add up to 1:", bool(torch.allclose(weights.sum(1), torch.ones(len(x)))))
    print("weight on padding:", float(weights[x == 0].sum()))
    print("parameters:", sum(p.numel() for p in model.parameters()))
