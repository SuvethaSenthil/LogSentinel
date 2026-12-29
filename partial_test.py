import torch
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader

from dataset import load_split
from model import BiLSTMAttention

saved = torch.load("best_model.pth", weights_only=True)
model = BiLSTMAttention()
model.load_state_dict(saved["model"])
model.eval()

for n in (5, 10, 15, 20, 50):
    true, pred = [], []
    with torch.no_grad():
        for x, lengths, y in DataLoader(load_split("val", max_len=n), batch_size=1024):
            logits, _ = model(x, lengths)
            pred += (torch.sigmoid(logits) >= saved["threshold"]).int().tolist()
            true += y.int().tolist()
    p, r, f1, _ = precision_recall_fscore_support(
        true, pred, average="binary", zero_division=0)
    print(f"first {n:2d} events: precision {p:.4f}  recall {r:.4f}  f1 {f1:.4f}")