"""Step 20: load event sequences as fixed-length PyTorch batches."""
import csv

import torch
from torch.utils.data import DataLoader, TensorDataset

MAX_LEN = 50
NUM_TEMPLATES = 44
UNKNOWN_ID = NUM_TEMPLATES + 1  # 45; 0 is kept for padding
VOCAB_SIZE = NUM_TEMPLATES + 2  # IDs 0..45


def load_split(split, path="data/processed/sequences.csv", max_len=MAX_LEN):
    seqs, lengths, labels = [], [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["Split"] != split:
                continue
            ids = [int(i) or UNKNOWN_ID for i in row["Events"].split()][:max_len]
            lengths.append(len(ids))
            seqs.append(ids + [0] * (max_len - len(ids)))
            labels.append(1 if row["Label"] == "Anomaly" else 0)
    return TensorDataset(
        torch.tensor(seqs, dtype=torch.long),
        torch.tensor(lengths, dtype=torch.long),
        torch.tensor(labels, dtype=torch.float32),
    )


def make_loader(split, batch_size=256):
    return DataLoader(load_split(split), batch_size=batch_size,
                      shuffle=split == "train")


if __name__ == "__main__":
    for split in ("train", "val", "test"):
        loader = make_loader(split)
        x, lengths, y = loader.dataset.tensors
        print(f"{split:5s} {tuple(x.shape)}  anomalies {int(y.sum()):,}"
              f"  max id {int(x.max())}  batches {len(loader):,}")
    x, lengths, y = next(iter(make_loader("val")))
    print("one batch:", tuple(x.shape), tuple(lengths.shape), tuple(y.shape))
