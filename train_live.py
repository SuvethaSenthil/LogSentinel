"""V2 Step 5: train the live model on 10-minute snapshots."""
import csv
import time

import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import load_split
from model import BiLSTMAttention
from train import best_threshold, validate

DATA = "data/processed/sequences_600.csv"
EPOCHS = 5


def main():
    torch.manual_seed(42)
    print("Loading data...")
    train_data = load_split("train", path=DATA)
    val_data = load_split("val", path=DATA)
    train_loader = DataLoader(train_data, batch_size=256, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=256)

    y = train_data.tensors[2]
    pos_weight = (y == 0).sum() / (y == 1).sum()
    model = BiLSTMAttention()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    history, best_f1 = [], -1.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        start, total = time.time(), 0.0
        for step, (x, lengths, y) in enumerate(train_loader, 1):
            optimizer.zero_grad()
            logits, _ = model(x, lengths)
            loss = loss_fn(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(y)
            if step % 200 == 0:
                print(f"  batch {step}/{len(train_loader)}", flush=True)

        val_loss, probs, labels = validate(model, val_loader, loss_fn)
        f1, precision, recall, threshold = best_threshold(probs, labels)
        train_loss = total / len(train_data)
        print(f"epoch {epoch}: train_loss {train_loss:.4f}  val_loss {val_loss:.4f}  "
              f"precision {precision:.4f}  recall {recall:.4f}  f1 {f1:.4f}  "
              f"threshold {threshold}  ({(time.time() - start) / 60:.1f} min)")
        history.append([epoch, train_loss, val_loss, precision, recall, f1])
        with open("history_live.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "train_loss", "val_loss", "precision", "recall", "f1"])
            w.writerows(history)
        if f1 > best_f1:
            best_f1 = f1
            torch.save({"model": model.state_dict(), "threshold": threshold},
                       "live_model.pth")
            print("  saved live_model.pth")


if __name__ == "__main__":
    main()
