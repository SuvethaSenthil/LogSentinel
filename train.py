"""Step 22: train the BiLSTM + Attention model. The test set is NOT used."""
import argparse
import csv
import time

import torch
from torch import nn

from dataset import make_loader
from model import BiLSTMAttention


def best_threshold(probs, labels):
    """Pick the cut-off that gives the highest F1 on validation data."""
    best = (0.0, 0.0, 0.0, 0.5)  # f1, precision, recall, threshold
    for t in [i / 100 for i in range(1, 100)] + [0.995, 0.999]:
        pred = probs >= t
        tp = int((pred & (labels == 1)).sum())
        precision = tp / max(int(pred.sum()), 1)
        recall = tp / max(int((labels == 1).sum()), 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        if f1 > best[0]:
            best = (f1, precision, recall, t)
    return best


@torch.no_grad()
def validate(model, loader, loss_fn):
    model.eval()
    total, probs, labels = 0.0, [], []
    for x, lengths, y in loader:
        logits, _ = model(x, lengths)
        total += loss_fn(logits, y).item() * len(y)
        probs.append(torch.sigmoid(logits))
        labels.append(y)
    return total / len(loader.dataset), torch.cat(probs), torch.cat(labels)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=5)
    args = p.parse_args()
    torch.manual_seed(42)

    print("Loading data...")
    train_loader, val_loader = make_loader("train"), make_loader("val")
    y = train_loader.dataset.tensors[2]
    # anomalies are rare, so a missed anomaly costs more
    pos_weight = (y == 0).sum() / (y == 1).sum()
    print(f"pos_weight: {pos_weight.item():.1f}")

    model = BiLSTMAttention()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    history, best_f1 = [], -1.0

    for epoch in range(1, args.epochs + 1):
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

        train_loss = total / len(train_loader.dataset)
        val_loss, probs, labels = validate(model, val_loader, loss_fn)
        f1, precision, recall, threshold = best_threshold(probs, labels)
        minutes = (time.time() - start) / 60
        print(f"epoch {epoch}: train_loss {train_loss:.4f}  val_loss {val_loss:.4f}  "
              f"precision {precision:.4f}  recall {recall:.4f}  f1 {f1:.4f}  "
              f"threshold {threshold}  ({minutes:.1f} min)")

        history.append([epoch, train_loss, val_loss, precision, recall, f1])
        with open("history.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "train_loss", "val_loss", "precision", "recall", "f1"])
            w.writerows(history)
        if f1 > best_f1:
            best_f1 = f1
            torch.save({"model": model.state_dict(), "threshold": threshold},
                       "best_model.pth")
            print("  saved best_model.pth")


if __name__ == "__main__":
    main()
