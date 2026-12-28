"""Step 24: final evaluation on the TEST set."""
import csv

import matplotlib
matplotlib.use("Agg")  # save images without opening windows
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             confusion_matrix, precision_recall_fscore_support)

from dataset import make_loader
from model import BiLSTMAttention


def report(name, true, pred):
    precision, recall, f1, _ = precision_recall_fscore_support(
        true, pred, average="binary", zero_division=0)
    cm = confusion_matrix(true, pred, labels=[0, 1])
    text = (f"\n{name}\n"
            f"blocks {len(true):,}  anomalies {int(true.sum()):,}\n"
            f"accuracy  {accuracy_score(true, pred):.4f}\n"
            f"precision {precision:.4f}\nrecall    {recall:.4f}\nf1        {f1:.4f}\n"
            f"TN {cm[0, 0]:,}  FP {cm[0, 1]:,}  FN {cm[1, 0]:,}  TP {cm[1, 1]:,}\n")
    return text, cm


def main():
    saved = torch.load("best_model.pth", weights_only=True)
    model = BiLSTMAttention()
    model.load_state_dict(saved["model"])
    model.eval()

    train_x, _, _ = make_loader("train").dataset.tensors
    seen = {tuple(row) for row in train_x.tolist()}

    probs, true, unseen = [], [], []
    with torch.no_grad():
        for x, lengths, y in make_loader("test"):
            logits, _ = model(x, lengths)
            probs.extend(torch.sigmoid(logits).tolist())
            true.extend(y.int().tolist())
            unseen.extend(tuple(row) not in seen for row in x.tolist())

    true, unseen = np.array(true), np.array(unseen)
    pred = (np.array(probs) >= saved["threshold"]).astype(int)

    text, cm = report("ALL TEST BLOCKS", true, pred)
    text += report("ONLY SEQUENCES NOT SEEN IN TRAINING",
                   true[unseen], pred[unseen])[0]
    text += (f"\nthreshold {saved['threshold']}\n"
             f"test blocks identical to a training sequence: {(~unseen).mean():.1%}\n")
    print(text)
    with open("test_report.txt", "w", encoding="utf-8") as f:
        f.write(text)

    ConfusionMatrixDisplay(cm, display_labels=["Normal", "Anomaly"]).plot(
        values_format="d")
    plt.title("Test set confusion matrix")
    plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()

    with open("history.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    epochs = [int(r["epoch"]) for r in rows]
    for column in ("train_loss", "val_loss"):
        plt.plot(epochs, [float(r[column]) for r in rows], marker="o", label=column)
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.xticks(epochs)
    plt.legend()
    plt.savefig("loss_curve.png", dpi=150, bbox_inches="tight")
    print("Saved test_report.txt, confusion_matrix.png, loss_curve.png")


if __name__ == "__main__":
    main()
