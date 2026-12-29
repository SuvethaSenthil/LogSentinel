"""V2 Step 3: how good is the model if we decide after a quiet period?"""
import csv
import re
from datetime import datetime

import torch
from sklearn.metrics import precision_recall_fscore_support

from dataset import MAX_LEN, UNKNOWN_ID
from model import BiLSTMAttention

WAITS = (60, 600, 3600)  # seconds of silence


def main():
    with open("data/processed/sequences.csv", newline="", encoding="utf-8") as f:
        val = {r["BlockId"]: r for r in csv.DictReader(f) if r["Split"] == "val"}

    # seen[w][block] = events that arrived before the first silence longer than w
    seen = {w: {} for w in WAITS}
    stopped = {w: set() for w in WAITS}
    last, times = {}, {}
    print("Reading the log...")
    with open("data/raw/HDFS.log", encoding="utf-8") as f:
        for line in f:
            stamp = line[:13]
            if stamp not in times:
                times[stamp] = datetime.strptime(stamp, "%y%m%d %H%M%S").timestamp()
            now = times[stamp]
            for block in set(re.findall(r"blk_-?\d+", line)):
                if block not in val:
                    continue
                for w in WAITS:
                    if block in last and now - last[block] > w:
                        stopped[w].add(block)
                    if block not in stopped[w]:
                        seen[w][block] = seen[w].get(block, 0) + 1
                last[block] = now

    saved = torch.load("best_model.pth", weights_only=True)
    model = BiLSTMAttention()
    model.load_state_dict(saved["model"])
    model.eval()

    true = [int(r["Label"] == "Anomaly") for r in val.values()]
    for w in WAITS:
        rows, lengths, complete = [], [], 0
        for block, r in val.items():
            events = [int(i) or UNKNOWN_ID for i in r["Events"].split()]
            complete += seen[w][block] == len(events)
            ids = events[:min(seen[w][block], MAX_LEN)]
            lengths.append(len(ids))
            rows.append(ids + [0] * (MAX_LEN - len(ids)))
        x, n = torch.tensor(rows), torch.tensor(lengths)
        pred = []
        with torch.no_grad():
            for i in range(0, len(x), 1024):
                logits, _ = model(x[i:i + 1024], n[i:i + 1024])
                pred += (torch.sigmoid(logits) >= saved["threshold"]).int().tolist()
        p, rec, f1, _ = precision_recall_fscore_support(
            true, pred, average="binary", zero_division=0)
        print(f"wait {w:>4}s: complete blocks {complete / len(val):.1%}  "
              f"precision {p:.4f}  recall {rec:.4f}  f1 {f1:.4f}")


if __name__ == "__main__":
    main()
