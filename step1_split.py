"""Step 1: verify HDFS_v1 files and split BLOCK IDs into train/val/test."""
import argparse
import csv
import random
from collections import Counter
from pathlib import Path

LABELS = ("Normal", "Anomaly")
EXPECTED_LINES = 11_175_629  # from the LogHub README


def read_labels(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    labels = {r["BlockId"]: r["Label"] for r in rows}
    if len(labels) != len(rows):
        raise ValueError("Duplicate BlockId in label file")
    unknown = set(labels.values()) - set(LABELS)
    if unknown:
        raise ValueError(f"Unexpected labels: {unknown}")
    return labels


def split_blocks(labels, seed=42, train=0.70, val=0.15):
    """Stratified split: each set keeps about the same anomaly ratio."""
    rng = random.Random(seed)
    split = {}
    for label in LABELS:
        ids = sorted(b for b, l in labels.items() if l == label)
        rng.shuffle(ids)
        a = round(len(ids) * train)
        b = a + round(len(ids) * val)
        for name, part in (("train", ids[:a]), ("val", ids[a:b]), ("test", ids[b:])):
            split.update(dict.fromkeys(part, name))
    return split


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", default="data/raw/HDFS.log")
    p.add_argument("--labels", default="data/raw/preprocessed/anomaly_label.csv")
    p.add_argument("--out", default="data/processed/splits.csv")
    args = p.parse_args()

    with open(args.log, "rb") as f:
        lines = sum(1 for _ in f)
    print(f"Log lines: {lines:,} (expected {EXPECTED_LINES:,})")
    if lines != EXPECTED_LINES:
        print("WARNING: line count differs, check the download")

    labels = read_labels(args.labels)
    print(f"Blocks: {len(labels):,}  {dict(Counter(labels.values()))}")

    split = split_blocks(labels)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["BlockId", "Label", "Split"])
        w.writerows((b, labels[b], split[b]) for b in sorted(labels))

    for name in ("train", "val", "test"):
        c = Counter(labels[b] for b, s in split.items() if s == name)
        total = sum(c.values())
        print(f"{name:5s} {total:>8,} blocks, anomaly {c['Anomaly'] / max(total, 1):.2%}")


if __name__ == "__main__":
    main()
