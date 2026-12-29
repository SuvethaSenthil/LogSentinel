"""V2 Step 8: make a small log file from TEST blocks, for the live replay."""
import csv
import random
import re
from pathlib import Path

with open("data/processed/splits.csv", newline="", encoding="utf-8") as f:
    test = [r for r in csv.DictReader(f) if r["Split"] == "test"]

chosen = random.Random(42).sample(test, min(1000, len(test)))
ids = {r["BlockId"] for r in chosen}

out = Path("data/demo")
out.mkdir(parents=True, exist_ok=True)

with open(out / "blocks.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["BlockId", "Label"])
    w.writerows((r["BlockId"], r["Label"]) for r in chosen)

count = 0
with open("data/raw/HDFS.log", encoding="utf-8") as src, \
     open(out / "demo.log", "w", encoding="utf-8") as dst:
    for line in src:
        if ids.intersection(re.findall(r"blk_-?\d+", line)):
            dst.write(line)
            count += 1

anomalies = sum(r["Label"] == "Anomaly" for r in chosen)
print(f"blocks {len(chosen):,}  anomalies {anomalies}  lines {count:,}")
