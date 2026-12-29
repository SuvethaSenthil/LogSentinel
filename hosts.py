import csv
import re
from collections import defaultdict

with open("data/processed/splits.csv", newline="") as f:
    label = {r["BlockId"]: r["Label"] for r in csv.DictReader(f) if r["Split"] == "val"}

hosts = defaultdict(set)
with open("data/raw/HDFS.log", encoding="utf-8") as f:
    for line in f:
        blocks = [b for b in re.findall(r"blk_-?\d+", line) if b in label]
        if blocks:
            for ip in re.findall(r"\d+\.\d+\.\d+\.\d+", line):
                hosts[ip].update(blocks)

average = sum(v == "Anomaly" for v in label.values()) / len(label)
rows = [(sum(label[b] == "Anomaly" for b in s) / len(s), len(s), ip)
        for ip, s in hosts.items() if len(s) >= 200]

print(f"average failure rate: {average:.2%}   computers compared: {len(rows)}")
for rate, n, ip in sorted(rows, reverse=True)[:10]:
    print(f"{ip:16s} blocks {n:>6,}  failed {rate:.2%}")