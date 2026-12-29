import csv
from collections import Counter

from drain3 import TemplateMiner
from drain3.file_persistence import FilePersistence

miner = TemplateMiner(FilePersistence("data/processed/drain3_state.bin"))
text = {c.cluster_id: c.get_template() for c in miner.drain.clusters}

blocks, seen = Counter(), {"Normal": Counter(), "Anomaly": Counter()}
with open("data/processed/sequences.csv", newline="") as f:
    for r in csv.DictReader(f):
        if r["Split"] == "train":
            blocks[r["Label"]] += 1
            seen[r["Label"]].update({int(i) for i in r["Events"].split()})

rows = []
for i in text:
    a = seen["Anomaly"][i] / blocks["Anomaly"]
    n = seen["Normal"][i] / blocks["Normal"]
    rows.append((a - n, a, n, i))

print(" ID  anomaly   normal  message")
for _, a, n, i in sorted(rows, reverse=True)[:12]:
    print(f"{i:>3}  {a:7.1%}  {n:7.1%}  {text[i][:80]}")