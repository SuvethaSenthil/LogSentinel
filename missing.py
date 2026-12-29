import csv
from collections import Counter

from causes import find_clues

total, seen = Counter(), {"normal": Counter(), "no clue": Counter()}
with open("data/processed/sequences.csv", newline="") as f:
    for r in csv.DictReader(f):
        if r["Split"] != "train":
            continue
        events = set(map(int, r["Events"].split()))
        if r["Label"] == "Normal":
            group = "normal"
        elif not find_clues(events):
            group = "no clue"
        else:
            continue
        total[group] += 1
        seen[group].update(events)

print("blocks without a clue:", total["no clue"])
print(" ID  no clue   normal")
for i in range(1, 45):
    a = seen["no clue"][i] / total["no clue"]
    n = seen["normal"][i] / total["normal"]
    if abs(a - n) > 0.10:
        print(f"{i:>3}  {a:7.1%}  {n:7.1%}")