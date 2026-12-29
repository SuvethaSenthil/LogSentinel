import csv
import re
from datetime import datetime

with open("data/processed/splits.csv", newline="") as f:
    train = {r["BlockId"] for r in csv.DictReader(f) if r["Split"] == "train"}

limits = (10, 60, 600, 3600)  # seconds
within = dict.fromkeys(limits, 0)
last, times, total = {}, {}, 0

with open("data/raw/HDFS.log", encoding="utf-8") as f:
    for line in f:
        stamp = line[:13]  # date and time
        if stamp not in times:
            times[stamp] = datetime.strptime(stamp, "%y%m%d %H%M%S").timestamp()
        now = times[stamp]
        for block in set(re.findall(r"blk_-?\d+", line)) & train:
            if block in last:
                total += 1
                for limit in limits:
                    within[limit] += now - last[block] <= limit
            last[block] = now

for limit in limits:
    print(f"gaps of {limit:>4} seconds or less: {within[limit] / total:.2%}")