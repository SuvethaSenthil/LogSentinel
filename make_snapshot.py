"""V2 Step 4: save each block as it looked after 10 minutes of silence."""
import csv
import re
from datetime import datetime

WAIT = 600  # seconds


def main():
    seen, last, stopped, times = {}, {}, set(), {}
    print("Reading the log...")
    with open("data/raw/HDFS.log", encoding="utf-8") as f:
        for line in f:
            stamp = line[:13]
            if stamp not in times:
                times[stamp] = datetime.strptime(stamp, "%y%m%d %H%M%S").timestamp()
            now = times[stamp]
            for block in set(re.findall(r"blk_-?\d+", line)):
                if block in last and now - last[block] > WAIT:
                    stopped.add(block)
                if block not in stopped:
                    seen[block] = seen.get(block, 0) + 1
                last[block] = now

    with open("data/processed/sequences.csv", newline="", encoding="utf-8") as src, \
         open("data/processed/sequences_600.csv", "w", newline="", encoding="utf-8") as dst:
        rows = csv.DictReader(src)
        out = csv.DictWriter(dst, rows.fieldnames)
        out.writeheader()
        count = cut = 0
        for r in rows:
            events = r["Events"].split()
            keep = events[:seen[r["BlockId"]]]
            cut += len(keep) < len(events)
            count += 1
            r["Events"] = " ".join(keep)
            out.writerow(r)
    print(f"blocks written: {count:,}  shortened: {cut / count:.1%}")


if __name__ == "__main__":
    main()
