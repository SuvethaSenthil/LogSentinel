"""Step 15: turn every block into its sequence of event IDs."""
import argparse
import csv
from collections import Counter
from itertools import islice
from pathlib import Path

from drain3 import TemplateMiner
from drain3.file_persistence import FilePersistence

from step3_learn_v3 import BLOCK, clean

UNKNOWN = 0  # message that matches no training template


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, help="read only the first N lines")
    args = p.parse_args()

    with open("data/processed/splits.csv", newline="", encoding="utf-8") as f:
        info = {r["BlockId"]: (r["Label"], r["Split"]) for r in csv.DictReader(f)}

    state = Path("data/processed/drain3_state.bin")
    if not state.exists():
        raise SystemExit("Run step3_learn_v3.py first")
    miner = TemplateMiner(FilePersistence(str(state)))
    print(f"Templates loaded: {len(miner.drain.clusters)}")

    cache, sequences = {}, {}
    total, unknown = Counter(), Counter()
    with open("data/raw/HDFS.log", encoding="utf-8") as f:
        for number, line in enumerate(islice(f, args.limit), 1):
            if number % 500_000 == 0:
                print(f"read {number:,} lines...", flush=True)
            message = line.split(": ", 1)[-1].strip()
            blocks = dict.fromkeys(BLOCK.findall(message))  # unique, in order
            if not blocks:
                continue
            text = clean(message)
            if text not in cache:
                # match() never changes the templates
                found = miner.match(text, full_search_strategy="fallback")
                cache[text] = found.cluster_id if found else UNKNOWN
            event = cache[text]
            for block in blocks:
                sequences.setdefault(block, []).append(event)
                split = info[block][1]
                total[split] += 1
                unknown[split] += event == UNKNOWN

    name = "sequences_test_run.csv" if args.limit else "sequences.csv"
    out = Path("data/processed") / name
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["BlockId", "Label", "Split", "Events"])
        for block, events in sequences.items():
            w.writerow([block, *info[block], " ".join(map(str, events))])

    print(f"\nBlocks written: {len(sequences):,} -> {out}")
    for split in ("train", "val", "test"):
        print(f"{split:5s} events {total[split]:>10,}  unknown {unknown[split]:,}")


if __name__ == "__main__":
    main()
