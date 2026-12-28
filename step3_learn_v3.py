"""Step 10: learn log templates from TRAINING blocks only."""
import argparse
import csv
import re
from collections import Counter
from itertools import islice
from pathlib import Path

from drain3 import TemplateMiner
from drain3.file_persistence import FilePersistence

BLOCK = re.compile(r"blk_-?\d+")
MASKS = [
    (BLOCK, "<BLK>"),
    (re.compile(r"\d+\.\d+\.\d+\.\d+(:\d+)?"), "<IP>"),
    (re.compile(r"(?<![\w<>])/[A-Za-z_]\S*"), "<PATH>"),
    (re.compile(r"(?<![\w.])\d+(?!\w)"), "<NUM>"),
]


def clean(message):
    for pattern, tag in MASKS:
        message = pattern.sub(tag, message)
    # put "Interrupted" first, so Drain3 keeps it apart from "terminating"
    if message.endswith(" Interrupted."):
        message = "Interrupted " + message.removesuffix(" Interrupted.")
    # a list of several IPs counts as one value
    return re.sub(r"<IP>(,? <IP>)+", "<IP>", message)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, help="read only the first N lines")
    args = p.parse_args()

    with open("data/processed/splits.csv", newline="", encoding="utf-8") as f:
        train = {r["BlockId"] for r in csv.DictReader(f) if r["Split"] == "train"}

    state = Path("data/processed/drain3_state.bin")
    state.unlink(missing_ok=True)  # always start fresh
    miner = TemplateMiner(FilePersistence(str(state)))

    templates, counts, used = {}, Counter(), 0
    with open("data/raw/HDFS.log", encoding="utf-8") as f:
        for number, line in enumerate(islice(f, args.limit), 1):
            if number % 500_000 == 0:
                print(f"read {number:,} lines...", flush=True)
            message = line.split(": ", 1)[-1].strip()
            blocks = set(BLOCK.findall(message))
            if not blocks or not blocks <= train:
                continue
            result = miner.add_log_message(clean(message))
            cid = result["cluster_id"]
            templates[cid] = result["template_mined"]
            counts[cid] += 1
            used += 1

    print(f"\nTraining lines used: {used:,}")
    print(f"Templates found: {len(templates)}\n")
    for cid in sorted(templates):
        print(f"{cid:>3} {counts[cid]:>10,}  {templates[cid]}")


if __name__ == "__main__":
    main()
