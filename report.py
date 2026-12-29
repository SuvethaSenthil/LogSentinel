"""V3 Step 5: investigation report for one block."""
import argparse
import csv
import re
from collections import Counter
from pathlib import Path

from drain3 import TemplateMiner
from drain3.file_persistence import FilePersistence

from causes import find_clues
from step3_learn_v3 import clean

IP = re.compile(r"\d+\.\d+\.\d+\.\d+")


def first_demo_anomaly():
    with open("data/demo/blocks.csv", newline="", encoding="utf-8") as f:
        return next(r["BlockId"] for r in csv.DictReader(f) if r["Label"] == "Anomaly")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--block", help="block ID (default: first demo anomaly)")
    p.add_argument("--file", default="data/demo/demo.log")
    args = p.parse_args()
    block = args.block or first_demo_anomaly()

    miner = TemplateMiner(FilePersistence("data/processed/drain3_state.bin"))
    same_block = re.compile(re.escape(block) + r"(?!\d)")
    events, computers, timeline = [], Counter(), []
    with open(args.file, encoding="utf-8") as f:
        for line in f:
            if not same_block.search(line):
                continue
            message = line.split(": ", 1)[-1].strip()
            found = miner.match(clean(message), full_search_strategy="fallback")
            events.append(found.cluster_id if found else 45)
            computers.update(set(IP.findall(message)))
            timeline.append(f"{line[:6]} {line[7:13]}  {message[:110]}")

    if not events:
        raise SystemExit("Block not found in this file")

    report = [f"Investigation report: {block}",
              f"Log lines: {len(events)}", "",
              "Possible problems (clues, not proof):"]
    report += [f"  - {c}" for c in find_clues(events)] or ["  - no clue found"]
    report += ["", "Computers mentioned (number of lines):"]
    report += [f"  {ip}: {n}" for ip, n in computers.most_common()]
    report += ["", "Timeline (date time message):"] + timeline
    text = "\n".join(report)
    print(text)

    Path("reports").mkdir(exist_ok=True)
    Path(f"reports/{block}.txt").write_text(text, encoding="utf-8")
    print(f"\nSaved reports/{block}.txt")


if __name__ == "__main__":
    main()
