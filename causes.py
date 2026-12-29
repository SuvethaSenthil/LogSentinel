import csv

GROUPS = {
    "Data transfer error": {7, 8, 9, 16, 17, 19, 20, 25, 26, 27, 28, 29, 30,
                            31, 34, 35, 36, 37, 40, 41, 44},
    "Delete problem": {22},
    "Record mismatch": {18, 33, 39, 43},
    "Block copied again": {10, 11, 12, 13, 42},
    "Empty data packet": {15},
}


def find_clues(events):
    events = set(events)  # read once and keep
    clues = [name for name, ids in GROUPS.items() if ids & events]
    if not {3, 4, 5} <= events:  # any of the three is missing
        clues.append("Write never completed")
    return clues

if __name__ == "__main__":
    total = {"Anomaly": 0, "Normal": 0}
    found = {"Anomaly": 0, "Normal": 0}
    with open("data/processed/sequences.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["Split"] == "val":
                total[r["Label"]] += 1
                found[r["Label"]] += bool(find_clues(map(int, r["Events"].split())))
    for label in total:
        print(f"{label:8s} blocks with a clue: {found[label] / total[label]:.1%}")