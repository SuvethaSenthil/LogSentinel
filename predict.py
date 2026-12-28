"""Step 25: predict Normal / Anomaly for the blocks in a log."""
import argparse

import torch
from drain3 import TemplateMiner
from drain3.file_persistence import FilePersistence

from dataset import MAX_LEN, UNKNOWN_ID
from model import BiLSTMAttention
from step3_learn_v3 import BLOCK, clean


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--file", default="data/raw/HDFS.log", help="log file to read")
    p.add_argument("--block", help="check only this block ID")
    args = p.parse_args()

    miner = TemplateMiner(FilePersistence("data/processed/drain3_state.bin"))
    saved = torch.load("best_model.pth", weights_only=True)
    model = BiLSTMAttention()
    model.load_state_dict(saved["model"])
    model.eval()

    templates, sequences = {UNKNOWN_ID: "(unknown message)"}, {}
    with open(args.file, encoding="utf-8") as f:
        for line in f:
            if args.block and args.block not in line:
                continue
            message = line.split(": ", 1)[-1].strip()
            found = miner.match(clean(message), full_search_strategy="fallback")
            event = found.cluster_id if found else UNKNOWN_ID
            if found:
                templates[event] = found.get_template()
            for block in dict.fromkeys(BLOCK.findall(message)):
                if not args.block or block == args.block:
                    sequences.setdefault(block, []).append(event)

    if not sequences:
        raise SystemExit("No matching blocks found")

    for block, events in sequences.items():
        ids = events[:MAX_LEN]
        x = torch.tensor([ids + [0] * (MAX_LEN - len(ids))])
        with torch.no_grad():
            logits, weights = model(x, torch.tensor([len(ids)]))
        score = torch.sigmoid(logits)[0].item()
        verdict = "ANOMALY" if score >= saved["threshold"] else "Normal"
        print(f"\n{block}: {verdict} (score {score:.4f}, {len(events)} events, "
              f"{events.count(UNKNOWN_ID)} unknown)")
        print("  events with the most attention:")
        for i in weights[0, :len(ids)].argsort(descending=True)[:3].tolist():
            print(f"   {weights[0, i].item():.2f}  #{i + 1}  {templates[ids[i]]}")


if __name__ == "__main__":
    main()
