"""Split a training pool into train / val by screenshot, so no screen is on both sides.

    python scripts/data/split.py --data data/train_pool/dedup.jsonl --val-frac 0.05 --out-dir data/train

Writes train.jsonl and val.jsonl. Use val for learning rates and checkpoint
choice; ScreenSpot is only for final numbers.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from screenpilot.data import load_jsonl, split_by_image, write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    train, val = split_by_image(load_jsonl(args.data), args.val_frac, args.seed)
    out = Path(args.out_dir)
    write_jsonl(train, out / "train.jsonl")
    write_jsonl(val, out / "val.jsonl")
    for name, part in (("train", train), ("val", val)):
        print(f"{name:<5} {len(part):>6} examples  {dict(Counter(e.platform for e in part))}")


if __name__ == "__main__":
    main()
