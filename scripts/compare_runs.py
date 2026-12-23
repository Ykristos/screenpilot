"""Paired comparison of two eval runs on the same examples (e.g. zero-shot vs SFT).

    python scripts/compare_runs.py \
        results/zero_shot/qwen2.5-vl-3b__screenspot-v2_all/predictions.jsonl \
        results/sft/qwen2.5-vl-3b-sft-v1__screenspot-v2_all/predictions.jsonl

Reports how many examples flipped each way and McNemar's test. Because both runs see
the same examples, this is far more sensitive than comparing two overlapping CIs.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter


def load(path):
    return {r["id"]: r for r in map(json.loads, open(path))}


def mcnemar_p(lost: int, gained: int) -> float:
    """Two-sided McNemar test with continuity correction (normal approximation)."""
    n = lost + gained
    if n == 0:
        return 1.0
    z = (abs(lost - gained) - 1) / math.sqrt(n)
    return math.erfc(max(z, 0) / math.sqrt(2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a", help="baseline predictions.jsonl")
    ap.add_argument("b", help="new predictions.jsonl")
    ap.add_argument("--show", type=int, default=10, help="print this many lost examples")
    args = ap.parse_args()

    a, b = load(args.a), load(args.b)
    ids = sorted(a.keys() & b.keys())
    if len(ids) != len(a) or len(ids) != len(b):
        print(f"WARNING: runs share {len(ids)} ids (a has {len(a)}, b has {len(b)})")
    lost = [i for i in ids if a[i]["correct"] and not b[i]["correct"]]
    gained = [i for i in ids if not a[i]["correct"] and b[i]["correct"]]
    acc = lambda run: sum(run[i]["correct"] for i in ids) / len(ids)
    print(f"n={len(ids)}  a={acc(a):.3f}  b={acc(b):.3f}")
    print(f"lost {len(lost)}, gained {len(gained)}, McNemar p={mcnemar_p(len(lost), len(gained)):.4f}\n")

    key = lambda i: f'{b[i]["platform"]}/{b[i]["element_type"]}'
    lc, gc = Counter(map(key, lost)), Counter(map(key, gained))
    print(f"{'group':<20}{'lost':>6}{'gained':>8}{'net':>6}")
    for g in sorted(lc.keys() | gc.keys()):
        print(f"{g:<20}{lc[g]:>6}{gc[g]:>8}{gc[g] - lc[g]:>+6}")

    print(f"\nfirst {args.show} lost examples:")
    for i in lost[: args.show]:
        print(f'  {i:<12} {b[i]["instruction"][:50]!r:<54} a={a[i]["raw"]}  b={b[i]["raw"]}')


if __name__ == "__main__":
    main()
