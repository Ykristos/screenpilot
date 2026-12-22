"""Drop training examples whose instruction is not something a person would say.

    python scripts/clean_instructions.py --data data/train/train.jsonl --out data/train_v2/clean_train.jsonl

OS-Atlas desktop labels come from accessibility trees, so some are internal handles
("<AXUIElement 0x17eb34b80> {pid=1420}"), private-use icon glyphs, filenames,
timestamps or bare numbers. Prints what was dropped per source so you can check it.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from screenpilot.data import load_jsonl, write_jsonl  # noqa: E402

_PRIVATE_USE = re.compile(r"[\ue000-\uf8ff]")
_FILENAME = re.compile(r"\.(png|jpe?g|gif|py|txt|pdf|json|html?|csv|md|sh|zip)$", re.I)
_NO_WORDS = re.compile(r"^[\W\d_]*$")  # only digits, punctuation, whitespace


def junk_reason(text: str) -> str | None:
    s = text.strip()
    if len(s) < 2:
        return "too short"
    if "AXUIElement" in s or s.startswith("<"):
        return "accessibility handle"
    if _PRIVATE_USE.search(s):
        return "icon glyph"
    if _FILENAME.search(s):
        return "filename"
    if _NO_WORDS.match(s):
        return "no words"
    if len(s.split()) > 25:
        return "too long"
    return None


def source_of(example_id: str) -> str:
    return example_id.rsplit("-", 2)[0]  # ids are <source>-<record>-<element>


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    examples = load_jsonl(args.data)
    kept, total, dropped, reasons, samples = [], Counter(), Counter(), Counter(), {}
    for ex in examples:
        src = source_of(ex.id)
        total[src] += 1
        reason = junk_reason(ex.instruction)
        if reason:
            dropped[src] += 1
            reasons[reason] += 1
            samples.setdefault(reason, []).append(ex.instruction)
        else:
            kept.append(ex)
    write_jsonl(kept, args.out)

    for src in sorted(total):
        print(f"{src:<20} dropped {dropped[src]:>5} of {total[src]:>5} ({dropped[src] / total[src]:.0%})")
    for reason, n in reasons.most_common():
        print(f"  {reason:<22} {n:>5}  e.g. {samples[reason][:4]}")
    print(f"kept {len(kept)} of {len(examples)} -> {args.out}")


if __name__ == "__main__":
    main()
