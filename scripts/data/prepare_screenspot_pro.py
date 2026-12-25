"""Convert a downloaded ScreenSpot-Pro release into our JSONL format.

    hf download likaixin/ScreenSpot-Pro --repo-type dataset --local-dir raw/ScreenSpot-Pro
    python scripts/data/prepare_screenspot_pro.py \
        --annotations raw/ScreenSpot-Pro/annotations --images raw/ScreenSpot-Pro/images \
        --out data/screenspot_pro/test.jsonl

ScreenSpot-Pro is high-resolution screenshots of professional apps (IDEs, CAD, Office,
creative and scientific tools), with one JSON file per app. Each record is expected to have
img_filename, bbox [x1, y1, x2, y2] in pixels, instruction, ui_type (text / icon) and group
(Dev, Creative, CAD, Scientific, Office, OS). We store group as `platform` so eval.py's
per-group report breaks results down by app category.

The schema is from memory, not verified: the script checks the boxes against each image
and stops if most of them don't fit, which is what a wrong box format looks like.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

from screenpilot.data import Example, write_jsonl


def iter_screenspot_pro(annotation_dir: Path, image_dir: Path):
    files = sorted(annotation_dir.glob("*.json"))
    if not files:
        sys.exit(f"no .json files in {annotation_dir}")
    for f in files:
        for i, r in enumerate(json.load(open(f))):
            yield Example(
                id=f"{f.stem}-{r.get('id', i)}",
                image=str((image_dir / r["img_filename"]).resolve()),
                instruction=r["instruction"],
                bbox=tuple(float(v) for v in r["bbox"]),
                platform=r.get("group", "unknown"),
                element_type=r.get("ui_type", "unknown"),
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    examples = list(iter_screenspot_pro(Path(args.annotations), Path(args.images)))
    missing = [ex for ex in examples if not Path(ex.image).exists()]
    if missing:
        sys.exit(f"{len(missing)}/{len(examples)} images not found, e.g. {missing[0].image}")

    bad, sizes, rel_area = 0, Counter(), []
    for ex in examples:
        with Image.open(ex.image) as im:
            w, h = im.size
        sizes[f"{w}x{h}"] += 1
        x1, y1, x2, y2 = ex.bbox
        if not (0 <= x1 < x2 <= w + 1 and 0 <= y1 < y2 <= h + 1):
            bad += 1
            if bad <= 5:
                print(f"WARNING bbox outside image: {ex.id} {ex.bbox} image {w}x{h}")
        else:
            rel_area.append((x2 - x1) * (y2 - y1) / (w * h))
    if bad > 0.05 * len(examples):
        sys.exit(f"{bad}/{len(examples)} boxes don't fit as [x1, y1, x2, y2]; the box format differs.")

    write_jsonl(examples, args.out)
    rel_area.sort()
    print(f"wrote {len(examples)} examples to {args.out} ({bad} bad boxes)")
    print(f"median target = {100 * rel_area[len(rel_area) // 2]:.3f}% of the screen")
    print("most common sizes:", sizes.most_common(3))
    print(Counter((e.platform, e.element_type) for e in examples))


if __name__ == "__main__":
    main()
