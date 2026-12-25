"""Keep only the OS-Atlas records whose screenshot is on disk, without loading the whole JSON.

This streams the top-level array one record at a time, so memory stays small. Example usage:

    python scripts/data/filter_os_atlas.py raw/os_atlas/fineweb_3m.json raw/os_atlas/fineweb \
        raw/os_atlas/fineweb_sub.json
"""

from __future__ import annotations

import argparse
import json
import os

CHUNK = 64 << 20  # 64 MB


def iter_array(path):
    dec = json.JSONDecoder()
    with open(path, encoding="utf-8") as f:
        buf, pos, eof = f.read(CHUNK), 0, False
        pos = buf.index("[") + 1
        while True:
            while pos < len(buf) and buf[pos] in " \t\r\n,":
                pos += 1
            if pos < len(buf) and buf[pos] == "]":
                return
            try:
                obj, end = dec.raw_decode(buf, pos)
            except json.JSONDecodeError:
                if eof:
                    raise
                more = f.read(CHUNK)
                eof = not more
                buf, pos = buf[pos:] + more, 0
                continue
            yield obj
            pos = end
            if pos > CHUNK:  # drop what's been parsed
                buf, pos = buf[pos:], 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("annotations")
    ap.add_argument("image_dir")
    ap.add_argument("out")
    args = ap.parse_args()

    on_disk = {os.path.relpath(os.path.join(dp, f), args.image_dir)
               for dp, _, files in os.walk(args.image_dir) for f in files}
    print(f"{len(on_disk)} images in {args.image_dir}")
    kept = []
    for i, r in enumerate(iter_array(args.annotations)):
        if os.path.normpath(r["img_filename"]) in on_disk:
            kept.append(r)
        if (i + 1) % 200000 == 0:
            print(f"  scanned {i + 1}, kept {len(kept)}", flush=True)
    with open(args.out, "w") as f:
        json.dump(kept, f)
    print(f"kept {len(kept)} of {i + 1} records -> {args.out}")


if __name__ == "__main__":
    main()
