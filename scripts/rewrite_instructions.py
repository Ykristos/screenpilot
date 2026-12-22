"""Rewrite literal labels ("Donate") into intent-style instructions ("make a donation").

    # look at 50 rewrites first, then run everything
    python scripts/rewrite_instructions.py --data data/train_v2/clean_train.jsonl \
        --out data/train_v2/train.jsonl --limit 50
    python scripts/rewrite_instructions.py --data data/train_v2/clean_train.jsonl \
        --out data/train_v2/train.jsonl

ScreenSpot asks by intent ("check hourly weather"), but OS-Atlas web and desktop
instructions are mostly the element's visible text. A VLM sees the screenshot with the
target boxed in red, plus the label, and writes what a user would ask for.

Only --sources are rewritten (mobile is already intent-style), and --keep-literal of those
keep their original text, so the model still handles "click 'Donate'"-style requests.
Every decision is logged to <out>.rewrites.jsonl ({id, original, rewritten, raw}), which is
also the resume cache: rerun the same command after a crash and finished ids are skipped.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from screenpilot.data import load_jsonl, write_jsonl  # noqa: E402

PROMPT = (
    "The red box marks one element on this screenshot. Its label is: {label}\n"
    "Write the instruction a user would give to get this element clicked, phrased as the goal "
    "they have, the way people ask for things. Rules:\n"
    "- Prefer a goal verb (open, check, view, go to, sign in, search, read, play, show) over \"click\".\n"
    "- Keep the words that make it identifiable: names, titles, numbers from the label.\n"
    "- Only describe what is visible; do not guess hidden purposes.\n"
    "- 2 to 8 lowercase words, no quotes.\n"
    "Examples:\n"
    "Weather forecast Sat High temperature 93 -> check saturday's weather\n"
    "Sign in -> sign in to my account\n"
    "READ MORE -> read the full article\n"
    "Bluetooth -> open bluetooth settings\n"
    "Yen Wang -> open yen wang's profile\n"
    "Answer with the instruction only."
)
DEFAULT_SOURCES = "fineweb_sub,linux_splited,macos_splited"


def source_of(example_id: str) -> str:
    return example_id.rsplit("-", 2)[0]


def boxed(path: str, bbox) -> Image.Image:
    im = Image.open(path).convert("RGB")
    w = max(3, round(min(im.size) / 200))
    ImageDraw.Draw(im).rectangle(bbox, outline=(255, 0, 0), width=w)
    return im


def clean_output(raw: str, label: str) -> str | None:
    """First line, quotes stripped; None if it doesn't look like a short instruction."""
    s = raw.strip().splitlines()[0].strip() if raw.strip() else ""
    s = re.sub(r"^(instruction|answer)\s*:\s*", "", s, flags=re.I).strip().strip("\"'`.").strip()
    n = len(s.split())
    if not s or n < 2 or n > 12 or "red box" in s.lower():
        return None
    if not keeps_label_words(label, s):
        return None  # e.g. "Yen Wang" -> "click the user profile name": no longer identifies the element
    return s


_WORD = re.compile(r"[^\W\d_]{3,}")  # letters only, 3+ characters, any script


def keeps_label_words(label: str, text: str) -> bool:
    """True if the rewrite shares a word stem with the label, or the label has no usable words.

    Stems are the first 4 letters, so "Disks" matches "disk" and "Gainers" matches "gainers".
    """
    stems = lambda t: {w[:4] for w in _WORD.findall(t.lower())}
    label_stems = stems(label)
    return not label_stems or bool(label_stems & stems(text))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--sources", default=DEFAULT_SOURCES, help="comma-separated id prefixes to rewrite")
    ap.add_argument("--keep-literal", type=float, default=0.3, help="fraction of those left as-is")
    ap.add_argument("--max-pixels", type=int, default=640 * 28 * 28, help="smaller than eval: speed")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="rewrite only N, print them, and stop")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from transformers import AutoModelForImageTextToText, AutoProcessor

    examples = load_jsonl(args.data)
    data_root = Path(args.data).parent
    sources = set(args.sources.split(","))
    rng = random.Random(args.seed)
    todo = [ex for ex in examples if source_of(ex.id) in sources and rng.random() >= args.keep_literal]
    if args.limit:
        todo = random.Random(args.seed).sample(todo, min(args.limit, len(todo)))

    log_path = Path(args.out).with_suffix(".rewrites.jsonl")
    if args.limit:
        log_path = log_path.with_name(log_path.stem + ".preview.jsonl")
    done = {}
    if log_path.exists() and not args.limit:
        done = {r["id"]: r for r in map(json.loads, open(log_path))}
    todo = [ex for ex in todo if ex.id not in done]
    print(f"{len(examples)} examples; rewriting {len(todo)} more ({len(done)} already done)")

    if todo:
        processor = AutoProcessor.from_pretrained(args.model_id, max_pixels=args.max_pixels)
        processor.tokenizer.padding_side = "left"  # batched generation needs left padding
        model = AutoModelForImageTextToText.from_pretrained(
            args.model_id, torch_dtype=torch.bfloat16, device_map="auto"
        ).eval()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(log_path, "w" if args.limit else "a")
        t0 = time.time()
        for b in range(0, len(todo), args.batch_size):
            batch = todo[b : b + args.batch_size]
            images = [boxed(ex.image_path(data_root), ex.bbox) for ex in batch]
            texts = [
                processor.apply_chat_template(
                    [{"role": "user", "content": [
                        {"type": "image"},
                        {"type": "text", "text": PROMPT.format(label=json.dumps(ex.instruction))},
                    ]}],
                    tokenize=False, add_generation_prompt=True,
                )
                for ex in batch
            ]
            inputs = processor(text=texts, images=images, return_tensors="pt", padding=True).to(model.device)
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=24, do_sample=False)
            raws = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            for ex, raw in zip(batch, raws):
                rec = {"id": ex.id, "original": ex.instruction, "rewritten": clean_output(raw, ex.instruction), "raw": raw}
                done[ex.id] = rec
                log.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if args.limit:
                    print(f"  {ex.instruction[:40]!r:<44} -> {rec['rewritten']!r}")
            log.flush()
            n = b + len(batch)
            if n % (args.batch_size * 25) < args.batch_size:
                rate = (time.time() - t0) / n
                print(f"  {n}/{len(todo)}  {rate:.2f}s/example  eta {rate * (len(todo) - n) / 3600:.1f}h", flush=True)

    rejected = sum(r["rewritten"] is None for r in done.values())
    print(f"{len(done)} rewritten, {rejected} rejected by the format check (kept original)")
    if args.limit:
        print(f"preview only; full rewrites not written. Log: {log_path}")
        return
    out = [replace(ex, instruction=done[ex.id]["rewritten"]) if done.get(ex.id, {}).get("rewritten") else ex
           for ex in examples]
    write_jsonl(out, args.out)
    print(f"wrote {len(out)} examples -> {args.out}; log of every rewrite in {log_path}")


if __name__ == "__main__":
    main()
