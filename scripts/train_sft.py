"""LoRA SFT of Qwen2.5-VL on the grounding JSONL: screenshot + instruction -> {"point_2d": [x, y]}.
    
    Examples:
    
    # 1. overfit test: 50 examples, many passes. Train loss should go near 0 and
    #    train-set accuracy near 100%. If not, something is broken; don't scale up.
    python scripts/train_sft.py --train data/train/train.jsonl --val data/train/train.jsonl \
        --limit 50 --epochs 20 --grad-accum 4 --eval-every 50 --val-n 50 --out ckpt/overfit

    # 2. real run (resumes automatically from ckpt/sft-v1/last if it exists)
    python scripts/train_sft.py --train data/train/train.jsonl --val data/train/val.jsonl \
        --out ckpt/sft-v1

    # 3. score the adapter on the benchmark with the usual eval
    python scripts/eval.py --data data/screenspot_v2/test.jsonl --model qwen \
        --adapter ckpt/sft-v1/best

The prompt is the same PROMPT eval uses, and the target point is in the resized-image
pixels Qwen2.5-VL answers in, so eval.py's --coord-space resized maps it back unchanged.
Only the answer tokens are trained on; the prompt and image tokens are masked out.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

from screenpilot.data import load_jsonl
from screenpilot.train.common import evaluate, load_policy, load_trainer_state, save
from screenpilot.train.sft import build_example


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True, help="checkpoint dir: last/, best/, log.jsonl")
    ap.add_argument("--model-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--max-pixels", type=int, default=1280 * 28 * 28, help="same as eval")
    ap.add_argument("--limit", type=int, default=None, help="train on the first N examples only")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=float, default=0.03, help="fraction of steps")
    ap.add_argument("--grad-accum", type=int, default=16, help="examples per optimizer step")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=200, help="optimizer steps between val + checkpoint")
    ap.add_argument("--val-n", type=int, default=200, help="val examples scored at each eval")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from transformers import get_cosine_schedule_with_warmup

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train_path, val_path = Path(args.train), Path(args.val)
    train = load_jsonl(train_path)[: args.limit]
    val = train if val_path == train_path else load_jsonl(val_path)  # same file = overfit check
    val = random.Random(args.seed).sample(val, min(args.val_n, len(val)))

    processor, model, state = load_policy(args.model_id, args.max_pixels, out, args.lora_r,
                                          args.lora_alpha, 0.05, vars(args))

    # one fixed example order for the whole run, so a resume skips exactly what was done
    order = []
    for epoch in range(math.ceil(args.epochs)):
        idx = list(range(len(train)))
        random.Random(args.seed + epoch).shuffle(idx)
        order += idx
    order = order[: int(len(train) * args.epochs)]
    total_steps = max(len(order) // args.grad_accum, 1)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, int(args.warmup * total_steps), total_steps)
    if state["step"]:
        load_trainer_state(opt, sched, out)

    print(f"{len(train)} train examples, {total_steps} optimizer steps of {args.grad_accum}")
    model.train()
    log = open(out / "log.jsonl", "a")
    t0, start, run_loss, n_loss = time.time(), state["step"], 0.0, 0
    for step in range(state["step"], total_steps):
        for k in range(args.grad_accum):
            ex = train[order[step * args.grad_accum + k]]
            inputs = build_example(processor, ex, train_path.parent).to(model.device)
            loss = model(**inputs).loss
            if not torch.isfinite(loss):
                sys.exit(f"non-finite loss at step {step} on {ex.id}; lower --lr")
            (loss / args.grad_accum).backward()
            run_loss, n_loss = run_loss + loss.item(), n_loss + 1
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        state["step"] = step + 1

        if state["step"] % 10 == 0:
            rate = (time.time() - t0) / (state["step"] - start)
            rec = {"step": state["step"], "loss": round(run_loss / n_loss, 4), "lr": sched.get_last_lr()[0]}
            print(f"step {state['step']}/{total_steps}  loss {rec['loss']:.4f}  "
                  f"{rate:.1f}s/step  eta {rate * (total_steps - state['step']) / 3600:.1f}h", flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            run_loss, n_loss = 0.0, 0

        if state["step"] % args.eval_every == 0 or state["step"] == total_steps:
            acc = evaluate(model, processor, val, val_path.parent)
            print(f"  val acc {acc:.3f} on {len(val)} examples", flush=True)
            log.write(json.dumps({"step": state["step"], "val_acc": acc}) + "\n")
            log.flush()
            if acc > state["best_acc"]:
                state["best_acc"] = acc
                save(model, opt, sched, state, out / "best")
            save(model, opt, sched, state, out / "last")

    print(f"done. best val acc {state['best_acc']:.3f}; adapter in {out / 'best'}")


if __name__ == "__main__":
    main()
