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
import shutil
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from screenpilot.data import Example, load_jsonl  # noqa: E402
from screenpilot.metrics import CORRECT, classify  # noqa: E402
from screenpilot.models.qwen_vl import PROMPT, QwenVL  # noqa: E402

# LoRA on the language model's attention + MLP only; the vision tower stays frozen.
# Its blocks reuse some of these names, hence the "not visual" lookahead.
LORA_TARGETS = r"^(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


def build_example(processor, ex: Example, root: Path):
    """Tokenize one example. Returns model inputs with labels set only on the answer."""
    image = Image.open(ex.image_path(root)).convert("RGB")
    user = {
        "role": "user",
        "content": [{"type": "image"}, {"type": "text", "text": PROMPT.format(instruction=ex.instruction)}],
    }
    prompt = processor.apply_chat_template([user], tokenize=False, add_generation_prompt=True)
    prompt_inputs = processor(text=[prompt], images=[image], return_tensors="pt")

    # target = bbox centre, converted to the resized image the model sees
    _, gh, gw = prompt_inputs["image_grid_thw"][0].tolist()
    W, H = image.size
    x1, y1, x2, y2 = ex.bbox
    tx, ty = round((x1 + x2) / 2 * gw * 14 / W), round((y1 + y2) / 2 * gh * 14 / H)
    answer = json.dumps({"point_2d": [tx, ty]})

    full = processor.apply_chat_template(
        [user, {"role": "assistant", "content": [{"type": "text", "text": answer}]}], tokenize=False
    )
    inputs = processor(text=[full], images=[image], return_tensors="pt")
    n_prompt = prompt_inputs["input_ids"].shape[1]
    assert torch.equal(inputs["input_ids"][0, :n_prompt], prompt_inputs["input_ids"][0]), "prompt is not a prefix"
    labels = inputs["input_ids"].clone()
    labels[:, :n_prompt] = -100
    inputs["labels"] = labels
    return inputs


@torch.no_grad()
def evaluate(model, processor, examples: list[Example], root: Path) -> float:
    model.eval()
    qwen = QwenVL.from_loaded(model, processor, max_new_tokens=32)
    hits = 0
    for ex in examples:
        image = Image.open(ex.image_path(root)).convert("RGB")
        _, point = qwen.predict(image, ex.instruction)
        hits += classify(point, ex.bbox, image.size) == CORRECT
    model.train()
    return hits / max(len(examples), 1)


def save(model, opt, sched, state: dict, path: Path):
    """Write to a temp dir then rename, so a crash mid-save never leaves a half checkpoint."""
    tmp = path.with_name(path.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)  # adapter only, ~tens of MB
    torch.save({"opt": opt.state_dict(), "sched": sched.state_dict()}, tmp / "trainer.pt")
    (tmp / "state.json").write_text(json.dumps(state, indent=2))
    shutil.rmtree(path, ignore_errors=True)
    tmp.rename(path)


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

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train_path, val_path = Path(args.train), Path(args.val)
    train = load_jsonl(train_path)[: args.limit]
    val = train if val_path == train_path else load_jsonl(val_path)  # same file = overfit check
    val = random.Random(args.seed).sample(val, min(args.val_n, len(val)))

    processor = AutoProcessor.from_pretrained(args.model_id, max_pixels=args.max_pixels)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_id, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    last = out / "last"
    if (last / "state.json").exists():
        model = PeftModel.from_pretrained(model, last, is_trainable=True)
        state = json.loads((last / "state.json").read_text())
        print(f"resuming from {last} at step {state['step']}")
    else:
        cfg = LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05,
            target_modules=LORA_TARGETS, task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, cfg)
        state = {"step": 0, "best_acc": -1.0, "args": vars(args)}
    model.print_trainable_parameters()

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
        ts = torch.load(last / "trainer.pt", map_location="cpu")
        opt.load_state_dict(ts["opt"])
        sched.load_state_dict(ts["sched"])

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
            save(model, opt, sched, state, last)

    print(f"done. best val acc {state['best_acc']:.3f}; adapter in {out / 'best'}")


if __name__ == "__main__":
    main()
