"""Pieces shared by the SFT and GRPO trainers: model loading, LoRA, checkpoints, val eval."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch
from PIL import Image

from screenpilot.data import Example
from screenpilot.metrics import CORRECT, classify
from screenpilot.models.qwen_vl import PROMPT, QwenVL

# LoRA on the language model's attention + MLP only; the vision tower stays frozen.
# Its blocks reuse some of these names, hence the "not visual" lookahead.
LORA_TARGETS = r"^(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


def user_turn(instruction: str) -> dict:
    """The chat message eval uses: image first, then the grounding prompt."""
    return {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT.format(instruction=instruction)}]}


def load_policy(model_id: str, max_pixels: int, out: Path, lora_r: int, lora_alpha: int,
                lora_dropout: float, args: dict):
    """Load processor + base model with a trainable LoRA adapter.

    If out/last has a checkpoint, the adapter is loaded from it and its saved state is
    returned, so the caller resumes where it stopped. Otherwise a fresh adapter is made.
    """
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id, max_pixels=max_pixels)
    model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    last = out / "last"
    if (last / "state.json").exists():
        model = PeftModel.from_pretrained(model, last, is_trainable=True)
        state = json.loads((last / "state.json").read_text())
        print(f"resuming from {last} at step {state['step']}")
    else:
        cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                         target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg)
        state = {"step": 0, "best_acc": -1.0, "args": args}
    model.print_trainable_parameters()
    return processor, model, state


def load_trainer_state(opt, sched, out: Path) -> None:
    ts = torch.load(out / "last" / "trainer.pt", map_location="cpu")
    opt.load_state_dict(ts["opt"])
    sched.load_state_dict(ts["sched"])


def save(model, opt, sched, state: dict, path: Path) -> None:
    """Write to a temp dir then rename, so a crash mid-save never leaves a half checkpoint."""
    tmp = path.with_name(path.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)  # adapter only, ~tens of MB
    torch.save({"opt": opt.state_dict(), "sched": sched.state_dict()}, tmp / "trainer.pt")
    (tmp / "state.json").write_text(json.dumps(state, indent=2))
    shutil.rmtree(path, ignore_errors=True)
    tmp.rename(path)


@torch.no_grad()
def evaluate(model, processor, examples: list[Example], root: Path) -> float:
    """Greedy accuracy on `examples`, scored exactly like scripts/eval.py."""
    model.eval()
    qwen = QwenVL.from_loaded(model, processor, max_new_tokens=32)
    hits = 0
    for ex in examples:
        image = Image.open(ex.image_path(root)).convert("RGB")
        _, point = qwen.predict(image, ex.instruction)
        hits += classify(point, ex.bbox, image.size) == CORRECT
    model.train()
    return hits / max(len(examples), 1)
