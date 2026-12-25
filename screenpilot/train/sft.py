"""SFT data: one example -> model inputs whose labels cover only the answer tokens."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image

from screenpilot.data import Example
from screenpilot.train.common import user_turn


def target_point(bbox, image_size, image_grid_thw) -> tuple[int, int]:
    """Box centre in the resized-image pixels Qwen2.5-VL answers in (14 px per patch)."""
    _, gh, gw = image_grid_thw.tolist()
    W, H = image_size
    x1, y1, x2, y2 = bbox
    return round((x1 + x2) / 2 * gw * 14 / W), round((y1 + y2) / 2 * gh * 14 / H)


def build_example(processor, ex: Example, root: Path):
    """Tokenize one example. Returns model inputs with labels set only on the answer."""
    image = Image.open(ex.image_path(root)).convert("RGB")
    user = user_turn(ex.instruction)
    prompt = processor.apply_chat_template([user], tokenize=False, add_generation_prompt=True)
    prompt_inputs = processor(text=[prompt], images=[image], return_tensors="pt")

    tx, ty = target_point(ex.bbox, image.size, prompt_inputs["image_grid_thw"][0])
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
