"""GRPO building blocks: rollouts, rewards, group advantages, token log-probs, the loss.

Plain functions, so they can be unit-tested without a GPU (tests/test_grpo.py).
"""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from screenpilot.data import Example
from screenpilot.metrics import point_in_box
from screenpilot.parse import parse_point
from screenpilot.train.common import user_turn

VISION_TOKENS = ("<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>")


def prompt_inputs(processor, ex: Example, root: Path):
    image = Image.open(ex.image_path(root)).convert("RGB")
    text = processor.apply_chat_template([user_turn(ex.instruction)], tokenize=False, add_generation_prompt=True)
    return image, processor(text=[text], images=[image], return_tensors="pt")


def repeat_inputs(inputs, g: int) -> dict:
    """The same prompt and image g times, as one batch the model can take."""
    return {
        "input_ids": inputs["input_ids"].repeat(g, 1),
        "attention_mask": inputs["attention_mask"].repeat(g, 1),
        "pixel_values": inputs["pixel_values"].repeat(g, 1),  # patches of all images, concatenated
        "image_grid_thw": inputs["image_grid_thw"].repeat(g, 1),
    }


@torch.no_grad()
def rollout(model, inputs, g: int, temperature: float, max_new_tokens: int, pad_id: int, bad_words_ids):
    """Sample g completions of one prompt from the current policy. Returns full sequences."""
    model.eval()
    seqs = model.generate(**inputs, do_sample=True, temperature=temperature, top_p=1.0, top_k=0,
                          num_return_sequences=g, max_new_tokens=max_new_tokens, pad_token_id=pad_id,
                          bad_words_ids=bad_words_ids)  # a sampled image token would break re-scoring
    model.train()
    return seqs


def click_rewards(texts: list[str], to_original, bbox) -> tuple[torch.Tensor, int]:
    """1.0 if the parsed click lands in the box, else 0.0. Also returns the unparseable count.

    to_original maps a point from the model's resized-image pixels back to the screenshot's.
    """
    r, unparsed = [], 0
    for t in texts:
        pt = parse_point(t)
        unparsed += pt is None
        r.append(float(pt is not None and point_in_box(to_original(pt), bbox)))
    return torch.tensor(r), unparsed


def group_advantages(r: torch.Tensor, eps: float = 1e-4) -> torch.Tensor | None:
    """(r - mean) / std within one group. None when every reward is equal: no signal."""
    if r.std() < 1e-6:
        return None
    return (r - r.mean()) / (r.std() + eps)


def completion_mask(seqs, prompt_len: int, eos_id: int, pad_id: int) -> torch.Tensor:
    """1 for generated tokens up to and including the first end-of-turn token, else 0."""
    comp = seqs[:, prompt_len:]
    is_eos = comp == eos_id
    after_eos = (is_eos.cumsum(1) - is_eos.long()) > 0  # strictly after the first eos
    return (~after_eos & ((comp != pad_id) | is_eos)).float()


def token_logps(model, inputs, seqs, prompt_len: int) -> torch.Tensor:
    """Log-prob of each generated token under `model`, shape (batch, completion_len)."""
    n_comp = seqs.shape[1] - prompt_len
    out = model(
        input_ids=seqs, attention_mask=torch.ones_like(seqs), pixel_values=inputs["pixel_values"],
        image_grid_thw=inputs["image_grid_thw"], logits_to_keep=n_comp + 1, use_cache=False,
    )
    logits = out.logits[:, :-1].float()  # position t predicts token t+1
    return torch.log_softmax(logits, -1).gather(-1, seqs[:, prompt_len:, None]).squeeze(-1)


def grpo_loss(logp, adv, mask, ref_logp=None, beta: float = 0.0):
    """Per-sequence loss: -A * logp, plus beta * KL to the reference, averaged over each
    sequence's tokens. Returns (per-sequence loss, per-token KL or None)."""
    per_tok = -adv[:, None] * logp
    kl = None
    if ref_logp is not None and beta > 0:
        d = ref_logp - logp
        kl = torch.exp(d) - d - 1  # k3 estimator: unbiased, always >= 0
        per_tok = per_tok + beta * kl
    return (per_tok * mask).sum(1) / mask.sum(1).clamp(min=1), kl
