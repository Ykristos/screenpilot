"""GRPO for GUI grounding: sample several clicks per instruction, reward the ones that land in
the target box, and push the policy toward the better-than-average ones.

    # 1. smoke test: 20 steps, watch reward and frac_learnable
    python scripts/train_grpo.py --train data/train_v2/train.jsonl --val data/train_v2/val.jsonl \
        --steps 20 --eval-every 10 --val-n 50 --out ckpt/grpo-smoke
    # 2. real run (resumes from ckpt/grpo-v1/last if it exists)
    python scripts/train_grpo.py --train data/train_v2/train.jsonl --val data/train_v2/val.jsonl \
        --out ckpt/grpo-v1
    # 3. score it exactly like the SFT adapters
    python scripts/eval.py --data data/screenspot_v2/test.jsonl --model qwen --adapter ckpt/grpo-v1/best

How one optimizer step works (prompts_per_step prompts, group_size samples each):
  1. Rollout: for each prompt, sample G answers at temperature T from the current policy.
  2. Reward: 1 if the parsed click is inside the box, else 0 (unparseable = 0).
  3. Advantage: A_i = (r_i - mean(r)) / (std(r) + eps) within the group. A group where every
     sample got the same reward has A = 0 for all of them, so it teaches nothing and is skipped
     before the expensive backward pass. frac_learnable in the log is the share that weren't.
  4. Loss: -A_i * mean log-prob of sample i's tokens, plus beta * KL(policy || base model).
     We take one gradient step per batch of rollouts, so the policy that generated the samples
     is the one being updated; the PPO ratio is exactly 1 and its clipping never triggers, which
     is why no ratio appears here.

The KL reference is the base model itself: with LoRA, turning the adapter off gives it back,
so no second copy is kept in memory.

The building blocks are in screenpilot/train/grpo.py.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from screenpilot.data import load_jsonl
from screenpilot.models.qwen_vl import QwenVL
from screenpilot.train.common import evaluate, load_policy, load_trainer_state, save
from screenpilot.train.grpo import (
    VISION_TOKENS,
    click_rewards,
    completion_mask,
    group_advantages,
    grpo_loss,
    prompt_inputs,
    repeat_inputs,
    rollout,
    token_logps,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--max-pixels", type=int, default=1280 * 28 * 28, help="same as eval")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--prompts-per-step", type=int, default=8)
    ap.add_argument("--group-size", type=int, default=8, help="samples per prompt (G)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.04, help="KL weight; 0 skips the reference pass")
    ap.add_argument("--micro-batch", type=int, default=4, help="samples per forward/backward")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--val-n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train_path, val_path = Path(args.train), Path(args.val)
    train = load_jsonl(train_path)
    val = load_jsonl(val_path)
    val = random.Random(args.seed).sample(val, min(args.val_n, len(val)))

    processor, model, state = load_policy(args.model_id, args.max_pixels, out, args.lora_r,
                                          args.lora_alpha, 0.0, vars(args))
    tok = processor.tokenizer
    eos_id = tok.convert_tokens_to_ids("<|im_end|>")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    no_vision = [[tok.convert_tokens_to_ids(t)] for t in VISION_TOKENS]
    qwen = QwenVL.from_loaded(model, processor)  # for its coordinate mapping

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)  # constant lr
    if state["step"]:
        load_trainer_state(opt, sched, out)

    order = list(range(len(train)))
    random.Random(args.seed).shuffle(order)
    if state["step"] == 0:
        acc = evaluate(model, processor, val, val_path.parent)
        print(f"step 0 (before any update)  val acc {acc:.3f} on {len(val)}", flush=True)
        state["base_acc"] = acc
    log = open(out / "log.jsonl", "a")
    G = args.group_size
    t0, start = time.time(), state["step"]

    for step in range(state["step"], args.steps):
        rewards_all, kl_sum, n_tok, n_samples, unparsed = [], 0.0, 0, 0, 0
        opt.zero_grad(set_to_none=True)

        # 1-3. rollouts, rewards, advantages; groups with equal rewards are dropped
        groups = []
        for k in range(args.prompts_per_step):
            ex = train[order[(step * args.prompts_per_step + k) % len(order)]]
            image, inputs = prompt_inputs(processor, ex, train_path.parent)
            inputs = inputs.to(model.device)
            P = inputs["input_ids"].shape[1]
            seqs = rollout(model, inputs, G, args.temperature, args.max_new_tokens, pad_id, no_vision)
            texts = tok.batch_decode(seqs[:, P:], skip_special_tokens=True)
            r, bad = click_rewards(texts, lambda pt: qwen._to_original(pt, image.size, inputs), ex.bbox)
            rewards_all += r.tolist()
            unparsed += bad
            adv = group_advantages(r)
            if adv is not None:
                groups.append((inputs, seqs, P, adv))

        # 4. loss and backward, a micro-batch at a time; one optimizer step per batch
        total = sum(len(g[1]) for g in groups)
        for inputs, seqs, P, adv in groups:
            mask = completion_mask(seqs, P, eos_id, pad_id)
            for s in range(0, G, args.micro_batch):
                sl = slice(s, s + args.micro_batch)
                m = mask[sl]
                rep = repeat_inputs(inputs, m.shape[0])
                logp = token_logps(model, rep, seqs[sl], P)
                ref = None
                if args.beta > 0:
                    with torch.no_grad(), model.disable_adapter():  # adapter off = base model
                        ref = token_logps(model, rep, seqs[sl], P)
                per_seq, kl = grpo_loss(logp, adv[sl].to(logp.device), m, ref, args.beta)
                (per_seq.sum() / total).backward()
                if kl is not None:
                    kl_sum += (kl.detach() * m).sum().item()
                n_tok += m.sum().item()
                n_samples += m.shape[0]

        if groups:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
        state["step"] = step + 1

        rec = {
            "step": state["step"],
            "reward": round(sum(rewards_all) / len(rewards_all), 4),
            "frac_learnable": round(len(groups) / args.prompts_per_step, 3),
            "kl": round(kl_sum / max(n_tok, 1), 5),
            "unparsed": round(unparsed / len(rewards_all), 3),
            "comp_len": round(n_tok / max(n_samples, 1), 1),
        }
        log.write(json.dumps(rec) + "\n")
        log.flush()
        rate = (time.time() - t0) / (state["step"] - start)
        print(f"step {rec['step']}/{args.steps}  reward {rec['reward']:.3f}  learnable {rec['frac_learnable']:.2f}  "
              f"kl {rec['kl']:.4f}  {rate:.0f}s/step  eta {rate * (args.steps - state['step']) / 3600:.1f}h", flush=True)

        if state["step"] % args.eval_every == 0 or state["step"] == args.steps:
            acc = evaluate(model, processor, val, val_path.parent)
            print(f"  val acc {acc:.3f} on {len(val)} (base {state.get('base_acc', float('nan')):.3f})", flush=True)
            log.write(json.dumps({"step": state["step"], "val_acc": acc}) + "\n")
            log.flush()
            if acc > state["best_acc"]:
                state["best_acc"] = acc
                save(model, opt, sched, state, out / "best")
            save(model, opt, sched, state, out / "last")

    print(f"done. best val acc {state['best_acc']:.3f}; adapter in {out / 'best'}")


if __name__ == "__main__":
    main()
