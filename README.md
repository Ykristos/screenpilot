# ScreenPilot

Fine-tuning a small vision-language model to **click the right thing on a screen**. Given a screenshot and an instruction like *"open the settings menu"*, the model answers with a point, `{"point_2d": [x, y]}`. It's correct if that point lands inside the target element's box.

Base model: [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct). Training: LoRA SFT on OS-Atlas, then GRPO with a point-in-box reward. Benchmark: [ScreenSpot-v2](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2), 1,272 examples across mobile, desktop and web.

## Results so far

ScreenSpot-v2 click accuracy, with 95% Wilson intervals:

| model | overall | text (n=718) | icon (n=554) | vs zero-shot, paired McNemar |
|---|---|---|---|---|
| Qwen2.5-VL-3B zero-shot | **87.7%** [85.8, 89.4] | 95.3% | 78.0% | |
| + SFT v1 (OS-Atlas labels) | 85.5% [83.4, 87.3] | 91.1% | 78.2% | worse, p = 0.015 |
| + SFT v2 (cleaned, intent-style rewrites) | 86.8% [84.8, 88.5] | 95.0% | 76.2% | no significant difference, p = 0.29 |
| + GRPO | in progress | | | |

On held-out OS-Atlas val, SFT v1 raised accuracy from 59.9% to 71.0%, but that gain didn't carry over to ScreenSpot. The main cause was a distribution shift: OS-Atlas instructions are literal labels ("Settings"), while ScreenSpot's describe intent ("open settings"). Rewriting the training instructions (v2) recovered the text cases but cost some icon cases. See [docs/SFT_ANALYSIS.md](docs/SFT_ANALYSIS.md) and [docs/SFT_V2_DATA.md](docs/SFT_V2_DATA.md).

## Layout

```
screenpilot/            importable library: no CLI code
  data.py               JSONL Example format, dataset readers, split by screenshot
  metrics.py            point-in-box, outcome classes, Wilson CI, summaries
  parse.py              robust parsing of the model's point answer
  models/               Qwen2.5-VL, DeepSeek-VL2, center/random baselines
  train/
    common.py           LoRA targets, model loading + resume, checkpoints, val eval
    sft.py              SFT example building (loss only on answer tokens)
    grpo.py             rollouts, rewards, group advantages, token log-probs, loss
scripts/                command-line entry points
  data/                 download → filter → convert → dedupe → split → clean/rewrite
  train_sft.py  train_grpo.py
  eval.py  compare_runs.py  visualize.py
  pods_setup.sh         RunPod setup
tests/                  pytest, CPU-only
docs/                   analyses and method notes
results/                summaries and predictions for every reported number
```

## Quickstart

```bash
pip install -e ".[data,dev]"
pytest

# sanity check the eval on synthetic data
python scripts/data/make_toy_data.py --n 200 --out data/toy
python scripts/eval.py --data data/toy/test.jsonl --model center

# zero-shot on ScreenSpot-v2, then an adapter
python scripts/eval.py --data data/screenspot_v2/test.jsonl --model qwen
python scripts/eval.py --data data/screenspot_v2/test.jsonl --model qwen --adapter ckpt/sft-v2/best

# compare two runs example by example
python scripts/compare_runs.py results/zero_shot/qwen2.5-vl-3b__screenspot-v2_all/predictions.jsonl \
    results/sft/qwen2.5-vl-3b-sft-v2__screenspot-v2_all/predictions.jsonl
```

Training commands, with the overfit check and the resume behaviour, are in the docstrings at the top of `scripts/train_sft.py` and `scripts/train_grpo.py`.

## Notes

- Qwen2.5-VL answers in pixels of its *resized* input (multiples of 28 px, capped at `max_pixels`), so every prediction is mapped back to the original screenshot before scoring. Training targets are built in the same resized space.
- Train/val are split by screenshot, and screenshots that also appear in ScreenSpot are removed (perceptual hash) before splitting.
