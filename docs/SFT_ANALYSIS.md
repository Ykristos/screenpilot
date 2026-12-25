# SFT analysis: v1 and v2

Qwen2.5-VL-3B-Instruct + LoRA (r=16, LM only), 1 epoch over 19,911 OS-Atlas examples
(web / mobile / desktop, ~6.6k each), lr 1e-4 cosine, 16 examples per step. Adapter = step 1000.

## SFT v1 results

| eval set | zero-shot | SFT v1 | paired (lost / gained) | McNemar p |
| --- | --- | --- | --- | --- |
| ScreenSpot-v2 (n=1272) | 87.7 [85.8, 89.4] | 85.5 [83.4, 87.3] | 81 / 52 | 0.015 |
| OS-Atlas val (n=1046) | 59.9 [56.9, 62.9] | 71.0 [68.2, 73.7] | 24 / 140 | < 0.001 |

SFT clearly learned the training distribution (+11 points) but transferred negatively to
the benchmark (-2.2 points, significant in the paired test even though the CIs overlap).

## Where ScreenSpot got worse

Net change by group (gained - lost): text elements -30, icons +1 (desktop icons +6).
Almost all of the drop is on **text** elements.

The lost text cases are not near misses: the median click is 186 px outside the target
box, and 76 of the 81 lost examples are `wrong_element`. So this is not a box-convention
or coordinate offset problem. The model is choosing a different element.

## Likely cause: instruction style mismatch

| | OS-Atlas val | ScreenSpot-v2 |
| --- | --- | --- |
| instructions starting with an action verb | 22% | 74% |

- OS-Atlas web and desktop instructions are mostly the element's literal text or
  accessibility name: "Donate", "Horizontal Ruler", "Battery".
- Some desktop ones are junk: `<AXUIElement 0x17eb34b80> {pid=1420}`, private-use
  glyphs like `\uebf2`, and timestamps such as `20240904_141148`.
- ScreenSpot asks by intent: "check hourly weather", "open account protection",
  "need some help".

Training pushed the model toward literal text matching. That helps on OS-Atlas, but it hurts
when the instruction describes what to do rather than quoting the label. Icons came out
about even overall, plausibly because an icon has no visible label to match literally.

This is inferred from the counts and from reading the lost examples, not from a controlled
ablation yet.

## Other checks

- In-training val accuracy (0.81) was measured on a fixed 200-example subset. Re-scoring
  that exact subset from the eval.py predictions also gives 0.81 (full set: 0.71), so the
  in-training eval and eval.py agree. The subset is just easier; zero-shot gets 0.65 on it.
- Dedup removed 43 training examples (10 screenshots) that matched ScreenSpot-v2.

## Next experiments

1. Filter junk instructions (accessibility handles, private-use glyphs, filenames/timestamps).
2. Make instructions intent-style. Either keep the sources that already are (ricosca,
   widget_captioning) or rewrite literal labels into "click/open X" phrasing, then re-run SFT.
3. GRPO with the point-in-box reward, started from the base model, compared against SFT v1.

## SFT v2: intent-style instructions

Same hyperparameters and seed as v1; junk instructions dropped and 70% of web/desktop labels
rewritten to goal-style by Qwen2.5-VL-7B (see SFT_V2_DATA.md).

| ScreenSpot-v2 (n=1272) | zero-shot | SFT v1 | SFT v2 |
| --- | --- | --- | --- |
| overall | 87.7 | 85.5 | 86.8 |

| paired comparison | lost / gained | McNemar p | text net | icon net |
| --- | --- | --- | --- | --- |
| v2 vs zero-shot | 59 / 47 | 0.29 | -2 | -10 |
| v2 vs v1 | 46 / 63 | 0.13 | +28 | -11 |

- **The text regression is fixed.** Against v1, v2 gains 28 text examples net (web +13,
  desktop +9, mobile +6), and against zero-shot text is back to even (-2). This supports the
  instruction-style hypothesis.
- **Icons got worse instead,** mostly web (-10 vs both) and mobile. A likely cause, not yet
  checked, is that goal-style rewrites of icon labels ("open X") are less specific than the
  literal names the model matched before.
- **Overall, v2 is not significantly different from zero-shot** (p=0.29). Neither SFT run beats
  the base model on the benchmark; SFT on OS-Atlas mainly redistributes errors.
