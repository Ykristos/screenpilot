# SFT v2: training data

Same split, hyperparameters and seed as SFT v1; only the instructions change.

| step | count |
| --- | --- |
| v1 training examples | 19,911 |
| after `clean_instructions.py` (junk instructions dropped) | 18,775 (-1,136, ~6%) |
| web + desktop examples sent to the rewriter (70%; 30% kept literal) | 8,529 |
| rewrites rejected by the format / label-word check (kept original label) | 403 (4.7%) |
| rewrites used | 8,126 |

Rewriter: Qwen2.5-VL-7B-Instruct, screenshot with the target boxed in red plus the label,
few-shot prompt asking for goal-style phrasing that keeps identifying words. A rewrite must
share a word stem with the label or it is rejected. Mobile sources (ricosca,
widget_captioning) were already intent-style and were not rewritten.

Prompt iteration: the first prompt produced "click the X button" for nearly every example and
dropped identifying names ("Yen Wang" -> "click the user profile name"). The second prompt,
plus the label-word check, cut "click"-led rewrites to about 1 in 5 on a 50-example preview.
