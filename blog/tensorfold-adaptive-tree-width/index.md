# Intel Arc Pro B70: 2x generation speed on a 121,000-token prompt

> With PR #3052, TensorFold picks its draft-tree width every round: level with the best fixed setting under 8,000 tokens, +6 % at 121,000, and about 2x the default.

- Date: 2026-12-07
- Language: en
- URL: https://0x0800.com/blog/tensorfold-adaptive-tree-width/
- Tags: b70, tensorfold, xpu, speculative-decoding, dflash2, qwen
- Translation (fr): https://0x0800.com/fr/blog/tensorfold-adaptive-tree-width/


Speculative decoding saves time because a small model, the drafter, proposes several tokens ahead each round, arranged as a tree. The big model checks the whole tree in one pass and keeps the longest path it would have produced itself. A wider tree keeps more tokens per round, but makes the pass more expensive. And that cost depends on the context: on our Intel Arc Pro B70 with Qwen3.8-27B, one more node costs about 0.4 ms with a prompt of some thirty tokens, and 14.3 ms with a 121,000-token one.

Without PR #3052, TensorFold sets the tree width once, at server start (`XPU_TREE`, 15 by default). Width 15 is right for a short question and a poor choice for a long document. You had to pick one, and restart to change it.

With PR #3052, the server picks the width every round, from the pass times it measures itself for each context band and from the number of tokens it estimates it will keep.

{{< keyfigures >}}
[
  {"label": "Generation at 121,022 tokens", "value": "≈×2", "detail": "on the reference prompt: 14.0 tok/s at width 15 (default), 28.2 and 30.9 adaptive on two servers"},
  {"label": "Vs. the best fixed setting", "value": "+6.2 %", "detail": "at ~121,000 tokens, ± 1.3, ahead on 8 of 8 prompts"},
  {"label": "Short and mid-size contexts", "value": "level", "detail": "with the best fixed width for each context, on average"},
  {"label": "Output tokens", "value": "identical", "detail": "same output on every arm and every prompt"}
]
{{< /keyfigures >}}

## What the animation shows

[The animated demo](/demo/adaptive-tree-width/) replays, round by round, three servers writing the same answer: the default setting, the adaptive server, and a server restarted with the best width for each context. The trees, their widths, the tokens kept and the pass times are the logged rounds, replayed for one prompt per context. In those replays, at 35 tokens of context, all three finish together; at 7,600, the default setting starts to lag; at 121,000, every node is heavy, and the adaptive server finishes first with trees of about two nodes on average.

## The measurements

For each kind of context, we measured the adaptive server against the best fixed width for that context, on a fresh server per arm, greedy, 256 tokens per request.

| Context | Prompts | Best fixed width | Adaptive (tok/s) | Best fixed (tok/s) | Gap |
|---|---:|---:|---:|---:|---:|
| Short text, ~30 tokens | 10 | 13 | 93.74 | 93.97 | −0.21 % ± 0.75 |
| Short code, ~35 tokens | 10 | 14 | 149.14 | 148.61 | +0.36 % ± 0.56 |
| Code, ~7,600 tokens | 16 | 7 | 82.31 | 82.50 | −0.29 % ± 0.53 |
| **Code, ~121,000 tokens** | 8 | 3 | **31.84** | 29.99 | **+6.17 % ± 1.26** |

Below 8,000 tokens it is level on average, not on every prompt: depending on the prompt, the gap ranges from −6.3 % to +3.8 %. At 121,000 tokens all 8 prompts are ahead, from +1.7 % to +10.5 %, because the width also adapts within a single request.

A fixed server can only have one width, chosen once for every context. Width 3, the best at 121,000 tokens, gives up 22 % on short text, 36 % on short code and 15 % at about 7,600 tokens (exact-replay measurements, against the best width of each context). Width 15, the old default, runs at 14.0 tok/s on the 121,022-token reference prompt, where the adaptive server reaches 28.15 and 30.93. The adaptive server gives up nothing on average: it is as if you restarted it with the right setting for every kind of context.

{{< callout label="Twice as fast, in generation" >}}
Against the default width 15, on the 121,022-token reference prompt, generation speed goes from 14.0 to 28.15 and 30.93 tok/s (two adaptive servers, a single prompt: the other prompts of this size were not measured against the default). Prefill, about 100 s at that size, is the same on both sides: for a 256-token answer, the whole request is faster by some ten seconds out of about two minutes.
{{< /callout >}}

## The same tokens

The tree width changes how fast tokens arrive, not which tokens: with greedy decoding, the hash of the output tokens is identical on every measured arm and prompt, and so it is with sampling and a fixed seed on 12 text prompts. That is also what makes the replay exact: from traces that record each round's full tree, any width rule can be replayed offline and gives the same text.

## The PR is in main

PR #3052 targets the case of one stream served alone with its DFlash2 drafter on XPU. One calibration fix also touches shared code that serves Qwen 3.5 on CUDA, so the TensorFold maintainer ran their own comparison on GB10: identical tokens in every cell (none of the 12 prompt rows differ) and speed within 0.6 % ([comment](https://github.com/ashhart/TensorFold/pull/3052#issuecomment-7371993661)). On 3 December 2026 the maintainer's review agent (signed Synthena) declared the PR ready to land on its rebased head ([comment](https://github.com/ashhart/TensorFold/pull/3052#issuecomment-7373188028)). It was merged into main on 7 December 2026 ([PR page](https://github.com/ashhart/TensorFold/pull/3052)); between the head measured here and the merge, only formatting, documentation and the changelog moved. The PR's receipt holds the per-request logs, the traces and the scripts to redo everything.

Hardware and settings: one Intel Arc Pro B70, Qwen3.8-27B in GPTQ Int4 with the DFlash2 drafter, greedy decoding, 256 tokens per request, a fresh server per arm.


## Sources

- https://github.com/ashhart/TensorFold/pull/3052
- https://github.com/ashhart/TensorFold/pull/3052#issuecomment-7349681335
- https://github.com/ashhart/TensorFold/pull/3052#issuecomment-7371993661
- https://github.com/ashhart/TensorFold/pull/3052#issuecomment-7373188028
- PR receipt: docs/receipts/xpu-qwen27-lone-tree-width (README, runs/prompts44/summary.md); comment of 2026-12-02: 4 contexts, 44 prompts, exact replay, 121,022-token reference prompt at 14.0 tok/s at width 15 against 28.15 and 30.93 adaptive
- Maintainer comments of 2026-12-03: "READY to land", GB10 A/B (Qwen 3.5, CUDA), then rebased head

