# Intel Arc Pro B70: the drafter only read the end of the prompt

> TensorFold's drafter now sees the end of the prompt on Intel Arc Pro B70: +79 % when the answer is in it, +11.8 % on the receipt, same tokens.

- Date: 2026-12-11
- Language: en
- URL: https://0x0800.com/blog/tensorfold-drafter-window/
- Tags: b70, tensorfold, xpu, speculative-decoding, dflash2, qwen
- Translation (fr): https://0x0800.com/fr/blog/tensorfold-drafter-window/


In speculative decoding, a small model, the drafter, proposes several tokens ahead, and the big model checks them in one pass. The better the drafter guesses, the more tokens each round keeps. To guess, Qwen3.8-27B's DFlash2 drafter looks at the last 2,047 positions of the prompt.

On our Intel Arc Pro B70, it only saw part of them. TensorFold reads a long prompt in chunks, and for every chunk a function meant to "skip" rows that are too old was called even when there was nothing to skip. That empty call wiped out what the earlier chunks had left. On a prompt of several chunks, the drafter only saw the last one.

The output did not suffer: the big model checks every proposal, and the output tokens are the same with or without the bug. Only speed suffered, and we found it while profiling the drafter.

{{< keyfigures >}}
[
  {"label": "Answer found in the prompt", "value": "+79 %", "detail": "69.6 → 124.8 tok/s; 3.74 → 6.55 tokens kept per round"},
  {"label": "Performance receipt", "value": "+11.8 %", "detail": "142.2 → 159.0 tok/s, 0.5 % noise, checked by the repository's tool"},
  {"label": "121,022-token prompt", "value": "+4.8 %", "detail": "29.99 → 31.43 tok/s generation"},
  {"label": "Output tokens", "value": "identical", "detail": "in every measured cell, with and without the fix"}
]
{{< /keyfigures >}}

## The fix first cost speed

The fix is one condition: only skip when there are rows to skip. But a drafter that finally sees 2,047 positions every round does more work than one that saw only a few. On its own, the fix is therefore slower than main at most prompt lengths, by 2 to 11 %. It only wins clearly where seeing the prompt really helps: when the model is asked to copy back a line from it, +59 %.

To ship the fix without a loss, we made that work cheaper, with two kernels that produce the same bytes as the ones they replace:

- the drafter's attention becomes two kernels: the first computes the scores of the 4 heads that share the same keys while reading those keys once, the second takes the weighted sum of the values in the same order as before;
- for one stream, the big model's verify attention goes through a version whose unused branches are removed at compile time.

From 1,348 prompt tokens up, the two kernels bring 9 to 14 % over the fix alone; on a 34-token prompt, where the drafter has little to read, 1.3 %.

## The measurements

Six fresh servers on the same card, in the order main, fix alone, full PR, full PR, fix alone, main; greedy decoding, 256 tokens per request, one warm-up then three measured requests. Generation speed in tok/s, mean of the two servers of each version.

| Prompt (tokens) | main | fix alone | full PR | PR / main |
|---:|---:|---:|---:|---:|
| 34 | 140.44 | 140.51 | 142.40 | +1.4 % |
| 1,348 | 97.19 | 86.81 | 94.77 | −2.5 % |
| 7,588 | 69.00 | 62.10 | 71.04 | +3.0 % |
| 28,946 | 54.01 | 49.05 | 54.90 | +1.7 % |
| 58,543 | 44.54 | 43.68 | 49.02 | +10.1 % |
| 121,022 | 29.99 | 27.63 | 31.43 | +4.8 % |

One cell stays under main: 1,348 tokens, at −2.5 %. The two main servers there differ from each other by 4 % (99.20 and 95.18), and the two pairs read 0.952 and 0.999. We publish it as it is.

On five tasks of 6,300 to 6,500 tokens, same protocol, the full PR is ahead of main everywhere (tokens kept per round: median of each version's first server):

| Task | main | full PR | Change | Tokens kept per round |
|---|---:|---:|---:|---|
| Write code | 73.9 | 80.8 | +9.3 % | 4.13 → 4.34 |
| Copy code | 147.1 | 150.7 | +2.4 % | 7.95 → 7.95 |
| Summarise a text | 78.1 | 81.7 | +4.6 % | 4.27 → 4.34 |
| Find a line in the prompt | 69.6 | 124.8 | +79.4 % | 3.74 → 6.55 |
| Copy a text | 90.2 | 96.6 | +7.1 % | 4.91 → 5.13 |

TensorFold's performance receipt (`tools/perf_receipt.py`, two alternating main/PR pairs, with a token check) gives +11.8 %, with 0.5 % noise on main. With 4 and 8 concurrent streams, the PR stays level: between −2.7 % and +1.6 % depending on the cell, with no token difference between a stream served alone and the same stream served with others.

## The same tokens

Neither the fix nor the kernels change the output: in every cell, every request of the three versions carries the same token hash. Both kernels are compared byte for byte with the ones they replace, NaN included, with deliberately broken controls that must make the comparison fail, and do. The fix's test fails when the condition is removed, and passes with it.

## Where the PR stands

PR #7599 has been open on TensorFold since 11 December 2026 and is waiting for the maintainer's review. Its receipt holds the logs of every request, the measured binaries by their hash and the scripts to redo everything.

Hardware and settings: one Intel Arc Pro B70, Qwen3.8-27B in GPTQ Int4 with the DFlash2 drafter, one stream, 132,096-token context, greedy decoding, 256 tokens per request, a fresh server per pass.


## Sources

- https://github.com/ashhart/TensorFold/pull/7599
- PR receipt: docs/receipts/xpu-qwen27-drafter-attention (README, summary.out, perf-receipt.json, runs/)

