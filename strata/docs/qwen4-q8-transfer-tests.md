# Qwen4 Q8 on RX 6900 XT: expert transfer experiments

**Keep the normal preset as the default.** The best passing combination reached **93.63 decode tok/s** versus 89.46 with the original settings, a 4.7% gain on complete coding answers. It improved 12 of 13 prompt rates. This was one full comparison, not a guaranteed improvement. The new GPU kernels did not win. The production engine and launcher were not replaced.

The experiment logged **446 requests and 130,912 generated tokens** across 20 server launches, including warm-ups, probes and validation. It used one agent. The largest occupied context was about 259K tokens, not 512K. See [the previous experiments](qwen4-q8-turbo-tests.md) for the earlier draft-vocabulary and kernel trials.

## What actually saved time

I asked for the same edit two ways: change one value in a 32-line file, then either return the entire file or just the changed line. For the one-line version, the client already knew the location and applied a literal replacement. I checked the patched file for exact equality. For the whole file, I compared after trimming outer whitespace. The benchmark never ran generated code.

Across 16 screening runs, **both formats passed all 16 checks**. Median client time fell from **3.816 s to 1.066 s**, a 72% reduction. The model returned 383 tokens versus 11. The one-line version actually had a lower token rate on most runs. This is a reduction in work, not an engine speedup. It does not establish a gain for arbitrary multi-file edits.

## Complete answers and long context

The best combination (`p40+short+wide`) sets `--pcie-frac 0.40 --spec 5 --draft-conf 0.33 --lookup-max-t 12` and `STRATA_DF2_LOOKUP_SKIP=6`, retaining `--lookup-chain 2`. These options already exist in the pinned engine. The optional [Turbo V3 preset](../README.md#start-or-switch-qwen4) uses these settings with the regular build. No special copy kernel was active.

| Run order | Output tokens | Decode tok/s | Client tok/s | Accepted | 259K cached tok/s |
|---|---:|---:|---:|---:|---:|
| 40% PCIe only | 19,393 | 89.47 | 86.17 | 66.2% | **77.61** |
| Baseline | 21,088 | 89.46 | 86.36 | 67.5% | 73.96 |
| 40% + short + wide | 21,886 | **93.63** | **90.66** | **74.2%** | 76.56 |

Each run completed all 13 coding answers within a 4,096-token budget per answer. Client rates include prompt processing and request overhead, not model startup. Rates pool generated tokens over total measured time. Completions differed between runs. The combination reduced the mean decode window from 39.41 to 35.11 ms; despite yielding fewer tokens per window (3.29 vs 3.53), this improved client throughput by 5.0%. Median paired prompt gain was 4.96%. Two answers exceeded 100 tok/s, not the average.

Each configuration read 258,674 fresh inventory tokens and returned the correct marker in 108.55–108.59 s. The cached column covers just two 384-token coding turns using the preceding history, not the uncached read. These three finalists passed all checks, including tool requests, arithmetic, JSON, images and retrieval. The 40%-only variant had missed one arithmetic check in screening. No generated program was executed.

A separate end-to-end workflow result: 16 short screens × two edit formats showed that requesting only the change was much faster than copying the file, even on the fastest rewrite configuration.

## Screening matrix

Each row loaded a fresh server with a private GPU cache and the same pinned expert weights. Each saw the same ordered prompts after warmup: eight coding questions capped at 256 tokens each, two prose prompts, one thinking-on prompt, a Chinese explanation, the file rewrite and the one-line edit. Rates are pooled **decode tokens/s** within each category. The thinking probe includes reasoning, not necessarily a complete visible answer. The rewrite copies mostly unchanged text from the prompt. Do not average it with original code generation.

| Configuration | Code | Prose | Thinking | Chinese | Rewrite | Failed checks |
|---|---:|---:|---:|---:|---:|---|
| Baseline A | 79.38 | 62.94 | 80.03 | 59.52 | 144.42 | – |
| Baseline B | 81.88 | 62.91 | 69.57 | 62.85 | 137.67 | – |
| Baseline C | 81.03 | 63.78 | 75.23 | 60.15 | 130.41 | – |
| Striped copy, 48 blocks | 80.47 | 61.06 | 74.16 | 60.43 | 140.65 | trace |
| Carry across layers | 77.80 | 62.16 | 72.91 | 57.97 | 137.23 | – |
| Smoothed carry | 79.73 | 56.75 | 70.95 | 59.76 | 142.17 | – |
| 40% PCIe A | 82.17 | 63.71 | 86.75 | 61.01 | 144.53 | – |
| 65% PCIe | 79.12 | 63.69 | 74.10 | 57.13 | 140.60 | – |
| Short draft | 83.04 | 65.52 | 79.83 | 57.30 | 133.78 | trace |
| Defer draft on match | 81.55 | 63.12 | 81.92 | 60.24 | 141.64 | – |
| Overlap | 72.56 | 57.45 | 69.19 | 54.98 | 119.24 | trace |
| Overlap + stripes | 74.43 | 59.29 | 73.08 | 54.28 | 124.27 | – |
| Wide lookup | 80.07 | 60.93 | 84.77 | 62.44 | 151.20 | – |
| 40% + short + wide | 82.86 | 66.83 | 82.10 | 64.09 | 159.32 | – |
| 40% + wide | 79.73 | 64.95 | 81.71 | 58.27 | 159.58 | – |
| 40% PCIe B | 82.89 | 62.41 | 78.99 | 64.52 | 141.54 | trace |

Controls A, B and C ran in positions 1, 6 and 13, respectively. They pooled to **80.75 tok/s** on code. The 40% setting was the strongest simple candidate that passed its first screen. Its repeat missed the arithmetic check. The combined 40% + short + wide candidate led the passing configurations on short coding and prose. These are exploratory comparisons: the suite selects candidates as well as measuring them. A rate inside the control range is weak evidence.

`trace` means a numeric Python-loop question did not meet the expected-answer check, not a system trace failure. The other checks cover a lookup, JSON, a tool name and argument without executing the tool, gross text corruption, exact edits and, on selected runs, two image grids. Checks do not establish general correctness or a causal link between a setting and a wrong answer. GPU-versus-CPU rounding and placement vary even with greedy decoding.

## What the profiler showed

The old `waitB` bucket included the copy itself. A new device timestamp immediately after the flag wait measured **0.29 ms waiting and 18.11 ms staging** (copy and pointer updates) per reported GPU window on the eight coding prompts. Staging was 40.0% of 45.25 ms, versus 27.5% on prose. These are diagnostics from a separate profiled run. GPU window counts can include more work than the decode loop reports. Do not add these numbers to host timings or treat the whole interval as removable.

I checked all 3,342,336 bytes per Q8 expert in both scratch and mixed cache/scratch destinations, including inactive slots and rebased pointers. Nine counts (0–16, including 0 and 16) × two destination modes × six kernel settings gave **108 passing cases**. Each nonzero time below is the median of seven batches of 24 copies in the mixed mode, excluding the pointer upload. The selection criterion was the sum of the 1-, 2- and 4-expert medians, not a whole-model forecast.

| Copy kernel | One expert, µs | Two, µs | Four, µs | Sum, µs |
|---|---:|---:|---:|---:|
| Original | 174.23 | 333.61 | 581.85 | 1089.69 |
| 16 blocks | 123.33 | 296.15 | 636.73 | 1056.21 |
| 48 blocks | 169.50 | 297.47 | 546.13 | 1013.10 |
| 96 blocks | 159.99 | 323.61 | 633.31 | 1116.91 |
| 204 blocks | 151.56 | 308.74 | 642.03 | 1102.33 |
| 384 blocks | 168.37 | 316.95 | 586.61 | 1071.93 |

The winning 48-block grid reduced that sum by 7.0%. Its coding throughput did not beat the best control. The alternate stream path issued the fetch alongside resident expert work and joined before pointer updates. It was active for widths 1–8. It **slowed** coding to 72.56 tok/s, or 74.43 with stripes. The data do not distinguish event overhead from contention or serialization inside HIP.

## Experiment definitions

- `stripe`: read the same stripe from successive experts, issue four independent reads per inner loop and avoid per-vector division. Only enabled for the exact Q8 expert byte size.
- `overlap`: a separate HIP stream and explicit event dependencies. The path requires a single gfx1030 GPU, Q8_0 2048×512 experts, one group, a host plan, kernel staging and no profiling, split, batch, peer or independent shared-expert stream.
- `carry`: carry the fractional part of the CPU/GPU split to later layers instead of rounding down every layer. `smooth` caps the ratio at 47.5% and limits bursts using a moving average. All selected experts still run.
- `p40` and `p65`: set `--pcie-frac 0.40` or `0.65` instead of the automatic initial calibration. This is a requested fraction of **distinct missing experts** per layer, not the share of all routes or bytes. The two p40 screens routed ~5.3% of all coding entries over PCIe versus ~8% on automatic.
- `short`: change DFlash2 from depth 6 / confidence 0.25 to 5 / 0.33. `skip`: allow a strong 6-token suffix match to defer the draft. `wide`: also allow lookup windows up to 12 tokens. The Q8 target still verifies predictions. Actual deferred rounds were not counted separately.
- `base`: the same isolated executable, experimental options off. `profile`: baseline with split GPU timing. No prior Q8 Turbo patch was applied.

## Reproduce

Use the pinned `ae1efb162` source, the normal Q8 pack and BF16 vision projector, and the [HIP build prerequisites](../../README.md#build). Run in Bash from the project root. Stop other GPU inference first. These tools do not stop or restart the regular service. The [build helper](../../qwen70/build-turbo.sh) creates a new `qwen70/build-transfer` tree and applies [only the transfer patch](../../qwen70/transfer-rdna2.patch). It never replaces the installed or live engine.

```bash
./qwen70/build-turbo.sh --transfer
python3 qwen70/transfer_bench.py qwen70/trials/new-screen --blocks 48 --images
python3 qwen70/transfer_bench.py qwen70/trials/new-combos \
  p40+short+wide p40+wide p40 --blocks 48 --images
python3 qwen70/transfer_bench.py qwen70/trials/new-long \
  p40 base p40+short+wide --blocks 48 --full --history 258700
```

The [runner](../../qwen70/transfer_bench.py) uses loopback, a new random key per server and a Linux memory file for the 31.88 GiB shared expert arena. The target was one 16 GiB RX 6900 XT, 14-vCPU Ryzen 7 5800X VM with 49.7 GiB RAM, one 524,288-token slot, INT8 KV (16,384 GPU-resident cells), Q8_0 model, CPU vision and temperature zero. Thinking was disabled on timed prompts except the reasoning probe. Every run used a unique local output directory. Commands above enable image checks for every candidate; the original screen enabled them on controls, overlap and wide lookup, and on all later trials. Exit status is nonzero on a failed check. Inspect each `summary.json` and `rows.json` before ranking results.

### Validation and limits

All 15 selected CPU/GPU tests and the separate synthetic Q8 expert parity test passed. The outer runner timed out after 11 CTests; the remaining four were run again with a longer limit. All 20 runs passed the tool-call, lookup and JSON checks; the numeric trace failed on four short screening runs. All 11 runs with vision tests passed both images. One-second sampling during server trials recorded a peak 71 °C edge temperature, 90 °C junction temperature, 279 W board reading, at least 6,081 MiB available RAM and no observed drop in free swap during the timed experiment. After the test servers exited, the separate reload of the production engine used about 1.6 GiB of swap on the host. Three pauses reported by the driver occurred between requests. I did not subtract them.

These results measure one host and prompt set. The ordinary baseline varied from 79.38 to 81.88 tok/s on capped coding responses. The 93.63 tok/s result is on complete answers and must be compared with **89.46**, not the capped baseline. The 159.58 tok/s screen is a nearly verbatim copy, not general generation speed.