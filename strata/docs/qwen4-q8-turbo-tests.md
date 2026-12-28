# Qwen4 Q8 speed tests on one RX 6900 XT

**Decision:** Keep the production Q8 512K preset unchanged. None of the five changes demonstrated a repeatable end-to-end speedup.

One RX 6900 XT (16 GiB), Ryzen 7 5800X VM with 14 vCPUs, 49.7 GiB host memory. The tests kept Q8_0 target weights, INT8 KV, 16,384 GPU-resident KV cells, a single 524,288-token slot, DFlash2 depth 6 with confidence 0.25, seven CPU workers and CPU vision. All servers had 3,573 VRAM expert slots. No expert skipping or lower-precision target was tested. The largest history was approximately 66K tokens, **not** a full 512K window.

See the [extended PCIe, drafting and editing benchmarks](qwen4-q8-transfer-tests.md) for the follow-up tests.

## Complete coding answers

The best short-run candidate went first in a fresh server, followed by a fresh control. Both saw the same 13 coding questions with a 4,096-token limit per answer, greedy decoding and thinking off. Each also read a new 65,536-token target inventory, then answered two coding follow-ups with up to 384 new tokens each. The follow-up rate excludes the cold inventory read.

| Variant | Output tokens | Decode tok/s | Client tok/s | 65K cached tok/s | Drafts accepted |
|---|---:|---:|---:|---:|---:|
| Draft prefix | 19,189 | 89.14 | 85.75 | 83.79 | 65.9% |
| Baseline | 21,252 | 88.92 | 85.85 | 79.16 | 67.1% |

The prefix cut mean window time from 39.11 to 38.29 ms, but output also fell from 3.48 to 3.41 tokens/window. It won 9/13 prompt rates, with a median paired change of +1.02%. The pooled change was only **+0.25% decode and −0.12% client**. The +5.85% result at 65K came from just two 384-token turns per variant. One pair of runs with different completions is not enough to claim that gain. The final control logged a 491 ms driver pause between requests during the subsequent vision check, not during coding.

## Screening all five changes

Rates below are **tokens per second**. Each row used its own server and two warm-ups. Coding used all 13 questions capped at 192 output tokens each (2,496 tokens per row), with zero prompt reuse. The 24K column measures two cached coding turns after the inventory read. Chinese and thinking each measure only one short request. Their speeds are diagnostics, not language or reasoning benchmarks.

| Variant, in run order | Coding decode | Coding incl. prompt | 24K cached | Chinese | Thinking |
|---|---:|---:|---:|---:|---:|
| Baseline A | 80.13 | 64.81 | 85.78 | 65.47 | 61.96 |
| Fused Q8 (mode 8) | 77.96 | 63.05 | 82.45 | 66.49 | 57.81 |
| Rejected rows weighted 25% | 79.49 | 64.48 | 87.29 | 71.19 | 66.85 |
| 98,304-row draft prefix | **81.46** | **65.52** | **89.05** | 59.67 | 63.39 |
| Custom Wave32 experts | 78.29 | 63.51 | 85.15 | 67.62 | 57.74 |
| Dynamic CPU/PCIe balancing | 78.68 | 63.47 | 86.33 | 67.19 | 57.66 |
| Rejected rows weighted 0% | 79.00 | 64.16 | 81.36 | 60.07 | 61.58 |
| Baseline B | 78.57 | 63.70 | 80.42 | 64.48 | 58.23 |

The short coding baseline pooled to **79.34 tok/s**. The prefix won 8/13 prompts against the mean control time per prompt. It improved pooled coding speed by 2.7% but lost 8.2% on the Chinese probe. The two control runs themselves differed by 1.56 tok/s. These are single screens of each candidate, not significant differences established by repeated experiments. A separate CMake configure check overlapped part of the fused run. One 527 ms driver pause occurred between requests after prefix timing, when vision loaded. Timings were not adjusted.

### What changed and what did not

- **GPU kernels.** In the synthetic 10-expert, one-token microbenchmark, the baseline took 70.2 µs per call, fused 68.3 µs and Wave32 74.3 µs. Both candidates matched baseline activations and down projections bit-for-bit in the tested cases. Neither improved pooled coding throughput. Synthetic parity does not imply identical end-to-end answers: expert placement and CPU/GPU rounding vary. Even the baseline repeats gave different output digests.
- **Cache placement.** Across all short coding routes, 83.67% and 83.87% hit VRAM in the two controls, versus 83.53% at quarter weight and 83.65% at zero. Weighting speculative misses less did not make more useful experts resident. Rejected-route totals matched the draft rejection counts × 40 layers × 8 experts. The denominator includes PCIe routes, unlike the engine's displayed hit ratio.
- **Balancing.** Logs confirmed the dynamic model sampled both CPU and GPU work. It moved 8.77% of all short coding routes over PCIe, versus 8.30% and 8.16% for the controls. The automatic baseline split was already competitive.
- **Where time went.** A separate profiled run with the original executable averaged 46.55 ms per short coding decode window: 43.48 ms verifying and 2.95 ms drafting. GPU stage reports averaged 19.44 ms in the combined flag-B wait and PCIe staging region. This is not all idle time. The profiler changes execution and reported more GPU windows than decode windows, so do not add GPU-stage times to host times. The next test should split the flag wait from the actual copy before attempting to overlap transfers and resident expert computation.

Every screen and confirmation passed the table lookup, numeric trace, JSON, reasoning-output, Chinese-script, inventory retrieval and two color-grid image checks. All 26 complete answers terminated normally and passed a text sanity check. Generated programs were not executed; these checks do not establish code correctness or general language quality. Tests did not include tool calls, full-window recall or simultaneous agents.

Decode rates use total generated tokens divided by summed engine decode time. Client rates use summed request wall time, including prompt processing, excluding startup. The earlier 90.25 tok/s result used a 256K preset and complete answers; it is not the baseline for the 192-token screen.

## Reproduce on this machine

The normal server is unchanged. The [experiment patch](../../qwen70/turbo-rdna2.patch) applies to Strata `ae1efb1629aeaaace905b3eb56e86ce36c975434`. Start with the pinned source checkout, prepared Q8 model and vision projector. Use the [same HIP SDK and runtime as the main build](../../README.md#build). The [lab build](../../qwen70/build-turbo.sh) creates a fresh `qwen70/build-turbo/` and refuses to overwrite it. Run commands from the project root. **Use a free GPU.** Stop the regular service yourself before GPU testing, and start it again afterward. The test harness does neither.

```bash
./qwen70/build-turbo.sh
python3 qwen70/turbo_bench.py qwen70/trials/q8-screen \
  base fused quarter prefix wave balance zero base \
  --context 512k --tokens 192 --history 24576 --images
```

The [runner](../../qwen70/turbo_bench.py) checks the Q8 expert kernels first. It uses a fresh localhost-only server on port 18081 with a random key for each variant. It reuses the unmodified 31.88 GiB expert weights in a Linux memory file between servers, not their VRAM caches or conversations. Select `--private-arena` to reload the weights for every launch. Select `--gpu` if the RX 6900 XT is not at `/sys/class/drm/card1/device`. Use a new output directory per run.

For the complete-answer comparison, run the following with a new results directory and the same idle GPU:

```bash
python3 qwen70/turbo_bench.py qwen70/trials/q8-confirm prefix base \\
  --context 512k --tokens 4096 --history 65536 --images
```

Each trial writes `rows.json` (per-request counts and timing), `results.json` (pooled speed and checks), local config and logs. Do not publish the raw logs. Compare pooled throughput, not the fastest request. A failed check or missing dispatch marker disqualifies the trial. Use the separate `profile` variant for diagnostics only, never to rank speeds.

## Implementation notes

- `fused` selects mode 8 in the existing expert kernel. Small strided groups may use the default path.
- `wave` uses a gfx1030-only Q8_0 kernel for 2,048 × 512 experts. It fuses gate/up, SwiGLU and activation quantization, then computes two down-projection rows per wave. It does not replace the target weights. The GPU parity test compares groups of size 0–8 and permuted destinations on strided and full grids.
- `quarter` and `zero` correct usage counts for future cache decisions after the verifier chooses its accepted prefix. They never skip a routed expert or undo work already in flight.
- `prefix` reads the first 98,304 rows of the native output head in place for DFlash2. The target still scores all 248,320 tokens. The drafter reads a 204 MiB slice instead of 515.3 MiB; this does not release 311 MiB of VRAM. There is no automatic language fallback.
- `balance` enables Strata's existing per-layer cost model. The baseline already adjusts the overall CPU/PCIe split during startup. The patch logs measured sample counts so a silent fallback is detectable.
