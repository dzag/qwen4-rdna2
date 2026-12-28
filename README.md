# Qwen4 on Radeon RX 6900 XT

Build and run Qwen4-35B-A3B on one 16 GiB `gfx1030` card with the Strata HIP engine. This repository contains the build and model preparation scripts, two-shard Q8 patch, 256K–1M launchers and benchmarks. It **does not contain** the upstream source tree, compiled engine, HIP libraries, model weights, credentials or runtime logs.

See the [command-line guide](strata/README.md) for switching profiles, background startup, and [text and image requests with curl](strata/README.md#send-a-request).

Run `./strata/start.sh --list` for profile names. For example, `./strata/start.sh q8-1m` and `./strata/qwen4/q8-1m.sh` are equivalent.

| Launcher under `strata/qwen4/` | Target | Slots | KV per slot |
|---|---|---:|---|
| `q8-256k-parallel.sh` | Q8_0 | 4 by default, or `--parallel 2` / `3` | 262,144 tokens, Q4_0 |
| `q8-256k.sh` | Q8_0 | 1 | 262,144 tokens, INT8 |
| `q8-512k.sh` | Q8_0 | 1 | 524,288 tokens, INT8 |
| `q8-512k-turbo-v3.sh` | Q8_0 | 1 | 524,288 tokens, INT8 |
| `q8-1m.sh` | Q8_0 | 1 | 1,048,576 tokens, INT8 keys / Q4_0 values |
| `q6-256k.sh` | Q6_K | 1 | 262,144 tokens, INT8 |

Use `./strata/start.sh turbo-v3` for the [tuned 512K coding preset](strata/docs/qwen4-q8-transfer-tests.md#complete-answers-and-long-context). The regular `q8-512k` settings are unchanged.

The 512K and 1M profiles pin about 5.16 and 7.97 GiB of host KV respectively, keep two checkpoints and disable parking extra conversations. The model metadata declares 1M context. The fork warns above 256K because a separate RoPE field is absent. These presets do not change RoPE or guarantee recall at the limit.

The limit includes prompt, history, reasoning and response. The parallel preset keeps the **target weights at Q8_0**. The smaller KV cache saves RAM. A single request can use DFlash2. Per-slot drafting is disabled because the HIP queue failed with `HSA_STATUS_ERROR_INVALID_PACKET_FORMAT` during simultaneous generation on the test card. Large prompts are read mostly one at a time, even when decoding overlaps.

## Inspect without installing or loading a model

Use Linux, Bash and Python 3.11 or newer. Run all command blocks from the repository root unless indicated.

```sh
./strata/start.sh q8-1m --plan
python3 qwen70/test_presets.py
python3 qwen70/bench.py --self-test
```

## Build

The tested layout uses Linux x86-64, a working AMD GPU driver (`/dev/kfd` and render node access), Git, curl, Ninja, CMake 4.2, Clang/LLD 21, HIP development headers and device bitcode. The build does not modify the driver or install system libraries.

Set **absolute paths** before building or running. These are the defaults; adjust them for your machine:

```sh
export QWEN_SDK=/usr
export QWEN_HIP_LIB="$HOME/.local/share/strata/components/engine/0.1.94-linux-x86_64-hip-rx6000"
export QWEN_CONTROL="$HOME/.local/share/strata/components/control/0.1.96"
export QWEN_MODEL_DIR="$HOME/local-models/qwen4-q6"
```

- `QWEN_SDK` is a system or unpacked Ubuntu HIP 7 development prefix with `include/{hip,hipblas,hipblas-common,rocblas,hsa}` and `lib/llvm-21/lib/clang/21/amdgcn/bitcode`. The compiler paths are `/usr/bin/clang-21` and `/usr/bin/clang++-21`.
- `QWEN_HIP_LIB` is the Strata RX 6000 runtime directory containing `libamdhip64.so.7`, `libhipblas.so.3`, `librocblas.so.5`, their dependencies and tuning data. Use a compatible runtime for both build and launch.
- `QWEN_CONTROL` provides the control package's Python and calibrated 40 × 256 expert ranking for the initial `prepare.sh` step. It is not the upstream engine checkout.
- The CPU affinity preset assumes at least logical CPUs 0–7 are available. Adapt `STRATA_POOL_CORES` in `qwen70/serve.py` for other machines. The build is hardware-specific; rebuild on the target host.

```sh
./qwen70/bootstrap.sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r qwen70/source/terminal/requirements.txt
# Optional configuration check without compiling:
QWEN_CONFIGURE_ONLY=1 ./qwen70/build.sh
JOBS=4 ./qwen70/build.sh
```

Bootstrap fetches only the pinned Strata commit, applies `qwen70/split_q8.patch` and verifies the resulting splitter's SHA-256. It will not reset an existing checkout at another commit. For offline bootstrap, set `QWEN_SOURCE_URL` to a local Git repository containing the pinned commit. Build artifacts and the checkout are ignored by the parent Git repository.

## Prepare models

**Skip these steps for an existing, verified pack layout.** The source release is LM Studio Community Qwen4, not the AtomicChat RCO-Repair target. DFlash2 is a separate draft model. Check the upstream model terms before downloading. Allow roughly 175 GiB of free disk space during preparation of both targets, and about 50 GiB of system RAM for serving on the tested machine.

```sh
(
  cd qwen70
  python3 fetch.py q6 draft
  ./prepare.sh
  # For Q8_0, also run these steps:
  python3 fetch.py q8b q8a
  python3 verify_ple.py
  ./prepare-q8.sh
)
```

The downloader verifies each complete model file against its pinned SHA-256. `verify_ple.py` compares all bytes of the 21.76 GB Q8_0 per-layer embedding (PLE) table in the two releases before marking it shareable. **Keep the original Q6_K GGUF even when running Q8_0.** The Q8_0 trunk and expert matrices come from the two Q8_0 shards, not from the Q6_K weights. The preparers do not automatically delete input shards.

## Serve

Use one launcher at a time. The default is **loopback only**, port `8081`. Set `STRATA_API_KEY` in the environment; the scripts do not look up another installation's credentials. In Bash:

```sh
read -rsp 'Server API key: ' STRATA_API_KEY; echo
export STRATA_API_KEY
./strata/start.sh q8-256k-parallel
```

Use `--access lan` only on a trusted network: the API is plain HTTP. To change ports for both the launcher and management scripts, export `QWEN_PORT` in each terminal. Wait for startup, then check `http://127.0.0.1:8081/v1/models` with the configured bearer key. The Q8 ID is `qwen4-35b-a3b-q8-0-rdna2`; Q6 is `qwen4-35b-a3b-q6-k-rdna2`.

```sh
# In another terminal with the same key and port:
./strata/status.sh
./strata/logs.sh
./strata/stop.sh
```

The launcher runs in the foreground; Ctrl+C also stops it. The management scripts are scoped to this checkout. `/health` alone can be misleading after an engine exit. `status.sh` checks the child process and reports the actual slot count when the key is available. The engine may reduce the requested count if memory is constrained.

## Image input

The custom Qwen4 presets automatically enable image input when the matching BF16 projector is installed. Download it once with `python3 qwen70/fetch.py vision` (903 MB, pinned SHA-256), then restart your chosen preset. The same projector works with both Q6_K and Q8_0. `--vision` requires the projector and the CPU `strata-vision` executable in the Strata runtime directory. `--no-vision` explicitly starts text-only.

The CPU reader starts with the first image, uses seven threads, and unloads after 120 seconds without an image. The reader has a 768-token image budget. Larger pictures may be resized. This is image understanding, not image generation.

In the web UI, attach a picture and ask a question. For the OpenAI-compatible chat endpoint, send an `image_url` content part with a base64 data URI alongside a text part. The server runs offline and will not fetch web URLs. Clients must allow image input for this model. Check `./strata/status.sh` or run `python3 qwen70/vision_check.py` with `STRATA_API_KEY` exported to verify two PNGs end to end.

## Validation and reference measurements

See [Q8 speed tests and isolated build instructions](strata/docs/qwen4-q8-turbo-tests.md) for five experimental changes to the 512K preset. None is enabled by default. The [follow-up benchmark](strata/docs/qwen4-q8-transfer-tests.md) compares PCIe scheduling, drafting and edit formats on the same card.

With an otherwise idle parallel server and the same API key:

```sh
python3 qwen70/parallel_check.py --port "${QWEN_PORT:-8081}"
```

The check requires simultaneous output from all configured slots and a different answer marker for each client. `--long` uses independent near-256K inventories; `--followup` reuses their prefixes. Cold ingestion can take several minutes and may serialize, so a successful retrieval does not necessarily mean overlapping output. For the single-slot presets, use `./qwen70/validate.sh 8081 my-run` with a new label. For GPU kernel tests, see `qwen70/test_gpu.sh`; stop inference first.

Reference measurements at 256K from the original build on an RX 6900 XT, Ryzen 7 5800X guest and 49.7 GiB RAM, greedy decoding with thinking off:

- Four simultaneous Q8 short requests, 512 generated tokens each: **74.54 tokens/s combined**, **83.43** on repeat, including client wait. All four streams overlapped. This did not fill four 256K windows.
- One slot, 13 fresh coding prompts: **90.25 tokens/s Q8**, **89.73 Q6** (pooled engine decode). Four follow-ups on cached 258K–260K histories: **79.78 Q8**, **98.51 Q6**. Ingestion of the initial long prompt is excluded. The Q6 short run overlapped other disk activity.

These are measurements, not guaranteed rates or accuracy scores. The benchmark does not execute generated code.

## Upstream sources

- [Strata RDNA2 fork, `ae1efb162`](https://github.com/unixyo/Strata/tree/ae1efb1629aeaaace905b3eb56e86ce36c975434). The patch derives the multi-shard splitter from its `qwen4_split_gguf.py`. [MIT notice](licenses/Strata-MIT.txt).
- [RDNA2 recipe, `5798068`](https://github.com/unixyo/strata-rdna2-gfx1030-recipe/blob/57980687ee7d4e083ae38f31b763bfeab27dc36c/config/engine.qwen4-384k-q6k.example.json). `qwen70/gfx1030.json` is the original example; `serve.py` replaces its paths, context and runtime settings. [MIT notice](licenses/RDNA2-recipe-MIT.txt).
- [Qwen4 GGUF weights](https://huggingface.co/lmstudio-community/Qwen4-35B-A3B-GGUF/tree/bfb8d610311d828f233e15a756c7e99210ec1bf2) and [RadixArk DFlash2 files distributed by AtomicChat](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GSQ-RCO-GGUF/tree/04808b9a4fb979cf9c23417b72b8725854fadd4b/dflash2). Model licenses are separate from the upstream code notices.
