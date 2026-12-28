# Strata command-line guide

Run these commands in Bash from the repository root, after [building the engine and preparing the models](../README.md#build).

## Check the server first

```bash
./strata/start.sh --list
./strata/status.sh
./strata/start.sh q8-512k --plan
```

These commands do not change the running model. **If the server is already running, skip to [Send a request](#send-a-request).** Before starting the server, [set the API key](../README.md#serve). This checkout does not read another installation's key or manage its server.

## Start or switch Qwen4

Run **one** profile at a time. To switch, check for active work first. Stop the current server with Ctrl+C in its terminal or run `./strata/stop.sh` from this checkout. Stopping interrupts requests and clears the in-memory prompt cache.

| Command | Context per request | Slots | KV cache |
|---|---:|---:|---|
| `./strata/start.sh q8-512k` | 524,288 | 1 | INT8 |
| `./strata/start.sh q8-512k-turbo-v3` | 524,288 | 1 | INT8 |
| `./strata/start.sh q8-1m` | 1,048,576 | 1 | INT8 keys, 4-bit values |
| `./strata/start.sh q8-256k` | 262,144 | 1 | INT8 |
| `./strata/start.sh q8-256k-parallel` | 262,144 | 4 | Q4_0 |
| `./strata/start.sh q6-256k` | 262,144 | 1 | INT8 |

`512k` and `1m` are shortcuts for the Q8 profiles. The limit includes input, history, reasoning and reply. Parallel agents share throughput. Q4_0 in the table describes the **cache**, not the Q8 model weights.

**Turbo V3** is an optional 512K coding preset. Preview it with `./strata/start.sh turbo-v3 --plan`, then start it with `./strata/start.sh turbo-v3` after stopping the previous server. It uses the same engine, model ID and automatic vision support. No rebuild is required. Check for `Preset: q8-512k-turbo-v3` in `./strata/status.sh`. To switch back, stop it and start `q8-512k`. See the [settings and benchmark](docs/qwen4-q8-transfer-tests.md#complete-answers-and-long-context).

For example, to require image input and listen on this machine only:

```bash
./strata/start.sh q8-512k --access local --vision
```

The launcher stays in the foreground. Wait for startup, then use a second terminal in the same directory. Run `./strata/status.sh` to confirm the live context, image support and actual slot count.

| Task | Command or option |
|---|---|
| Preview two 256K slots | `./strata/start.sh q8-256k-parallel --parallel 2 --plan` |
| Start two or three agents | Remove `--plan` above. Use `--parallel 2` or `--parallel 3`. |
| List Qwen4 options | `./strata/start.sh q8-512k --help` |
| Enable or disable images | `--vision` requires the projector. `--no-vision` starts text-only. By default the launcher detects the projector. |
| Follow the engine log | `./strata/logs.sh`. Ctrl+C here stops only the log viewer. |
| Stop Qwen4 | `./strata/stop.sh` |
| Use another port | Set `export QWEN_PORT=18081` in each terminal before launching or using the helpers. |

This checkout defaults to **loopback** on port 8081. Use `--access lan` only on a trusted network: the API uses plain HTTP. The local web UI is at [http://127.0.0.1:8081/](http://127.0.0.1:8081/) on the default port.

### Run in the background

Use this **instead of** a foreground start. The startup log is separate from the engine log.

```bash
(
  umask 077
  mkdir -p qwen70/run
  nohup ./strata/start.sh q8-512k --access local \
    >>qwen70/run/launcher.log 2>&1 </dev/null &
)
```

Check `./strata/status.sh` and `tail -n 20 qwen70/run/launcher.log`. Do not start a second copy while the first is loading.

## Send a request

Use Bash, `curl`, and `jq`. Run the setup below once per client terminal. The examples query the live model ID, so they work with Q6 and Q8. Repeat the setup after switching models or ports. Keep shell tracing off and never paste an API key into a command or a log.

```bash
set +x
if [[ -z ${STRATA_API_KEY:-} ]]; then
  read -rsp 'Server API key: ' STRATA_API_KEY; echo
fi
export STRATA_API_KEY
BASE_URL="http://127.0.0.1:${QWEN_PORT:-8081}"
api() {
  local path=$1
  shift
  curl -fsS -H @<(printf 'Authorization: Bearer %s\n' "$STRATA_API_KEY") \
    "$BASE_URL$path" "$@"
}
MODEL=$(api /v1/models | jq -er '.data[0].id')
printf 'Model: %s\n' "$MODEL"
api /slots | jq 'map({id, n_ctx, is_processing})'
```

### Ask a text question

```bash
jq -n --arg model "$MODEL" '{
  model: $model,
  messages: [{role: "user", content: "What is 17 + 25? Reply with the number only."}],
  reasoning_effort: "none", chat_template_kwargs: {enable_thinking: false},
  max_tokens: 128, temperature: 0
}' | api /v1/chat/completions -H 'Content-Type: application/json' --data-binary @- \
   | jq -r '.choices[0].message.content'
```

Expect `42`. To use default thinking instead, remove the line containing `reasoning_effort` and `chat_template_kwargs`. Increase `max_tokens` to allow room for reasoning.

### Read a screenshot

Check `./strata/status.sh` for `Image input: enabled`. If needed, run `python3 qwen70/fetch.py vision` once (about 903 MB) and restart the profile. The CPU reader starts on the first image. The server does not fetch remote image URLs.

Replace `./screenshot.png` with a local PNG. For JPEG, change `image/png` to `image/jpeg`. This sends the image through standard input, not as a large command-line argument.

```bash
image=./screenshot.png
base64 -w0 < "$image" | jq -Rs --arg model "$MODEL" '{
  model: $model,
  messages: [{role: "user", content: [
    {type: "image_url", image_url: {url: ("data:image/png;base64," + .)}},
    {type: "text", text: "Transcribe the visible text. Return only the text."}
  ]}],
  reasoning_effort: "none", chat_template_kwargs: {enable_thinking: false},
  max_tokens: 512, temperature: 0
}' | api /v1/chat/completions -H 'Content-Type: application/json' --data-binary @- \
   | jq -r '.choices[0].message.content'
```

## Run checks

Use an otherwise idle server and the same exported key. These commands assume port 8081. Long tests can take minutes.

| Command | Use it for |
|---|---|
| `python3 qwen70/vision_check.py --port 8081` | Check two generated PNGs without supplying a file. |
| `python3 qwen70/bench.py --mode sanity --port 8081 --log qwen70/run/8081/engine.log` | Check three answers on a single slot. |
| `./qwen70/validate.sh 8081 my-test` | Benchmark single-slot coding. Choose a new label each time. Saves visible replies under `qwen70/validation/`. |
| `python3 qwen70/parallel_check.py --port 8081` | Check that all configured parallel slots stream simultaneously. |
| `python3 qwen70/context_check.py --port 8081 --target 32768` | Check retrieval at about 32K input tokens, not the full capacity. |

When finished with the client shell, run `unset STRATA_API_KEY MODEL BASE_URL; unset -f api`.

## Troubleshooting

- **Port in use:** check `./strata/status.sh`. A different port does not free GPU memory. Stop the previous model before switching.
- **401 Unauthorized:** use the same key as the running server. An explicit `STRATA_API_KEY` overrides other defaults.
- **No image input:** check `api /v1/models | jq '.data[0].architecture.input_modalities'`. It should include `"image"`. If it does, check that your client supports attachments.
- **Fewer slots than requested:** check available memory with `free -h`. The engine can reduce the slot count. Only Q8 at 256K accepts multiple slots.
