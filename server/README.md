# server: HTTP front end for asm-llm

A static Go binary (standard library only) that runs `asm-llm --worker` as a
supervised child process and serves an OpenAI-compatible API. Either engine
works: the AArch64 port or the original x86-64 build; both speak the same
worker protocol, specified in [aarch64/DESIGN.md](../aarch64/DESIGN.md),
"Worker mode", and the server passes both the same flags (`-m`, `-c`, `-t`,
`--worker`).

```bash
make server                     # build/server/server, build/server/server-linux-{arm64,amd64}
make test-server                # go vet, unit tests, integration test with the A64 engine
make test-server-x86            # the same with the x86 engine (x86-64 host)
build/server/server -engine build/a64/asm-llm -model models/qwen3-0.6b-q8_0.asmbin -threads 8
build/server/server -engine build/asm-llm -model models/qwen3-0.6b-q8_0.asmbin -threads 8   # x86-64
```

The engine of the other architecture can run under qemu for testing:
`-engine-run "qemu-aarch64 -cpu max"` (or `"qemu-x86_64 -cpu max"`).

## API

| endpoint | |
|---|---|
| `POST /v1/chat/completions` | OpenAI chat completions, `stream` false or true (SSE `data:` chunks, then `data: [DONE]`) |
| `GET /v1/models` | the one model, id `MODEL_NAME` |
| `GET /healthz` | liveness: 200 while the process runs |
| `GET /readyz` | readiness: 200 when the engine has loaded the model and is not shutting down, else 503 |
| `GET /metrics` | Prometheus text format |

Request fields used: `model` (empty or `MODEL_NAME`, otherwise 404),
`messages` (roles `system`, `developer` = system, `user`, `assistant`;
content as a string or an array of `text` parts; the last message must be
`user`), `max_tokens` / `max_completion_tokens` (1..8192, default
`DEFAULT_MAX_TOKENS`), `temperature` (0..2, default 0 = greedy, as the CLI),
`top_p` ((0, 1], default 0.95, as the CLI), `seed` (default: random),
`stream`, `stream_options.include_usage`. Rejected with 400: `n` other than
1, `stop`, `tools`, `logprobs: true`. Other fields are ignored. Errors use the
OpenAI shape `{"error": {"message", "type", "param", "code"}}`.

`finish_reason` is `stop` at an end-of-sequence token and `length` at
`max_tokens` or when the context (`CTX_LEN`) is full. `usage` reports the
engine's prompt and generated token counts.

### Thinking

Off by default, as in the CLI: the prompt ends with an empty
`<think>\n\n</think>\n\n` block and the model answers directly. `"think":
true` or `"chat_template_kwargs": {"enable_thinking": true}` leaves it out;
the model then writes its reasoning as `<think>...</think>` at the start of
`content` (it is not split into a separate field). In earlier assistant
messages everything up to the last `</think>` is dropped, as in the Qwen3
template.

### Prompt construction

The front end builds the Qwen3 chat template itself and sends the engine
special tokens and role names as token ids and message contents as text,
which the engine encodes with its built-in BPE (the encoder the CLI uses).
For a single user message this gives exactly the tokens of
`asm-llm -p TEXT` (tested). The API is stateless: every request carries the
whole conversation and starts from an empty KV cache; there is no prefix
reuse between requests.

With an `.asmbin` v3 model (Qwen3.5) the same layout is built from the token
ids the engine reports when it starts (its READY frame), the role name
"system" is sent as text, and with thinking enabled the prompt ends in
`<think>\n`. A single user message gives the tokens of `asm-llm -p TEXT`,
with and without thinking (`make test-q35-server`, on a synthetic model).
The rendering of system messages and earlier assistant turns for Qwen3.5 was
not compared with the Hugging Face chat template.

## Concurrency, timeouts, cancellation

The engine runs one request at a time. Further requests wait in a FIFO queue
of `QUEUE_SIZE`; when it is full the server answers 503 with `Retry-After`.
`REQUEST_TIMEOUT` covers queueing and generation (504, or an error event in
a stream). When the client disconnects or the timeout fires, the server sends
the worker a CANCEL frame; the worker checks for it before every prefill
token and after every generated token, stops, and answers with its final
frame. If it does not answer within `ENGINE_CANCEL_TIMEOUT` it is killed and
restarted.

The worker is restarted with exponential backoff (0.5 s up to 30 s) whenever
it exits; `/readyz` fails while it is down and requests get 503. On SIGTERM or
SIGINT the server fails readiness, stops accepting connections, lets running
requests finish for `SHUTDOWN_TIMEOUT`, then cancels them, then stops the
worker (EOF on its stdin, then SIGTERM, then SIGKILL). As PID 1 it also reaps
orphaned processes.

## Configuration

Every flag has an environment variable; the flag wins.

| flag | env | default | |
|---|---|---|---|
| `-listen` | `LISTEN` | `:8080` | listen address |
| `-engine` | `ENGINE_PATH` | `/asm-llm` | engine binary |
| `-engine-run` | `ENGINE_RUN` | empty | runner prefix (e.g. qemu) |
| `-model` | `MODEL_PATH` | `/model/model.asmbin` | model file |
| `-model-name` | `MODEL_NAME` | `qwen3-0.6b` | model id in the API (`/v1/models`, the `model` field); set it when serving another model, e.g. `MODEL_NAME=qwen3-4b` |
| `-threads` | `THREADS` | 0 | engine `-t`, 0..64; 0 = automatic (usable CPUs - 1, at most 32), see below (always passed to the engine as `-t`) |
| `-ctx` | `CTX_LEN` | 2048 | engine `-c` (capped by the model's max sequence length) |
| `-queue` | `QUEUE_SIZE` | 4 | waiting requests |
| `-request-timeout` | `REQUEST_TIMEOUT` | 5m | per request, including the queue |
| `-shutdown-timeout` | `SHUTDOWN_TIMEOUT` | 25s | drain time on SIGTERM |
| `-startup-timeout` | `ENGINE_STARTUP_TIMEOUT` | 2m | model load |
| `-cancel-timeout` | `ENGINE_CANCEL_TIMEOUT` | 10s | cancel acknowledgement |
| `-max-body` | `MAX_BODY_BYTES` | 1048576 | request body limit (413) |
| `-max-messages` | `MAX_MESSAGES` | 256 | messages per request |
| `-default-max-tokens` | `DEFAULT_MAX_TOKENS` | 512 | |
| `-default-temperature` | `DEFAULT_TEMPERATURE` | 0 | |
| `-default-top-p` | `DEFAULT_TOP_P` | 0.95 | |
| `-retry-after` | `RETRY_AFTER` | 1 | seconds, on 503 |
| `-log-format` | `LOG_FORMAT` | `text` | `text` or `json` (stderr) |
| `-healthcheck` | | | probe `/readyz` on the listen port, exit 0 or 1 |

### Thread count

With `THREADS=0` the server passes `-t min(32, max(1, U - 1))`, U =
min(CPUs in its affinity mask (`runtime.NumCPU`), cgroup CPU quota): the
rule both engines apply themselves without `-t` (upstream's automatic
count, leaving one CPU free, with this fork's quota cap on U). The quota is read
from the process's own cgroup as listed in `/proc/self/cgroup`, and from its
parent cgroups: cgroup v2 `cpu.max` (`max <period>` = no limit, `<quota>
<period>` -> ceil(quota / period)), cgroup v1 `cpu.cfs_quota_us` and
`cpu.cfs_period_us` (-1 = no limit); the smallest limit wins, unreadable
means no limit. So `docker run --cpus=4` (or an ECS task with a hard CPU
limit of 4096 units) runs 3 threads, not one per host CPU. Measured on
2026-11-29 before merging upstream 47808f6, when the server passed all U
CPUs: the amd64 server image under `docker run --cpus=4` passed `-t 4`.

Why it matters: both engines' thread pools spin before sleeping, and threads
beyond the usable CPUs compete with each other. Measured on Graviton with
the engine confined to 8 cores (decode tok/s, Graviton2 / 3 / 4 / 5): 16
threads 123.2 / 129.2 / 153.0 / 178.7, 32 threads 74.7 / 77.6 / 101.2 /
117.1. The x86 engine was worse: before it had an automatic count, its
fixed 32 threads in a `--cpus=4` container gave 0.28 tok/s (upstream's pool
now also yields when it has as many threads as CPUs).

Logs: one line per request on stderr (method, path, status, duration, token
counts, stop reason, queue wait); prompt and output text are never logged.
Engine stderr lines are logged as warnings.

## Limits

- Prompt length: the context (`CTX_LEN` tokens) and the engine's 8192-slot
  prompt buffer. The engine's BPE starts from one token per byte, so each
  message's UTF-8 length must also fit the buffer slots still free when it is
  encoded. Over-long prompts get 400 `context_length_exceeded`.
- Generated tokens: at most 8192 per request, and generation stops when the
  context is full.
- One request at a time per engine; scale by running more containers.

## Metrics

`asmllm_requests_total{code}`, `asmllm_requests_in_flight`,
`asmllm_queue_depth`, `asmllm_engine_up`, `asmllm_engine_restarts_total`,
`asmllm_prompt_tokens_total`, `asmllm_generated_tokens_total`,
`asmllm_cancelled_total`, histograms `asmllm_prefill_seconds`,
`asmllm_decode_seconds`, `asmllm_decode_tokens_per_second`. Code 499 counts
requests whose client went away.

## Tested

`make test-server` passed natively on Graviton2, 3, 4 and 5 and on an Apple M5
(Linux VM), with the A64 engine, and under qemu on x86-64. `make
test-server-x86` passed on an AWS c7a (AMD EPYC 9R14). Both also pass with
`HOME` unset. On the Gravitons and the c7a the server answered a chat completion
on the real model; on the c7a it also streamed and returned 400 on bad JSON.
The amd64 server image answered a chat completion on the c7a with `--cpus=4`
(engine started with `-t 4`), the arm64 server image on the M5.
