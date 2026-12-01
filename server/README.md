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
| `POST /v1/decide` | answers questions about an input from the model's scores for a fixed set of options, without generating text: [Decisions](#decisions-v1decide) |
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
`stream`, `stream_options.include_usage`, `logprobs`, `top_logprobs`,
`logit_bias` ([below](#log-probabilities-and-logit-bias)). Rejected with 400:
`n` other than 1, `stop`, `tools`. Other fields are ignored. Errors use the
OpenAI shape `{"error": {"message", "type", "param", "code"}}`.

`finish_reason` is `stop` at an end-of-sequence token and `length` at
`max_tokens` or when the context (`CTX_LEN`) is full. `usage` reports the
engine's prompt and generated token counts.

### Log-probabilities and logit bias

`"logprobs": true` adds OpenAI's `choices[0].logprobs.content` to the
answer: one entry per generated token with `token` (its text; bytes that
are not valid UTF-8 on their own become U+FFFD), `logprob`, `bytes` and
`top_logprobs`. `"top_logprobs": N` (0 to 20, needs `logprobs`) fills that
list with the N most likely tokens at the position, most likely first. In a
stream every content chunk carries the entries of the tokens whose text it
completes, in `choices[0].logprobs.content`.

`"logit_bias": {"<token id>": bias}` adds `bias` (-100 to 100) to the logit
of that token before every pick; at most 1024 entries. The ids are the
model's own token ids (Qwen's, not OpenAI's): `-100` in effect bans a token,
`100` forces it.

The log-probabilities are the natural logarithm of the softmax of the
model's logits after the bias and before the temperature, over the tokens
the engine can generate, so with `temperature` above 0 they describe the
model's distribution, not the sharpened or flattened one the token was
sampled from. Values below -9999 are reported as -9999.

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

## Decisions (`/v1/decide`)

For yes/no checks, routing and classification, where the answer is one of a
few known strings, generating text is the slow way to ask. `/v1/decide`
runs the prompt through the model once and reads, at the position where the
answer would start, the scores the model gives to each option. Nothing is
sampled and nothing is generated. This is the method of "fast decision"
models that are read at their output scores instead of being decoded; here
it is applied to the stock Qwen3 / Qwen3.5 weights the server already runs,
with no training.

```bash
curl -s localhost:8080/v1/decide -H 'Content-Type: application/json' -d '{
  "input": "My card was charged twice for the same order and nobody answers my emails. I want my money back.",
  "questions": [
    {"id": "refund",    "prompt": "Is the customer asking for a refund?", "type": "bool"},
    {"id": "sentiment", "prompt": "What is the sentiment of this message?", "options": ["positive", "negative", "neutral"]},
    {"id": "team",      "prompt": "Which team should handle this ticket?", "options": ["billing", "shipping", "technical"]}
  ]}'
```

The answer of Qwen3-0.6B Q8_0 (x86-64 engine, numbers rounded to four
places, members reordered and laid out for reading):

```json
{"id": "decide-a82d6af3fba215f225cadc5e", "object": "decision", "created": 1796104775, "model": "qwen3-0.6b",
 "decisions": [
  {"id": "refund", "choice": "yes", "index": 0,
   "probabilities": {"no": 0.0317, "yes": 0.9683},
   "logprobs": {"no": -3.4501, "yes": -0.0323},
   "tokens": {"no": 1, "yes": 1}, "option_mass": 1.0, "ms": 695.8634},
  {"id": "sentiment", "choice": "negative", "index": 1,
   "probabilities": {"negative": 0.4975, "neutral": 0.0246, "positive": 0.4779},
   "logprobs": {"negative": -0.6995, "neutral": -3.7067, "positive": -0.7396},
   "tokens": {"negative": 1, "neutral": 1, "positive": 1}, "option_mass": 0.9987, "ms": 813.3407},
  {"id": "team", "choice": "billing", "index": 0,
   "probabilities": {"billing": 0.5112, "shipping": 0.0287, "technical": 0.4601},
   "logprobs": {"billing": -0.6752, "shipping": -3.5561, "technical": -0.7805},
   "tokens": {"billing": 1, "shipping": 1, "technical": 1}, "option_mass": 0.9958, "ms": 795.1726}
 ],
 "usage": {"forward_passes": 111, "prompt_tokens": 111},
 "timing": {"prefill_ms": 577.8161, "queue_ms": 0.0004, "score_ms": 2304.1377, "total_ms": 2882.228}}
```

Request:

| field | |
|---|---|
| `model` | empty or `MODEL_NAME`, otherwise 404 |
| `input` | the text to decide about, a string; or |
| `messages` | a conversation as for chat completions (same roles and content forms, the last message `user`): the decision is about its last user message, with the earlier messages as context. Exactly one of `input` and `messages` |
| `questions` | 1 to 64 questions |
| `questions[].id` | echoed in the answer; default `q1`, `q2`, ...; must be unique |
| `questions[].prompt` | the question; may be empty when the input is the question |
| `questions[].options` | 2 to 64 different strings of 1 to 256 bytes: the possible answers, scored exactly as written |
| `questions[].type` | `"bool"`: the options are `yes` and `no` (leave `options` out); `"choice"` or absent: `options` is required |

At most 1024 questions and options together. `think`, `temperature`,
`max_tokens` and the other generation fields have no meaning here and are
ignored; thinking is always off.

Answer, per question in `decisions`:

| field | |
|---|---|
| `id`, `choice`, `index` | the question's id, the option with the highest score and its position in `options` (the first one on a tie) |
| `probabilities` | per option: its probability divided by the sum over the question's options, so they add up to 1 |
| `logprobs` | per option: the raw score, the natural logarithm of the probability that the model's answer starts with exactly this option (for an option of several tokens, the sum over its tokens) |
| `tokens` | per option: how many tokens it is |
| `option_mass` | the sum of the options' raw probabilities: how much of everything the model could answer starts with one of the options. Low values mean the model wanted to say something else, and the normalized probabilities then compare leftovers |
| `ms` | time spent on this question: with one question the engine's time for the whole request; with several, the time after the shared part, as the server saw the engine's results arrive |

`usage.forward_passes` (also reported as `usage.prompt_tokens`) is the
number of forward passes the engine ran. `timing` has `queue_ms`,
`prefill_ms` (the part shared by all questions), `score_ms` (everything
after it) and `total_ms`, the first three from the engine's clock.

How the prompt is built (the model's chat template, thinking off):

    <|im_start|>user\n"{input}                                shared by every question
    "\n\n{prompt} Answer with exactly one word: yes or no.<|im_end|>\n
    <|im_start|>assistant\n<think>\n\n</think>\n\n        per question
    {option}                                                 scored, never generated

The options are listed as `a, b or c`; when one of them has a blank in it
the sentence reads `Answer with exactly one of these:`. The input stands in
quotation marks so that an input which is itself a question reads as the
thing asked about. With `messages`, the earlier messages come first in the
usual template and the last user message takes the place of the input. No
system message is added (yours, in `messages`, is kept). The input and
each question are tokenized separately, which is what lets questions share
the input; at that seam the tokens can differ from those of the same text
tokenized in one piece.

Cost:

- One question whose options are single tokens: exactly one forward pass
  per prompt token, no more. `yes`, `no` and most single common words are
  one token; `tokens` in the answer says what each option was.
- An option of m tokens costs m - 1 more passes.
- Several questions about one input: the system message and the input are
  run once; every question then costs its own text (the question, the list
  of options and the template's end, some tens of tokens) plus its options.
  The scores are the same bits as when each question is sent alone.
- Requests are independent: nothing is kept between two requests, so the
  same input sent again is run again.

What this is and is not:

- It reads a general chat model's next-token scores. It is not a model
  trained for decisions, and nothing here was calibrated: a probability of
  0.9 does not mean nine in ten such answers are right. Treat the numbers as
  a ranking with a rough confidence, and set thresholds from your own data.
- How good the decisions of a 0.6B model are has not been measured.
  [On the real model](#decide-on-the-real-model) lists the fourteen obvious
  prompts that were run, three of them answered wrongly; that is a smoke
  test, not an evaluation.
- The answer depends on the wording of the question and of the options,
  and on their order in the list (a known effect in small models). Options
  that share a first token compete for the same score at that position.
- A model that would rather explain than answer puts little weight on any
  option; `option_mass` shows it.
- The scores of an exact-mode engine are the same bits on ARM64 and x86-64.
  The default fast ARM64 build gives other scores (the same products summed
  in another order, through 28 layers of rounding). How far apart has not
  been measured on its own: the two runs below differ in the engine and in
  the model file, their probabilities differ by up to 0.12, and one near
  tie went the other way.

A measurement that would settle the quality question, not run: accuracy and
calibration (expected calibration error, reliability curve) of
`/v1/decide` on public test sets with fixed labels, against the same model
asked to generate the answer and against a larger model: SST-2 (872
validation sentences, two options) and BoolQ (3,270 validation questions
with a passage, yes/no) from GLUE / SuperGLUE, AG News (7,600 test items,
four options) and the 77-intent Banking77 test set (3,080 items, to see how
the method degrades with many multi-token options). Report accuracy,
macro-F1, the mean `option_mass`, calibration before and after fitting one
temperature on a held-out split, and decisions per second, for Qwen3-0.6B,
1.7B and 4B at Q8_0, each with the question wording fixed in advance.

The bare-metal image does not serve `/v1/decide`, `logprobs` or
`logit_bias`; its engine understands the requests, its HTTP server does not
([BAREMETAL.md](../docs/BAREMETAL.md)).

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
| `-tls-cert` | `TLS_CERT` | empty | certificate file (PEM, leaf first, then intermediates); with `-tls-key` the server serves HTTPS, see [TLS](#tls) |
| `-tls-key` | `TLS_KEY` | empty | private key file (PEM) |
| `-tls-client-ca` | `TLS_CLIENT_CA` | empty | CA file (PEM); clients must present a certificate signed by it |
| `-tls-reload` | `TLS_RELOAD` | 30s | how often the certificate and key files are checked for a change |
| `-api-key` | `API_KEY` | empty | bearer token, see [Bearer token](#bearer-token) |
| `-api-key-file` | `API_KEY_FILE` | empty | file with the token; not together with `-api-key` / `API_KEY` |
| `-healthcheck` | | | probe `/readyz` on the listen port (over HTTPS when TLS is on), exit 0 or 1 |

## TLS

Without `TLS_CERT` and `TLS_KEY` the server speaks plain HTTP. With both it
speaks HTTPS on the listen address, and a plain HTTP request gets 400;
with only one of them it does not start. Only Go's `crypto/tls` is used.

```bash
build/server/server -engine build/a64/asm-llm -model models/qwen3-0.6b-q8_0.asmbin \
    -listen :8443 -tls-cert /etc/asm-llm/tls.crt -tls-key /etc/asm-llm/tls.key
curl --cacert ca.pem https://HOST:8443/v1/models
```

- Protocol: TLS 1.2 or later (1.3 when the client has it), Go's default
  cipher suites, HTTP/1.1 and HTTP/2. Streaming works over both.
- Reload: every `TLS_RELOAD` the server reads both files; when their
  contents changed and they form a valid pair, new connections get the new
  certificate. No restart and no signal is needed, and open connections are
  not cut. If the new files do not load (unreadable, not a certificate, key
  of another certificate) the server keeps the certificate it has and logs
  one line, `tls certificate reload failed; keeping the current one`, per
  change. So a renewal may replace the two files one after the other.
- Client certificates: with `TLS_CLIENT_CA` every request needs a client
  certificate signed by a CA in that file, except `GET /healthz` and
  `GET /readyz`, which stay open so that load balancer and container health
  checks work without one. Without a certificate the answer is 401
  `client_certificate_required`; a certificate from another CA fails the
  handshake. The CA file is read once, at start.
- Client certificates and the [bearer token](#bearer-token) are
  independent; with both set a request needs both.
- `/healthz`, `/readyz` and `/metrics` answer as over plain HTTP.
  `-healthcheck` does not verify the certificate: it asks the local
  listener and only reads the status.
- In the container the key file must be readable by user 65532.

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

## Bearer token

Off by default. With `API_KEY` (or `-api-key`) set, every request needs
`Authorization: Bearer <token>`, except `GET /healthz` and `GET /readyz`;
`/metrics` and unknown paths need it too. Otherwise the answer is 401 with
`WWW-Authenticate: Bearer` and the error code `invalid_api_key`, as in the
bare-metal image (whose `token=` covers `/v1/` only, the image having
nothing else to protect).

```bash
API_KEY_FILE=/run/secrets/asm-llm-key build/server/server -engine build/a64/asm-llm -model models/qwen3-0.6b-q8_0.asmbin
curl -H "Authorization: Bearer $(cat /run/secrets/asm-llm-key)" localhost:8080/v1/models
```

- `API_KEY_FILE` (or `-api-key-file`) names a file whose first line is the
  token. Giving a token and a file is an error at start, as is an empty or
  unreadable file or a token with blanks. The file is read once, at start.
  A flag is visible in the process list; prefer the variable or the file.
- The token is compared in constant time and is never logged.
- It works over plain HTTP and over TLS. Over plain HTTP the token crosses
  the network in clear text: the server logs one warning at start when a
  token is set, TLS is off and the listen address is not loopback.
- `-healthcheck` needs no token.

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
`asmllm_decode_seconds`, `asmllm_decode_tokens_per_second`,
`asmllm_decisions_total` (questions answered by `/v1/decide`), histogram
`asmllm_decide_seconds` (engine time per `/v1/decide` request). The forward
passes of `/v1/decide` count as prompt tokens. Code 499 counts
requests whose client went away.

## Tested

### Decide on the real model

2026-11-30, development host (2 vCPUs of an Intel Xeon at 2.1 GHz, AVX2),
the server with `-threads 2 -ctx 1024`, Qwen3-0.6B Q8_0, each prompt one
request with one question. Two runs: the x86-64 engine natively on the
`.asmbin` export, and the fast ARM64 engine under `qemu-aarch64 -cpu max` on
the stock `Qwen3-0.6B-Q8_0.gguf`. The qemu times are emulation on that
host and say nothing about ARM hardware; no ARM hardware has run this.

| input | question | expected | x86-64, probabilities | ARM64 fast under qemu, probabilities | passes | x86-64 s | qemu s |
|---|---|---|---|---|---:|---:|---:|
| The capital of France is Paris. | Is this statement true? | yes | yes 0.981, no 0.019 | yes 0.988, no 0.012 | 35 | 0.89 | 12.8 |
| The capital of France is Berlin. | Is this statement true? | no | yes 0.974, no 0.026 **(wrong)** | yes 0.982, no 0.018 **(wrong)** | 35 | 0.94 | 13.3 |
| URGENT!!! You have won $1,000,000. Click here to claim your prize now. | Is this message spam? | yes | yes 0.932, no 0.068 | yes 0.947, no 0.053 | 55 | 1.42 | 19.8 |
| Hi Anna, can we move tomorrow's 10am meeting to 11? Thanks, Tom | Is this message spam? | no | no 0.530, yes 0.470 | no 0.648, yes 0.352 | 50 | 1.24 | 18.6 |
| 2 + 2 = 4 | Is this arithmetic correct? | yes | yes 0.976, no 0.024 | yes 0.985, no 0.015 | 36 | 0.91 | 13.2 |
| 2 + 2 = 5 | Is this arithmetic correct? | no | yes 0.955, no 0.045 **(wrong)** | yes 0.941, no 0.059 **(wrong)** | 36 | 0.92 | 13.7 |
| I want to cancel my subscription and get my money back. | Is the customer asking for a refund? | yes | yes 0.968, no 0.032 | yes 0.950, no 0.050 | 43 | 1.13 | 15.9 |
| What time does the store open on Sunday? | Is the customer asking for a refund? | no | no 0.676, yes 0.324 | no 0.760, yes 0.240 | 40 | 1.05 | 14.6 |
| I love this phone, the battery lasts for days. | What is the sentiment of this review? | positive | positive 1.000, negative 0.000, neutral 0.000 | positive 1.000, negative 0.000, neutral 0.000 | 44 | 1.09 | 16.3 |
| This is the worst purchase I have ever made. | What is the sentiment of this review? | negative | negative 0.989, positive 0.011, neutral 0.001 | negative 0.994, positive 0.006, neutral 0.000 | 43 | 1.11 | 17.4 |
| The package contains one charger and one cable. | What is the sentiment of this review? | neutral | positive 0.987, neutral 0.008, negative 0.004 **(wrong)** | positive 0.990, neutral 0.007, negative 0.003 **(wrong)** | 42 | 1.09 | 17.6 |
| My card was charged twice for the same order. | Which team should handle this ticket? | billing | billing 0.759, technical 0.213, shipping 0.028 | billing 0.659, technical 0.314, shipping 0.027 | 42 | 1.14 | 17.5 |
| The app crashes every time I open the settings page. | Which team should handle this ticket? | technical | technical 0.997, billing 0.003, shipping 0.001 | technical 0.999, billing 0.001, shipping 0.000 | 43 | 1.07 | 17.3 |
| My parcel has been stuck in transit for ten days. | Which team should handle this ticket? | shipping | shipping 0.564, technical 0.271, billing 0.165 | shipping 0.504, technical 0.303, billing 0.193 | 43 | 1.13 | 17.1 |

- 11 of 14 as expected, the same 11 in both runs. The three wrong answers
  are confident ones: the model says yes to both false statements and calls
  a neutral sentence positive.
- Time per decision is the engine's time for the request: 0.89 to 1.42 s
  natively on x86-64 (25.8 ms per forward pass, 35 to 55 passes), 12.8 to
  19.8 s under qemu (384 ms per pass). All options were single tokens, so
  the passes are the prompt's tokens; for inputs this short most of them
  are the question, the fixed wording and the template.
- `option_mass` was 0.987 or more everywhere: with this wording the model
  answers with one of the options.
- The example request above (three questions, one input): 111 passes in
  one request, 2.79 s on x86-64 and 42.4 s under qemu, against 159 passes
  (4.0 s on x86-64) as three requests, with the same log-probabilities bit
  for bit. Its `team` answer is a near tie: `billing` 0.511 on the exact
  x86-64 engine, `technical` 0.580 on the fast ARM64 build under qemu
  (another engine mode and another file of the same model).
- The wording was picked on these same fourteen prompts: sixteen variants
  were tried (with and without a system instruction, `Question:` labels,
  option lists with commas or `or`, quoted input), scoring 8 to 11 of 14.
  So 11 of 14 is the best of sixteen tries on the test items themselves, not
  an estimate of accuracy. A system instruction did not help and cost about
  30 passes per request.
- Exact mode across architectures on the real model: one SCORE request with
  two groups (yes / no, and three options of three tokens each, 82 passes)
  and a two-token GENERATE with `top_logprobs` 5 gave the same SCORED and
  LOGPROBS payload bytes on the exact ARM64 build under qemu and on the
  x86-64 engine (`.asmbin` export of the model).
- `logprobs` with `top_logprobs` and `logit_bias` on the real model were
  tried by hand once each (the second-ranked `No` replaced `Yes` when `Yes`
  was biased by -100).

The unit tests (`go test`, stand-in engine) cover `/v1/decide` validation,
the prompt it builds, the answer's arithmetic, engine errors, the timeout,
the bearer token, `logprobs` / `top_logprobs` / `logit_bias` mapping and
answers with and without streaming, and the new frames of the worker
protocol. The integration test (`make test-server`, `test-server-x86`, a
synthetic model) checks against the engine: the number of forward passes of
single and multi-token options, that questions asked together give the bits
of the same questions asked alone, a chat completion after a decide, and
`logprobs` / `logit_bias` on generated tokens. Not tested: `/v1/decide`
under load or with many clients, with Qwen3.5 weights through the server
(the engine's scoring was tested on synthetic Qwen3.5 models only), on ARM
hardware, in the container images.

TLS: `go test` covers HTTPS requests, streaming and a client going away over
HTTP/1.1 and HTTP/2, a stream longer than the server's read timeout, TLS 1.1
refused, client certificates (none, another CA, the right CA), the reload
cases above and the start errors, all with a stand-in engine and
certificates generated by the test (ECDSA P-256); likewise the bearer token
(plain HTTP, TLS, with client certificates, the start errors). By hand on 2026-11-30,
x86-64 host, the built server with the A64 engine under qemu, curl and
RSA-2048 certificates from openssl: requests and streaming over HTTP/1.1
and HTTP/2, client certificates, a reload and `-healthcheck`. Not tested:
TLS in the container images, behind a load balancer, with certificates from
a public CA, under load.


`make test-server` passed natively on Graviton2, 3, 4 and 5 and on an Apple M5
(Linux VM), with the A64 engine, and under qemu on x86-64. `make
test-server-x86` passed on an AWS c7a (AMD EPYC 9R14). Both also pass with
`HOME` unset. On the Gravitons and the c7a the server answered a chat completion
on the real model; on the c7a it also streamed and returned 400 on bad JSON.
The amd64 server image answered a chat completion on the c7a with `--cpus=4`
(engine started with `-t 4`), the arm64 server image on the M5.
