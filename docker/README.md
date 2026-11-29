# Container images (linux/arm64)

One multi-stage `Dockerfile` at the repository root builds two images. The
engine is AArch64 assembly, so both images are `linux/arm64` only (Apple
Silicon, AWS Graviton, any ARMv8.2-A + dotprod + LSE host).

| target | contents | entrypoint |
|---|---|---|
| `eval` | `/asm-llm`, `/model/model.asmbin` | `asm-llm -m /model/model.asmbin`, default argument `--chat` |
| `server` | the same plus `/server` (HTTP front end, `server/`) | `/server` as PID 1, port 8080, user 65532 |

Both are `FROM scratch`: no shell, no libc, nothing written to disk. They run
with a read-only root filesystem and all capabilities dropped.

Status: the Dockerfile was written without a Docker daemon. Each stage's
commands were run outside Docker in equivalent form; the images themselves
have not been built yet.

## Weights

The build never downloads weights unless asked. Give it a directory with the
Qwen3-0.6B Hugging Face files:

```bash
hf download Qwen/Qwen3-0.6B config.json model.safetensors tokenizer.json \
  --local-dir models/qwen3-0.6b-bf16
```

or a directory holding exactly one already exported `.asmbin`. The directory
is passed as a named build context (`--build-context hf-weights=DIR`), so it
is not part of the main build context. `--build-arg HF_DOWNLOAD=1` fetches
the three files from huggingface.co inside the build instead.

## Build

```bash
make image-eval   WEIGHTS=models/qwen3-0.6b-bf16      # -> asm-llm:latest-eval
make image-server WEIGHTS=models/qwen3-0.6b-bf16      # -> asm-llm:latest-server
make image-test                                       # worker + server tests, native arm64
```

Variables: `IMAGE` (default `asm-llm`), `TAG` (`latest`), `WEIGHTS`,
`A64_EXACT` (0 fast kernel, 1 kernel bit-exact with x86), `Q8_VARIANT` (`rt`),
`HF_DOWNLOAD` (0), `DOCKER_FLAGS` (extra `docker build` flags). The same
without make:

```bash
docker build --platform linux/arm64 --target server \
  --build-context hf-weights=models/qwen3-0.6b-bf16 \
  --build-arg A64_EXACT=0 --build-arg Q8_VARIANT=rt \
  -t asm-llm:latest-server .
```

Other build arguments: `SCALE_DTYPE` (`fp16` default, `fp32` for `.asmbin`
v1), `HF_REPO` (`Qwen/Qwen3-0.6B`), `HF_REVISION` (`main`).

## Run the eval image

```bash
docker run -it --rm asm-llm:latest-eval                     # chat REPL (/clear, /think, /quit)
docker run --rm asm-llm:latest-eval -p "What is 17 * 23?"   # one answer
docker run --rm asm-llm:latest-eval -p "Hello" -n 64 -t 8 --temp 0.7 --seed 1
```

Without `-t` the engine uses every CPU in its affinity mask. `docker run
--cpus=N` limits CPU time but not the affinity mask; pass `-t N` (or use
`--cpuset-cpus`) so the thread count matches the CPUs you give it.

## Run the server image

```bash
docker run --rm -p 8080:8080 --read-only --cap-drop ALL \
  --security-opt no-new-privileges -e THREADS=8 asm-llm:latest-server

curl -s localhost:8080/readyz
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain how a CPU cache works in 3 sentences."}],"max_tokens":128}'
curl -sN localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Write a haiku about assembly."}],"max_tokens":64,"stream":true}'
curl -s localhost:8080/v1/models
curl -s localhost:8080/metrics
```

API, configuration and limitations: [server/README.md](../server/README.md).
The image's `HEALTHCHECK` runs `/server -healthcheck` (GET `/readyz` on the
listen port), since there is no shell for a curl-style probe.
