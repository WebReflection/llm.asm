# Container images (linux/amd64, linux/arm64)

One multi-stage `Dockerfile` at the repository root builds two images for
either platform, chosen by `TARGETARCH`:

| platform | engine | CPU |
|---|---|---|
| `linux/amd64` | x86-64 (`01-qwen3-inference`, `FAST_Q8`) | AVX2 + FMA + F16C (Intel Haswell, AMD Zen or newer) |
| `linux/arm64` | AArch64 port (`aarch64/`, `A64_EXACT`, `Q8_VARIANT`) | ARMv8.2-A + dotprod + LSE (Graviton2+, Apple Silicon) |

Every build step runs on the build platform: both engines are assembled with
nasm or cross binutils, the front end is cross-compiled with Go, and the
weights are exported once and shared by both platforms. So a multi-arch
build needs no emulation. Only `make image-test`, which runs the tests on
the target platform, does on a foreign host.

| target | contents | entrypoint |
|---|---|---|
| `eval` | `/asm-llm`, `/model/model.asmbin` | `asm-llm -m /model/model.asmbin`, default argument `--chat` |
| `server` | the same plus `/server` (HTTP front end, `server/`) | `/server` as PID 1, port 8080, user 65532 |

Both are `FROM scratch`: no shell, no libc, nothing written to disk. They run
with a read-only root filesystem and all capabilities dropped.

Status: the images have not been built yet (no registry access where the
Dockerfile was written). The engine stage's build commands were run outside
Docker for both platforms, on an x86-64 host only.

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

One platform, loaded into the local image store:

```bash
make image-eval   WEIGHTS=models/qwen3-0.6b-bf16      # -> asm-llm:latest-eval (host platform)
make image-server WEIGHTS=models/qwen3-0.6b-bf16 PLATFORM=linux/arm64
make image-test   PLATFORM=linux/amd64                # worker + server tests on that platform
```

One multi-arch tag (manifest list for linux/amd64 and linux/arm64). A
multi-platform build needs a buildx builder that can export one, for example
`docker buildx create --use` (docker-container driver), and goes to a
registry or to an OCI layout archive:

```bash
make image-server-multi WEIGHTS=models/qwen3-0.6b-bf16 IMAGE=registry.example.com/asm-llm:1.0   # push
make image-eval-multi   WEIGHTS=models/qwen3-0.6b-bf16 IMAGE=asm-llm:1.0-eval OCI_OUT=build/asm-llm-eval.oci.tar
```

Variables: `IMAGE` (default `asm-llm`; the full `registry/name:tag` for the
`-multi` targets), `TAG` (`latest`), `WEIGHTS`, `PLATFORM` (host platform),
`PLATFORMS` (`linux/amd64,linux/arm64`), `OCI_OUT`, `FAST_Q8` (x86: 1 INT8
kernel, 0 FP32 activations), `A64_EXACT` (ARM: 0 fast kernel, 1 kernel
bit-exact with x86), `Q8_VARIANT` (`rt`), `HF_DOWNLOAD` (0), `DOCKER_FLAGS`
(extra build flags). The same without make:

```bash
docker buildx build --platform linux/amd64,linux/arm64 --target server \
  --build-context hf-weights=models/qwen3-0.6b-bf16 \
  --build-arg A64_EXACT=0 --build-arg Q8_VARIANT=rt \
  -t registry.example.com/asm-llm:1.0 --push .
```

Other build arguments: `SCALE_DTYPE` (`fp16` default, `fp32` for `.asmbin`
v1), `HF_REPO` (`Qwen/Qwen3-0.6B`), `HF_REVISION` (`main`).

## Run the eval image

```bash
docker run -it --rm asm-llm:latest-eval                     # chat REPL (/clear, /think, /quit)
docker run --rm asm-llm:latest-eval -p "What is 17 * 23?"   # one answer
docker run --rm asm-llm:latest-eval -p "Hello" -n 64 -t 8 --temp 0.7 --seed 1
```

Without `-t` the ARM engine uses its usable CPUs: the affinity mask, capped
by the container's cgroup CPU quota (`docker run --cpus=N` sets one, rounded
up), so `--cpus=4` gives 4 threads. The x86 engine uses 32 threads; pass
`-t N` to it (the server image does this for both).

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
