# Container images (linux/amd64, linux/arm64)

One multi-stage `Dockerfile` at the repository root builds two images for
either platform, chosen by `TARGETARCH`:

| platform | engine | CPU |
|---|---|---|
| `linux/amd64` | x86-64 (`01-qwen3-inference`, `FAST_Q8`) | AVX2 + FMA + F16C (Intel Haswell, AMD Excavator / Zen or newer) |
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

Status. Built and run: the amd64 eval and server images on an AWS c7a
instance (AMD EPYC 9R14): both run as uid 65532 with a read-only root
filesystem, a chat completion returns, and the engine inside the image gives
the same output bytes as the native x86 binary. The arm64 eval and server
images ran on an Apple M5 (Linux VM under Docker Desktop). One multi-arch OCI
archive per target was built with `OCI_OUT`; its index lists linux/amd64 and
linux/arm64. The same build is published as
`ghcr.io/jpr5/llm.asm:eval-qwen3-0.6b` and `:server-qwen3-0.6b` (one tag per
target, both platforms), built from the code before merging upstream
47808f6 (their engines default to all usable CPUs). The arm64 images were pulled from the registry and
run on the M5; the amd64 half was not pulled and re-run. Known not to
work: the amd64 image under Docker Desktop's x86 emulation on Apple silicon
(the engine dies with SIGSEGV); it runs on real x86.

Prebuilt, with the Qwen3-0.6B Q8_0 weights inside (about 615 MB per platform):

```bash
docker run --rm -it ghcr.io/jpr5/llm.asm:eval-qwen3-0.6b
docker run --rm ghcr.io/jpr5/llm.asm:eval-qwen3-0.6b -p "Hello" -n 64
docker run --rm -p 8080:8080 --read-only ghcr.io/jpr5/llm.asm:server-qwen3-0.6b
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is 2+2?"}],"max_tokens":32}'
```

The amd64 image needs a CPU with AVX2, FMA and F16C. On a CPU without them
the engine prints one error line and exits with status 4 (checked only under
qemu CPU models, not on real pre-AVX2 hardware); in the server image the
worker exits on every restart and `/readyz` answers 503. The arm64 image
needs dotprod and LSE (Graviton2 or newer) and exits the same way without
them.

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
docker run --rm asm-llm:latest-eval -p "Explain how a CPU cache works in 3 concise sentences." -n 64
docker run --rm asm-llm:latest-eval -p "Hello" -n 64 -t 8 --temp 0.7 --seed 1
docker run --rm --cpus=4 asm-llm:latest-eval -p "Hello" -n 64   # 3 threads
```

Arguments after the image name go to the engine (`-m /model/model.asmbin` is
already set). Its statistics go to stderr; on arm64 the decode line ends with
the kernel chosen at startup, and `--kernel <name>` forces one (see the
[top-level README](../README.md#kernel-selection)).

## Threads and `--cpus`

Without `-t` both engines run one thread less than their usable CPUs (at
least 1; upstream's automatic rule): the affinity mask, capped by the cgroup
CPU quota (`docker run --cpus=N` sets one, rounded up); at most 32
threads. So `--cpus=4` gives 3 threads, and `--cpuset-cpus` limits the
count through the affinity mask. The server image passes the same count as
`-t` when `THREADS=0`. Measured on 2026-11-29 before merging upstream
47808f6, when the default was all usable CPUs: the arm64 eval image
with `--cpus=4` picked 4 threads; the amd64 server image with `--cpus=4`
passed `-t 4`.

More threads than CPUs costs a lot, so do not set `-t` or `THREADS` above
the CPUs the container may use. With the engine confined to 8 cores
(Graviton2, decode tok/s): 16 threads 123.2, 32 threads 74.7.

## Memory

Peak RSS of the ARM engine with Qwen3-0.6B at 8 threads, measured on
Graviton with a short prompt:

| case | peak RSS |
|---|---:|
| no weight copy | 631 MB |
| weight copy (kernels `il16sdot` / `il8mmla`, or the NUMA copy) | 849 MB (787 MB on Graviton5) |

Which case applies follows from the kernel table in the
[top-level README](../README.md#kernel-selection): Graviton2 and Apple never
copy; Graviton3 copies up to 8 threads; Graviton4 always; Graviton5 at 1-2
threads (`il16sdot`) and from 3 threads (NUMA copy). The x86 engine makes no
copy. The copy also adds load time: 0.18-0.37 s instead of 0.08-0.15 s for a
16-token run.

The KV cache is an anonymous mapping sized for the full context (`-c`,
`CTX_LEN`, default 2048: about 470 MB for Qwen3-0.6B); its pages become
resident as the context fills, so a long conversation adds up to that much
to the numbers above. The ECS template in [deploy/aws](../deploy/aws/README.md)
reserves 2048 MiB.

## Run the server image

The server listens on port 8080 (`LISTEN`, default `:8080`). Every setting
is a flag or an environment variable; the ones most often changed are
`THREADS` (0 = automatic), `CTX_LEN` (2048), `QUEUE_SIZE` (4),
`REQUEST_TIMEOUT` (5m), `DEFAULT_MAX_TOKENS` (512), `MODEL_NAME`
(`qwen3-0.6b`) and `LOG_FORMAT` (`text` or `json`). The image sets
`ENGINE_PATH=/asm-llm` and `MODEL_PATH=/model/model.asmbin`. Full table:
[server/README.md](../server/README.md#configuration).

```bash
docker run --rm -p 8080:8080 --read-only --cap-drop ALL \
  --security-opt no-new-privileges --cpus=8 asm-llm:latest-server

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
