# llm.asm for ARM64 and x86-64

**Qwen3 inference in pure assembly, for AWS Graviton, Apple silicon and x86-64.** No libc, no runtime dependencies, one static binary of about 36 KB on ARM64. On Graviton2 to Graviton5 it decodes as fast as llama.cpp or faster at every thread count measured, on Qwen3-0.6B, 1.7B and 4B and on Qwen3.5-2B.

This is the ARM64 home of llm.asm: a pure A64-assembly port of the Qwen3 inference engine from [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm), together with the original x86-64 engine, an OpenAI-compatible HTTP server for both, and container images for both architectures under one tag.

[Quick start](#quick-start) · [Benchmarks](#aarch64-vs-llamacpp) · [What is here](#what-is-here) · [Build, run, test](#build-run-and-test) · [Verification](#verification) · [Upstream](#upstream) · [MIT License](LICENSE)

---

## Quick start

Run it, on a Graviton instance, an Apple silicon Mac or an x86-64 machine with AVX2 (the image picks the right engine; Qwen3-0.6B Q8_0 weights are inside):

```bash
docker run --rm -it ghcr.io/jpr5/llm.asm:eval-qwen3-0.6b                 # chat
docker run --rm ghcr.io/jpr5/llm.asm:eval-qwen3-0.6b -p "Hello" -n 64     # one-shot
docker run --rm -p 8080:8080 ghcr.io/jpr5/llm.asm:server-qwen3-0.6b       # OpenAI-compatible server
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is 2+2?"}],"max_tokens":32}'
```

Larger models: put `qwen3-1.7b` (1.8 GB of weights) or `qwen3-4b` (4.3 GB) in the tag in place of `qwen3-0.6b`.

Build it natively on an ARM64 Linux host (GNU `as` and `ld` only):

```bash
git clone https://github.com/jpr5/llm.asm.git && cd llm.asm
make inference-a64
python3 scripts/export_weights.py --model-dir models/qwen3-0.6b-bf16 --out models/qwen3-0.6b-q8_0.asmbin --scale-dtype fp16
./build/a64/asm-llm -m models/qwen3-0.6b-q8_0.asmbin --chat
```

On x86-64, `make inference` builds the original engine (`nasm` and `ld`). Details for both, cross-building and the tests: [Build, run and test](#build-run-and-test).

Qwen3-1.7B and Qwen3-4B use the same commands; the exporter reads the sharded checkpoints directly ([Supported models](#supported-models)):

```bash
python3 scripts/export_weights.py --model-dir models/qwen3-4b-bf16 --out models/qwen3-4b-q8_0.asmbin
./build/a64/asm-llm -m models/qwen3-4b-q8_0.asmbin -p "Hello" -n 64
```

---

## AArch64 vs llama.cpp

Decode throughput in tok/s, Q8_0, this engine / llama.cpp, measured on 2026-11-29. Median of 3 interleaved rounds. Graviton: `.16xlarge` instances (64 vCPU).

Qwen3-0.6B:

| Threads | Graviton2 (N1) | Graviton3 (V1) | Graviton4 (V2) | Graviton5 (V3, 2 NUMA nodes) |
|---:|---:|---:|---:|---:|
| 1 | 28.0 / 27.9 | 41.5 / 40.5 | 39.3 / 38.0 | 55.8 / 53.9 |
| 2 | 52.4 / 49.6 | 75.8 / 70.2 | 73.0 / 69.5 | 100.3 / 97.5 |
| 4 | 94.8 / 85.1 | 133.5 / 122.1 | 125.8 / 119.5 | 168.0 / 142.6 |
| 8 | 150.1 / 131.0 | 199.1 / 186.3 | 205.7 / 187.7 | 264.5 / 209.4 |
| 16 | 194.7 / 171.5 | 242.1 / 214.1 | 284.8 / 257.2 | 345.5 / 215.6 |
| 32 | 195.4 / 175.8 | 261.3 / 227.5 | 338.4 / 277.2 | 327.9 / 199.7 |
| 64 | 182.9 / 141.2 | 240.6 / 188.7 | 264.9 / 200.4 | 232.6 / 161.7 |

Qwen3-1.7B:

| Threads | Graviton2 | Graviton3 | Graviton4 | Graviton5 |
|---:|---:|---:|---:|---:|
| 1 | 10.3 / 10.1 | 15.0 / 14.8 | 14.2 / 13.9 | 19.6 / 19.9 |
| 2 | 19.3 / 18.6 | 28.1 / 28.1 | 25.8 / 25.4 | 36.7 / 32.8 |
| 4 | 36.3 / 33.4 | 51.3 / 47.6 | 49.0 / 45.9 | 58.9 / 52.4 |
| 8 | 58.4 / 54.2 | 80.1 / 69.3 | 82.4 / 78.2 | 103.2 / 82.6 |
| 16 | 80.0 / 74.2 | 97.6 / 95.5 | 121.1 / 115.8 | 150.2 / 84.9 |
| 32 | 79.4 / 75.8 | 110.8 / 106.1 | 163.5 / 147.8 | 144.4 / 83.0 |
| 64 | 78.7 / 70.5 | 117.2 / 104.6 | 144.2 / 131.9 | 136.4 / 80.6 |

Qwen3-4B:

| Threads | Graviton2 | Graviton3 | Graviton4 | Graviton5 |
|---:|---:|---:|---:|---:|
| 1 | 4.3 / 4.3 | 6.3 / 6.3 | 6.2 / 6.0 | 8.6 / 8.2 |
| 8 | 25.9 / 24.4 | 35.6 / 34.9 | 35.4 / 35.4 | 45.1 / 35.1 |
| 16 | 35.8 / 33.8 | 45.2 / 44.1 | 56.0 / 53.3 | 66.1 / 36.2 |
| 32 | 35.5 / 34.7 | 51.0 / 49.5 | 73.6 / 69.1 | 65.3 / 35.9 |
| 64 | 36.0 / 33.8 | 54.9 / 51.8 | 71.7 / 65.9 | 64.8 / 37.1 |

Of the 76 points above this engine is ahead or level in 74. The two others are one-thread points about 1% behind (Graviton5 on 1.7B, 19.6 vs 19.9; Graviton3 on 4B, 6.26 vs 6.31). At one thread both engines wait on memory and are within a few percent of each other everywhere. At the best thread count of each engine this one is ahead by 11% / 6% / 4% (0.6B / 1.7B / 4B) on Graviton2, 15% / 10% / 6% on Graviton3, 22% / 11% / 6% on Graviton4 and 60% / 77% / 78% on Graviton5. On Graviton5 most of the gap is memory placement across the two NUMA nodes: llama.cpp started under `numactl --interleave=all` reached 284 tok/s at 16 threads on Qwen3-0.6B in an earlier run the same day.

Other machines (this engine / llama.cpp):

| Machine | Model | 1 thread | 4 | 8 | 12 | 16 |
|---|---|---:|---:|---:|---:|---:|
| Apple M5 (Linux VM) | Qwen3-0.6B | 95.2 / 80.8 | 260.9 / 190.6 | 321.2 / 248.3 | 320.4 / 254.4 | |
| Apple M5 (Linux VM) | Qwen3-1.7B | 34.5 / 29.4 | 99.2 / 73.8 | 118.1 / 111.1 | 127.7 / 110.6 | |
| Apple M5 (Linux VM) | Qwen3-4B | 12.4 / 11.1 | 31.5 / 26.6 | 39.3 / 38.8 | 43.6 / 39.4 | |
| x86 c7a.4xlarge, EPYC 9R14 (x86 engine) | Qwen3-0.6B | 40.6 / 32.1 | 111.4 / 86.4 | 113.0 / 104.0 | | 103.4 / 104.3 |
| x86 c7a.4xlarge | Qwen3-1.7B | 14.2 / 11.4 | 37.8 / 34.7 | 39.4 / 39.7 | | 38.9 / 40.4 |
| x86 c7a.4xlarge | Qwen3-4B | 5.6 / 4.7 | 16.2 / 15.3 | 17.6 / 17.5 | | 17.6 / 17.7 |

Resident memory with a short prompt, measured on Graviton: Qwen3-0.6B 0.63 GB (0.85 GB with a kernel that copies the weights), Qwen3-1.7B 1.8 GB (2.2 GB), Qwen3-4B 4.2 GB (4.7 GB).

### Method

- Date: 2026-11-29. Both engines built on the machine they ran on, the same day.
- This engine: `asm-llm -m qwen3-<size>-q8_0.asmbin -p "Explain how a CPU cache works in 3 concise sentences." -n 64 -t N`. Greedy, fast mode. On the Gravitons every kernel was run with `--kernel` in each round and the kernel table was set from those runs afterwards; the tables show the kernel that the shipped table selects for that CPU and thread count, the automatic choice was then run separately (see [Verification](#verification)). On the M5 the kernel was forced to `il16sdot`, which the table selects for Apple. Decode tok/s from the engine's statistics line; the engine reports 25 prompt tokens.
- llama.cpp: built from master with `-DGGML_NATIVE=ON -DGGML_OPENMP=OFF` and the GCC of Amazon Linux 2023, run as `llama-bench -m Qwen3-<size>-Q8_0.gguf -ngl 0 -p 0 -n 64 -r 1 -t N`.
- The two engines alternate within each round; the table shows the median of 3 rounds.
- AWS: c6g, c7g, c8g and c9g `.16xlarge` (64 vCPU), us-west-2, Amazon Linux 2023, threads not pinned, nothing else running. x86: c7a.4xlarge (AMD EPYC 9R14, 16 vCPU).
- Apple M5: a MacBook running a Linux arm64 VM (Docker Desktop, 18 CPUs visible, container limited to 12), 3 rounds. llama.cpp built with `-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+i8mm`.

`make bench-a64` runs the same kind of interleaved sweep (see `scripts/bench_compare.sh`); its default prompt differs from the one above, set `PROMPT=...` in the environment and `BENCH_ROUNDS=3` to match.

### Where llama.cpp wins or ties, and other caveats

- Two one-thread points on Graviton, about 1% (above). One-thread results differ by a few percent between instances of the same type, so treat one thread as a tie.
- x86 from 8 threads up is a tie on all three models (the x86 engine is upstream's, with a worker mode added).
- The M5 numbers come from a Linux VM on a laptop with other work running. Treat them as indicative. Qwen3-4B there swung by up to 2x between rounds; its row is the median of 3.
- The x86 rows were measured before the ARM layout change; the x86 engine did not change.
- llama.cpp was built without OpenMP. It also degrades badly when given more threads than cores (0.13 tok/s with 12 threads on 8 cores); that case is not in the tables.
- Single day, one instance per type.

How the one-thread gap closed. Until 2026-11-29 llama.cpp was faster at one thread on every ARM machine, by up to 26-29% on Graviton3 with the larger models. It was not the instruction set: llama.cpp built without SVE, and without SVE and i8mm, was as fast as its native build. A profile showed this engine stalled on memory, 29% of the time on one load: the per-block scale factors, which the interleaved weight copy kept after all the weights of a row group, a second stream that restarts in every group. The copy now stores each block's scales right after its weights. Output bytes are unchanged; Graviton3 on Qwen3-1.7B at one thread went from 11.6 to 14.6 tok/s on the same instance.

---

## What is here

1. The ARM64 engine (`aarch64/`): Qwen3 Q8_0 inference for AArch64 Linux in pure A64 assembly (Qwen3-0.6B, and the larger tied-embedding models 1.7B and 4B, see [Supported models](#supported-models)). The same binary also reads `.asmbin` v3, the format of the hybrid Qwen3.5 models (Gated DeltaNet layers and gated attention); see [Qwen3.5](#qwen35). Exact mode (`A64_EXACT=1`) gives output byte-identical to the x86 engine. Fast mode (the default) has five int8 matmul kernels and picks one at startup from the CPU model and thread count (`--kernel` overrides). It uses a `clone()` + `futex()` thread pool, copies the weights interleaved across nodes on NUMA machines, and takes its default thread count from a container's CPU quota. See [AArch64 port](#build-run-and-test) and [AArch64 vs llama.cpp](#aarch64-vs-llamacpp).
2. A `--worker` mode on both engines: a framed protocol on stdin/stdout, specified in [aarch64/DESIGN.md](aarch64/DESIGN.md), "Worker mode".
3. A Go HTTP front end for either engine: OpenAI-compatible chat completions with SSE streaming, `/healthz`, `/readyz`, `/metrics`. See [server/README.md](server/README.md).
4. One `Dockerfile` that builds an `eval` image and a `server` image for linux/amd64 and linux/arm64, also as a single multi-arch tag. See [docker/README.md](docker/README.md).
5. AWS ECS task and service files for either architecture (untested templates). See [deploy/aws/README.md](deploy/aws/README.md).
6. The x86-64 engine (`01-qwen3-inference/`, `shared/`) from upstream, with three changes (and a Qwen3.5 build of it, `make inference MODEL_ARCH=qwen35`, from an upstream pull request, see [Qwen3.5](#qwen35)): on a CPU without AVX2, FMA or F16C it prints one error line and exits with status 4 instead of crashing; upstream's automatic thread count (one less than the CPUs in the affinity mask, at most 32) also respects a cgroup CPU quota; a model file whose shape the engine cannot run, or that is shorter than its header says, is rejected at load time with one error line and exit status 2 (the same check and text as the ARM engine).
7. Upstream's exporter (`scripts/export_weights.py`), extended: it reads sharded checkpoints (`model-0000N-of-0000M.safetensors`, with or without the index file), quantizes a block of rows at a time (peak RSS 148 MB on a full-size 4B checkpoint), and refuses models the format cannot hold, such as the untied LM head of Qwen3-8B and larger. Its output for Qwen3-0.6B is byte-identical to upstream's exporter (`make test-export`). It also writes `.asmbin` v3 for Qwen3.5, with the same shard and streaming support.

On AWS Graviton2 to Graviton5 the ARM engine decodes as fast as llama.cpp or faster at every thread count measured, on Qwen3-0.6B, 1.7B and 4B: level at one thread, 4-22% ahead at the best thread count on Graviton2-4 and 60-78% on Graviton5. Numbers and method: [AArch64 vs llama.cpp](#aarch64-vs-llamacpp). What was tested and what was not: [Verification](#verification).

With the worker mode, the CPU check, the quota cap and the model checks the x86 binary is 20,296 B, up from upstream's 15,064 B (its Qwen3.5 build: 24,336 B). The AArch64 fast binary is 37,352 B, the exact one 28,768 B; both read v1, v2 and v3 files.

### Supported models

Qwen3 dense text models with tied embeddings. All share the vocabulary (151,936), head_dim 128, RMSNorm eps 1e-6, RoPE theta 1e6 and SiLU; the engines read every dimension from the `.asmbin` header.

| Model | Shape (dim / hidden / layers / heads / KV heads) | `.asmbin` v2 (default) | v1 (`--scale-dtype fp32`) | Status |
|---|---|---:|---:|---|
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | 1024 / 3072 / 28 / 16 / 8 | 643,469,504 B | 680,718,528 B | verified on hardware (Graviton2-5, Apple M5, EPYC) |
| [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | 2048 / 6144 / 28 / 16 / 8 | 1,838,448,832 B | 1,945,977,024 B | verified on hardware with the real weights (Graviton2-5, Apple M5, EPYC) |
| [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | 2560 / 9728 / 36 / 32 / 8 | 4,284,422,336 B | 4,535,814,336 B | verified on hardware with the real weights (Graviton2-5, Apple M5, EPYC) |
| Qwen3-8B and larger | untied LM head | - | - | not supported: the exporter and the engines refuse them |

"Verified on synthetic shapes" means: random-weight models with the 1.7B and 4B structure at reduced width (36 layers, 32 query / 8 KV heads with a query width larger than `dim`, head_dim 128 with 28 layers, row lengths that are not multiples of 128), byte-identical between the x86 engine and ARM exact mode and across all ARM fast kernels and thread counts; a model file larger than 4 GiB with its tensors above the 2^32-byte mark; and a full-size random-weight Qwen3-4B checkpoint (three BF16 shards, 8 GB) exported to a 4,283,449,344-byte file (the real tokenizer makes it 4,284,422,336) that the x86 engine and ARM exact mode run to the same bytes, and every ARM fast kernel to the same bytes as each other. The real Qwen3-1.7B and Qwen3-4B weights were then run on hardware, see [AArch64 vs llama.cpp](#aarch64-vs-llamacpp) and [Verification](#verification); `scripts/verify_real_model.sh` is the procedure (prompts, hashes to compare between machines, optional comparison with llama.cpp).

Export a sharded checkpoint the same way as a single file (the directory holds `config.json`, `tokenizer.json` and `model-0000N-of-0000M.safetensors`; `model.safetensors.index.json` is used when present):

```bash
hf download Qwen/Qwen3-1.7B --include "*.json" "*.safetensors" --local-dir models/qwen3-1.7b-bf16
python3 scripts/export_weights.py --model-dir models/qwen3-1.7b-bf16 --out models/qwen3-1.7b-q8_0.asmbin
scripts/verify_real_model.sh -e build/a64/exact/asm-llm -m models/qwen3-1.7b-q8_0.asmbin   # hashes to compare with x86
```

Memory. The weights are mapped from the file and every page is read for each token, so the resident size is about the file size, plus the KV cache as the context fills (224 KiB per position for 0.6B and 1.7B, 288 KiB for 4B: 448, 448 and 576 MiB at the default `-c 2048`), plus a few MB. The ARM fast build adds the embedding once more (165, 331 and 413 MB) when it copies the weights (kernels `il16sdot` / `il8mmla`, or the NUMA copy, see [Kernel selection](#kernel-selection)). Estimates for a full context of 2048: Qwen3-0.6B 1.1 GB (1.3 GB with the copy; measured 631 / 849 MB with a short prompt), Qwen3-1.7B 2.3 GB (2.6 GB), Qwen3-4B 4.9 GB (5.3 GB). The exporter peaked at 148 MB RSS on a full-size random-weight 4B checkpoint (Qwen's real tokenizer adds some tens of MB) and needs the output's size in free disk.

#### Qwen3.5

| Model | Shape | `.asmbin` v3 | Status |
|---|---|---:|---|
| [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | dim 2048, hidden 6144, 24 layers: 6 x (3 Gated DeltaNet + 1 gated attention), vocabulary 248,320 | 2,015,746,176 B | real weights run on Graviton2-5 and an Apple M5 (ARM engine): golden token ids of the Hugging Face reference reproduced, same output on all five machines. Test suites and the x86 build: synthetic models only |
| Qwen3.5-4B | - | - | not examined |

Qwen3.5 is a different architecture: most layers are Gated DeltaNet (linear attention with a short causal convolution and a recurrent state per head), every fourth is full attention with a sigmoid output gate and RoPE on a quarter of each head, and the special tokens have other ids. The format (`.asmbin` v3: a 256-byte header and a per-layer descriptor table, [scripts/ASMBIN_V3.md](scripts/ASMBIN_V3.md)), the exporter support and the x86 implementation are an upstream pull request by tcsenpai, included here; upstream builds that x86 code only for its bare-metal OS. This repository adds:

- the same x86 code as a Linux binary, as the reference: `make inference MODEL_ARCH=qwen35` -> `build/asm-llm-qwen35` (reads v3 only; the default `build/asm-llm` is unchanged, byte for byte);
- v3 in the ARM engine: one binary for v1, v2 and v3. Exact mode is byte-identical with `build/asm-llm-qwen35`; fast mode uses the same five int8 kernels, the interleaved copy and the run-time kernel selection for every Q8_0 matrix of the new layers, and all kernels give the same bytes, with the NUMA copy on and off;
- the exporter's v3 writer with shards, streaming and refusals; load-time checks for v3 files in both Linux engines; worker mode and the HTTP front end for v3 models (the engine reports the model's template token ids);
- tests on synthetic Qwen3.5-shaped models, and a numpy reference of the model that reads the `.asmbin` file.

What was verified and what was not is listed under [Verification](#verification) and in [aarch64/DESIGN.md](aarch64/DESIGN.md), "Qwen3.5 (`.asmbin` v3)". The procedure used on the real weights:

```bash
hf download Qwen/Qwen3.5-2B --include "*.json" "*.safetensors" --local-dir models/qwen3.5-2b-bf16
make inference-a64-exact inference-a64
scripts/verify_qwen35_real.sh -e build/a64/exact/asm-llm -d models/qwen3.5-2b-bf16 -m models/qwen35-2b-q8_0-v3.asmbin
scripts/verify_qwen35_real.sh -e build/a64/asm-llm -m models/qwen35-2b-q8_0-v3.asmbin    # fast mode
```

`verify_qwen35_real.sh` exports the model, checks the prompt token ids, the generated ids and the first-token logits against `scripts/qwen35/golden_2b.json` (a Hugging Face float32 run recorded by the upstream author), and prints the hashes that must be equal between machines (exact mode on ARM and `build/asm-llm-qwen35` on x86; all fast kernels with each other).

Limits for Qwen3.5 files, checked at load like the Qwen3 ones below: the Gated DeltaNet kernels handle a head dim of 128, at most 32 heads, equal key and value head counts and a conv kernel of 4; rotary dims a multiple of 16; token ids and the sampling limit inside the vocabulary; every tensor of the layer table inside the file. The tokenizer has no regex pre-tokenizer (as for Qwen3, and as upstream): prompts where it matters, such as code and indentation, can tokenize differently from Hugging Face.

Limits checked when a model loads (both engines, one `error:` line and exit status 2): tied embeddings and the QK-norm flag present; `dim` and `hidden_dim` multiples of 32; head_dim a multiple of 32; `n_heads` a multiple of `n_kv_heads`; no matrix row longer than 16,384 values (`dim`, `hidden_dim`, `n_heads * head_dim`); at most 255 layers; a vocabulary that holds the Qwen3 special tokens; every tensor inside the file. The `.asmbin` header stores section offsets, the layer stride and the file size as 64-bit values, so files over 4 GiB need no format change (the Qwen3-4B v2 file is 10.5 MB under 2^32 bytes, its v1 file 240 MB over).

---

## Build, run and test

`aarch64/` ports `01-qwen3-inference` to pure A64 assembly: same `.asmbin` files, same CLI flags and `--chat` REPL, static zero-libc ELF. Design, kernel mapping and test details: [aarch64/DESIGN.md](aarch64/DESIGN.md).

- **CPU:** ARMv8.2-A with dotprod (`asimddp`) and LSE atomics (`atomics` in `/proc/cpuinfo`), e.g. AWS Graviton2 or newer, Apple Silicon under Linux. The binary checks at startup and exits with status 4 otherwise.
- **Build tools:** GNU `binutils` and `make` on an aarch64 host. To cross build on x86-64: `aarch64-linux-gnu-` binutils (Debian/Ubuntu `binutils-aarch64-linux-gnu`), plus `qemu-aarch64` (qemu-user) to run the binary and the tests. The sources also assemble with clang's integrated assembler (`make check-a64-clang`).
- **Tests:** `python3` and `numpy`; Go for the front-end tests.

### Build and run

On an x86-64 host the top-level targets build the x86 engine, as upstream. On an aarch64 host the same targets build the A64 engine:

```bash
make inference                     # x86-64 host: x86 engine; aarch64 host: A64 engine. -> build/asm-llm
./build/asm-llm -m models/qwen3-0.6b-q8_0.asmbin -p "Explain how a CPU cache works in 3 concise sentences." -n 64
make all                           # aarch64 host: project 01 only; 02 and 03 are x86-64 only and are skipped
```

Explicit A64 targets work on both hosts. On x86-64 they use `aarch64-linux-gnu-` binutils (`A64_PREFIX`), and the test targets run the binaries under `qemu-aarch64 -cpu max` (`A64_RUN`):

```bash
make inference-a64                 # -> build/a64/asm-llm (mode chosen by A64_EXACT, default fast)
make inference-a64-exact           # -> build/a64/exact/asm-llm
make inference-a64-fast            # -> build/a64/fast/asm-llm
qemu-aarch64 -cpu max build/a64/asm-llm -m models/qwen3-0.6b-q8_0.asmbin -p "Hello" -n 16   # on x86-64
```

The x86 engine can be built on an aarch64 host with x86-64 binutils, as the Dockerfile does: `make inference HOST_ARCH=x86_64 LD=x86_64-linux-gnu-ld` (needs `nasm` and `binutils-x86-64-linux-gnu`).

### Exact and fast mode

| Toggle | Architecture | Values |
|---|---|---|
| `FAST_Q8` | x86-64 | `1` (default): INT8xINT8 AVX2 kernel; `0`: FP32 activations |
| `A64_EXACT` | AArch64 | `0` (default): fast mode, kernel per `Q8_VARIANT` (default `rt`: chosen at startup; a number builds one fixed variant); `1`: exact mode |

Exact mode (`make inference-a64 A64_EXACT=1`) produces byte-identical output to the x86 `FAST_Q8=1` binary for the same model, prompt and seed. Fast mode sums the same integer block products in a different floating-point order, so its output differs from exact mode (logits within a derived error bound; greedy output can differ at near ties). Both modes give identical output at every thread count, and all fast kernels give identical output to each other.

### Kernel selection

The fast build picks its matmul kernel at startup from the CPU (MIDR_EL1, read from sysfs) and the thread count. The decode statistics line ends with `kernel=<name>`.

| CPU | AWS | kernel |
|---|---|---|
| Neoverse N1 | Graviton2 | `il16sdot` up to 16 threads, `r1legacy` above |
| Neoverse V1 | Graviton3 | `il16sdot` |
| Neoverse V2 | Graviton4 | `il16sdot` up to 8 threads, `il8mmla` above |
| Neoverse V3 | Graviton5 | `il16sdot` up to 4 threads, `r1none` above |
| Apple | - | `il16sdot` |
| any other / unreadable | - | `r2pf512` |

`--kernel <name>` forces one of `r1legacy`, `r1none`, `r2pf512`, `il16sdot`, `il8mmla`. `il8mmla` needs i8mm; without it `--kernel il8mmla` exits with status 4, and a table row that picks it gets `il16sdot`. The `il16sdot` and `il8mmla` kernels work on an interleaved copy of the weights made at load time.

On a machine with more than one NUMA node online, at 3 threads or more, the fast build copies the matmul weights into memory interleaved across the nodes and releases the file pages of the copied layer matrices (the embedding stays resident twice). `--numa-interleave=0` or `=1` overrides the automatic choice. Measured on Graviton5 (2 nodes), copy off / on: 104.2 / 119.6 tok/s at 3 threads, 129.8 / 147.0 at 4, 196.7 / 241.8 at 8, 191.2 / 320.4 at 16. Below 3 threads no copy is made by default: it costs 7% at one thread (49.7 / 46.1) and 6% at two (88.5 / 83.0).

### Thread count

Without `-t` (or with `-t 0`), both engines use upstream's automatic rule: one less than the usable CPU count, at least 1, at most 32. Usable CPUs are the CPUs in the process's affinity mask, capped by the CPU quota of its cgroup (found through `/proc/self/cgroup`, including quotas set on parent cgroups); the quota cap is this repository's addition. The server with `THREADS=0` passes the same count. So `docker run --cpus=4` gives 3 threads. `-t N` is clamped to [1, 64] on both, and the decode statistics line reports the pool size.

### Tests

On x86-64 the A64 tests run the A64 binaries under `qemu-aarch64` and record the x86 references first (`make <target>`):

- `test-kernels-a64`, `test-e2e-a64`: exact mode, byte comparison with the x86 engine.
- `test-fast-a64`: fast kernels against the exact one. `test-rt-a64`: every selectable kernel and the startup table.
- `test-numa-a64`, `test-rss-a64`: NUMA copy and released pages. `test-cpus-a64`: usable-CPU rule and quota parsing.
- `test-tp-stress-a64-all`: thread pool. `test-worker-a64`: worker protocol. `test-server`: HTTP front end with the A64 engine.
- `check-a64-clang`: every A64 source assembles with clang.
- `test-bigfile`: a model file larger than 4 GiB (sparse) on the x86 engine, exact mode and every fast kernel. `test-export`: the exporter on fabricated single-file and sharded checkpoints, byte-identical to upstream's exporter (Qwen3 and Qwen3.5).
- Qwen3.5 (`.asmbin` v3, synthetic models, x86 reference `build/asm-llm-qwen35`): `test-q35-e2e-a64` (exact mode, byte comparison), `test-q35-fast-a64`, `test-q35-rt-a64` (every kernel, with and without the NUMA copy), `test-q35-ref` (engines against the numpy reference), `test-q35-worker-a64`, `test-q35-server`; `test-q35-a64` runs the first five.

x86 targets: `make test-math` and `python3 scripts/test_math.py build/test_math` (math kernels), `make test-threads-x86` (automatic thread count with the quota cap), `make test-worker-x86` and `make test-server-x86` (worker protocol and front end with the x86 engine), `make test-q35-worker-x86` and `make test-q35-server-x86` (the same with the Qwen3.5 build and a v3 model).

Natively on an aarch64 host. The references can only be recorded on x86-64, so record them there and copy the tarball over:

```bash
make golden-pack                                          # x86-64: -> build/golden-a64.tar.gz
make test-a64-native GOLDEN=/path/to/golden-a64.tar.gz    # aarch64: every a64 suite, one PASS/FAIL/SKIP line each
```

`test-a64-native` unpacks the tarball into `build/golden-native/`, runs `test-kernels-a64`, `test-cpus-a64`, `test-e2e-a64`, `test-fast-a64`, `test-rt-a64`, `test-numa-a64`, `test-tune-a64`, `test-repack-e2e-a64`, `test-tp-stress-a64-all`, `test-worker-a64`, `test-rss-a64`, `test-server` (if Go is installed), `test-bigfile`, `test-export` (in a git checkout only) and the Qwen3.5 suites `test-q35-e2e-a64`, `test-q35-fast-a64`, `test-q35-rt-a64`, `test-q35-ref` (if numpy is installed), `test-q35-worker-a64` and `test-q35-server` (suite names `q35-e2e` ... `q35-server`; skipped with a tarball made before they existed), records nothing and exits non-zero if any suite fails (logs in `build/native-logs/`; `NATIVE_SUITES="e2e rt"` runs a subset). Checks that need qemu (the `-strace` trace of `set_mempolicy`, a `-cpu neoverse-n1` runner without i8mm) print `SKIP`; on a CPU without i8mm the `il8mmla` kernel and the smmla tunables are left out.

### Worker mode, server, images, AWS

`asm-llm --worker` (both engines) loads the model once and answers framed requests on stdin/stdout; the protocol is in [aarch64/DESIGN.md](aarch64/DESIGN.md), "Worker mode". The Go front end in [server/](server/README.md) supervises a worker and serves an OpenAI-compatible API on port 8080:

```bash
make server
build/server/server -engine build/asm-llm -model models/qwen3-0.6b-q8_0.asmbin
```

Prebuilt images (linux/amd64 and linux/arm64 under one tag, Qwen3-0.6B Q8_0 weights included):

```bash
docker run --rm -it ghcr.io/jpr5/llm.asm:eval-qwen3-0.6b                       # chat REPL
docker run --rm ghcr.io/jpr5/llm.asm:eval-qwen3-0.6b -p "Hello" -n 64           # one-shot
docker run --rm -p 8080:8080 ghcr.io/jpr5/llm.asm:server-qwen3-0.6b             # OpenAI-compatible server
```

Container images: one `Dockerfile` builds an `eval` image (REPL or one-shot) and a `server` image; linux/amd64 carries the x86 engine and linux/arm64 the A64 engine, also as one multi-arch tag (`make image-server-multi`). See [docker/README.md](docker/README.md). ECS task and service templates for Graviton or x86, not yet applied to an AWS account: [deploy/aws/README.md](deploy/aws/README.md).

### Verification

What was run, and where. The list describes the runs of 2026-11-29 on the code as it was before merging upstream 47808f6 (when the default was all usable CPUs). After merging upstream 47808f6 the same checks were repeated on the same machine types the same day: identical output hashes on Graviton2-5 and the EPYC, the native A64 suites on all four Gravitons and the M5, the x86 targets on the EPYC, and the quota checks. With upstream's rule a 400% quota now gives 3 threads (Graviton4: 100 tok/s) and the server passes `-t 3`; with no limit the engine picks 32 threads on a 64-vCPU Graviton (200 / 265 / 349 / 327 tok/s on Graviton2 / 3 / 4 / 5). One kernel-selection test case assumed `-t 0` meant one thread and failed on the Gravitons; it was a test fault, was fixed, and the fixed suite passed natively on the M5 only.

- Same output across machines: exact mode on Graviton2, 3, 4 and 5 and the x86 engine on an EPYC 9R14 (c7a), natively and inside the amd64 image, produce the same bytes on the real model at 1, 8 and 16 threads, greedy and with `--temp 0.8 --seed 7`.
- Fast mode: all five kernels, at 1, 8 and 64 threads, with the NUMA copy on and off, give identical bytes on every chip tested (30-36 combinations per chip).
- x86 references recorded on the EPYC instance match those recorded on the development host (all 246 stdout files, all 65 logit dumps, all models).
- `make test-a64-native` on Graviton2, 3, 4 and 5 (with `HOME` unset, as under cloud-init) and in the M5 Linux VM: all twelve suites pass (`kernels`, `cpus`, `e2e`, `fast`, `rt`, `numa`, `tune`, `repack-e2e`, `tp-stress`, `worker`, `rss`, `server`). On Graviton2 the `il8mmla` kernel and the smmla builds are skipped (no i8mm). The checks that need qemu (`-strace`, hiding i8mm) skip natively.
- x86 on the EPYC instance: `test-math`, `scripts/test_math.py`, `test-threads-x86`, `test-worker-x86` and `test-server-x86` pass. The server with the real model answers a chat completion, streams, and returns 400 on bad JSON.
- CPU quota: under `systemd-run --scope -p CPUQuota=400%` each Graviton picks 4 threads and runs at the `-t 4` speed (Graviton4: 128.6 vs 128.4 tok/s), and the server started the same way passes `-t 4`. The x86 engine under the same scope picks 4 threads. In containers: the arm64 eval image with `--cpus=4` picks 4 threads (M5), the amd64 eval image with `--cpus=1` picks 1, and the amd64 server image with `--cpus=4` passes `-t 4` (EPYC).
- NUMA rule as shipped, on Graviton5: no `set_mempolicy` call at 1 and 2 threads, two from 3 threads up (strace); 111 tok/s at 3 threads, 144 at 4, 242 at 8, 310 at 16.
- Images: built for both platforms with `docker buildx` on an Apple silicon Mac, and as one multi-arch OCI archive whose index lists linux/amd64 and linux/arm64. The amd64 eval and server images were loaded and run on the EPYC instance (uid 65532, read-only root filesystem, chat completion returns, health check healthy; eval output has the same sha256 as the native binaries). The arm64 images were run on the M5.
- CPUs without AVX2/FMA/F16C: the x86 engine exits with status 4 and one error line under qemu CPU models Westmere, SandyBridge and IvyBridge.

Comparisons against Python and PyTorch references are upstream's and are documented upstream. The checks here compare the engines with each other: the A64 exact mode and the x86 engine give byte-identical output, and fast mode is checked against exact mode.

Larger models, synthetic shapes, on the x86 development host (2 cores, AVX2; A64 under `qemu-aarch64`): every suite named in [Tests](#tests) passes with the 1.7B- and 4B-shaped synthetic models in the matrix, `test-bigfile` and `test-export` pass, and a full-size random-weight Qwen3-4B checkpoint (three BF16 shards) exports in 34 s with a peak RSS of 148 MB to a 4,283,449,344-byte file that the x86 engine and ARM exact mode run to the same bytes (and the five fast kernels and the NUMA copy to the same bytes as each other).

Larger models, real weights (2026-11-29): exact mode on Graviton2, 3, 4 and 5 and in the M5 Linux VM and the x86 engine on the EPYC give the same output for Qwen3-0.6B, 1.7B and 4B (48 tokens, 8 threads; exact mode also at 32 threads on the Gravitons). In fast mode every kernel, with the NUMA copy on and off, gives the same bytes as every other on each Graviton. The real Qwen3-4B v2 file is under 2^32 bytes, so files over 4 GiB are covered by `test-bigfile` only. The code as published was then checked once more on Graviton2, 3, 4 and 5 (c6g, c7g and c8g `.4xlarge`, c9g.16xlarge) and the EPYC: the same hashes for all three models, `make test-a64-native` with the `bigfile` suite added (thirteen suites pass; `export` needs a git checkout and is skipped from a source tarball), and on the EPYC the x86 targets plus the over-4-GiB file test for the x86 engine. `test-export` itself ran on the x86 development host only. After the interleaved copy got its scales inline, the result was checked again on Graviton2, 3, 4 and 5 (`.16xlarge`): for all three models every kernel at 1 and 32 threads, with the NUMA copy on and off, gives the bytes of the plain kernel (48-60 combinations per chip, none differing), exact mode gives the hashes recorded before, and the thirteen native suites pass. The kernel table was changed after that run, from its measurements, and the published code was then run on `.8xlarge` instances of the four generations: without `--kernel` the engine picks the table's kernel at 1, 4, 5, 8, 9, 16, 17 and 32 threads (the thresholds on each chip fall where the table puts them), runs at the forced kernel's speed, and gives the plain kernel's bytes on Qwen3-0.6B and 1.7B; the thirteen native suites pass there with the new table. On the M5 the published arm64 eval images for the three models give the native output hashes and pick `il16sdot`. The published amd64 images were pulled on the EPYC: the eval images give the native output hashes for the three models and the three server images each answered a chat completion (uid 65532, read-only root).

Qwen3.5 (`.asmbin` v3), 2026-11-29, test suites, on the x86 development host only (2 cores, AVX2; ARM binaries under `qemu-aarch64 -cpu max`), with synthetic random-weight models of four shapes (among them the Qwen3.5-2B layer pattern at a quarter of its width), fp16 and fp32 scales:

- ARM exact mode reproduces the x86 Qwen3.5 build byte for byte on 164 invocations (stdout, stderr, exit codes, logit dumps; chat sessions, thread counts 1 to 64, 27 broken model files).
- Fast mode: each of the five kernels and the default choice, with the NUMA copy off and on, gives the bytes of the plain V19 kernel on all 164 invocations; fast against exact is within the logit bound of the Qwen3 suites.
- The x86 engine, ARM exact and ARM fast agree with a numpy implementation of the model (`scripts/qwen35/ref_asmbin.py`) to 1e-5 of the logit range on prompts of every model (6e-8 to 1e-7 observed), and within the rounding-flip level on the others (details in DESIGN.md).
- The new math kernels (sigmoid gate, scaling, the causal conv step, the DeltaNet head update) are byte-identical between x86 and ARM on 1,020 golden-vector cases with zeros, denormals and other edge values.
- The exporter writes the same v3 bytes as the upstream exporter that defined the format, from a fabricated checkpoint, single file or shards.
- The worker protocol suite and the HTTP front end pass on v3 models with both engines.
- The Qwen3 suites still pass on the changed ARM code, and the default x86 binaries are unchanged, byte for byte.

Real Qwen3.5-2B weights on hardware, 2026-11-29, commit fcaed45 (the engine sources have not changed since):

- Apple M5 (Linux VM) and Graviton2, 3, 4 and 5 (c6g / c7g / c8g / c9g `.16xlarge`): `scripts/verify_qwen35_real.sh` passes all six checks in exact mode and in fast mode on each machine (prompt token ids, generated ids and the 16 step-by-step ids of `golden_2b.json`, the golden top-1, thread counts). The export is 2,015,746,176 bytes, sha256 `9cc4697b605aa5dcea5bb2a9cf1be22eee13eccfc12f87c00d897589e8b44e94`. The FINGERPRINT line is the same on the four Gravitons and the M5 (`8682a95ab8473ad552775b953f46c23b7490332c939fda80ccd1a055ab4c32b6`); on the M5 exact and fast mode give the same stdout hashes on the five prompts.
- On each Graviton every kernel at 1 and 32 threads, with the NUMA copy on and off, gives the plain kernel's bytes (16-20 combinations per chip, none differing). The Qwen3-0.6B hashes are unchanged.
- Decode speed, fast mode with the existing kernel table against llama.cpp (unsloth `Qwen3.5-2B-Q8_0.gguf`, `llama-bench`, median of 3), tok/s, ours / llama.cpp at 1 thread, 8 threads, and each side's best thread count:

| Machine | 1 thread | 8 threads | best (threads) |
|---|---|---|---|
| Graviton2 | 9.0 / 8.6 | 52.8 / 48.0 | 69.9 (32) / 64.1 (16) |
| Graviton3 | 13.5 / 12.7 | 74.2 / 67.3 | 107.4 (64) / 89.6 (32) |
| Graviton4 | 15.2 / 14.1 | 77.3 / 67.9 | 158.1 (32) / 130.9 (32) |
| Graviton5 | 16.9 / 16.1 | 83.6 / 65.3 | 112.2 (64) / 65.3 (8) |

  Ahead at all 28 points measured (7 thread counts on 4 chips). Apple M5: 34 / 100 / 113 / 124 tok/s at 1 / 4 / 8 / 12 threads; in a run interleaved with llama.cpp 32.2 / 96.8 / 112.6 / 120.1 against 24.9 / 66.0 / 102.0 / 94.3. One day, one instance per type.
- Peak RSS with a short prompt on Graviton2: 2.0 GB with `r1legacy`, 2.6 GB with a kernel that copies the weights.

The published Qwen3.5 code on hardware, 2026-11-30 (c6g / c7g / c8g / c9g `.4xlarge` and a c7a.4xlarge):

- `make test-a64-native` passes on Graviton2, 3, 4 and 5: the thirteen Qwen3 suites and the six Qwen3.5 suites (`export` is skipped from a source tarball; the `il8mmla` cases are skipped on Graviton2, which has no i8mm).
- `scripts/verify_qwen35_real.sh` passes again on the four Gravitons with the same FINGERPRINT.
- The server on the real Qwen3.5-2B model answers a single question and a multi-turn chat on each Graviton.
- x86 (EPYC): the x86 targets and the Qwen3.5 worker and server tests pass. The x86 Qwen3.5 Linux binary passes the six checks on the real weights, prints the same FINGERPRINT as the ARM machines, and its generated ids on the five prompts match the ARM results.

Not tested for Qwen3.5: the bare-metal Qwen3.5 kernel; a v3 file over 4 GiB; Qwen3.5-4B; `verify_export_qwen35.py` (the tensor-by-tensor check of the export).

Not tested:

- The ECS deployment in `deploy/aws/`: never applied to an AWS account.
- Real pre-AVX2 x86 hardware: the CPU check was only exercised under qemu.
- The amd64 image under x86 emulation on Apple silicon: with Docker Desktop the engine dies with SIGSEGV there. It runs on real x86.
- cgroup v1 hosts and machines with more than two NUMA nodes: covered by tests with fake directory trees only.
- Assemblers other than those used here: GNU binutils 2.41 and 2.42 and clang 18 for A64, nasm 2.16 for x86, and the Debian bookworm packages the Dockerfile installs.
- Benchmark repeatability across days and across instances of the same type: every number above is from one day and one instance per type.

---

## Upstream

The x86-64 engine, the `.asmbin` format, the exporter, the bare-metal OS, the trainer and phases 04 and 05 are the work of [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm) (MIT). Their sources are in this repository unchanged apart from the x86 engine and exporter changes listed above (the model checks are in `shared/transformer.asm`, which the bare-metal OS shares), and this repository follows upstream's `main`. Upstream keeps its `main` to x86-64 and asks for ports and wrappers to live in their own repositories ([CONTRIBUTING.md](CONTRIBUTING.md)), which is why the ARM64 engine, the server and the images live here.

For the bare-metal OS, the trainer, the hypervisor and eBPF work, their benchmarks and screenshots, see the upstream README and the per-phase READMEs below. The sizes and results in this table are upstream's claims for upstream's builds.

### Upstream phases

| Phase | Target | Size | Stack | Headline Result |
|---|---|---:|---|---|
| [`01`](01-qwen3-inference/) | [`01-qwen3-inference/`](01-qwen3-inference/) · `Qwen3-0.6B` static ELF | **15.1 KB** (`15,064 B`) | Pure x86-64 NASM | `126.8 tok/s` (40T), `+18%..+36%` vs `llama.cpp` CPU, `64/64` PyTorch parity |
| [`02`](02-baremetal-os/) | [`02-baremetal-os/`](02-baremetal-os/) · Bootable Bare-Metal OS | **25.4 KB** (`25,404 B`) | Pure x86-64 NASM | `74–94 ms` boot, `134.9 tok/s` KVM (16 vCPU), Proxmox `0 GB` disk (`55.4 tok/s`) |
| [`03`](03-minigpt-train/) | [`03-minigpt-train/`](03-minigpt-train/) · Mini-GPT Trainer + TUI | **33.9 KB** (`33,872 B`) | Pure x86-64 NASM | `27,662 tok/s`, `1.0000000000` grad cosine vs PyTorch, `80x24` Braille UI |
| [`04`](04-ring1-kernel-surgeon/) | [`04-ring1-kernel-surgeon/`](04-ring1-kernel-surgeon/) · Ring `-1` SVM Hypervisor | **75.4 KB** (`75,424 B`) | NASM + zero-libc C | MiniCPM5-2B live kernel crash patcher, `97.54%` pass@1 (`119/122`), `0%` dangerous |
| [`05`](05-ebpf-jev/) | [`05-ebpf-jev/`](05-ebpf-jev/) · Linux `6.12` eBPF LSM | **21.3 KB** (`21,280 B`) | eBPF C + INT8 RNN | `5.65 µs` median hook, `0` floats, `500/500` `0-LSB` parity, atomic hot-swap |

**License:** [MIT](LICENSE). Copyright for the upstream code stays with its authors.
