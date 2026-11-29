# llm.asm for ARM64 and x86-64

**Qwen3 inference in pure assembly, for AWS Graviton, Apple silicon and x86-64.** No libc, no runtime dependencies, one static binary of about 31 KB on ARM64. On Graviton it decodes faster than llama.cpp from 8 threads up.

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

Decode throughput in tok/s, `Qwen3-0.6B Q8_0`, this engine / llama.cpp. All benchmark numbers in this README were measured on 2026-11-29 on the code as it was before merging upstream 47808f6. Median of 3 interleaved rounds (5 on the M5). "best" is the highest median over the thread counts measured, with its thread count.

| Machine | CPU | 1 thread | 16 threads | best (threads) |
|---|---|---:|---:|---:|
| Graviton2 c6g.16xlarge | Neoverse N1 | 26.8 / 27.6 | 199.5 / 170.7 | 200.5 (32) / 172.9 (32) |
| Graviton3 c7g.16xlarge | Neoverse V1 | 37.9 / 40.2 | 224.4 / 217.5 | 266.9 (48) / 223.7 (32) |
| Graviton4 c8g.16xlarge | Neoverse V2 | 43.8 / 43.9 | 301.1 / 263.3 | 346.5 (32) / 280.5 (32) |
| Graviton5 c9g.16xlarge | Neoverse V3, 2 NUMA nodes | 49.9 / 50.3 | 321.8 / 193.8 | 321.8 (16) / 193.8 (16) |
| Apple M5 (Linux VM) | | 90.1 / 93.8 | n/a (12 threads: 325.3 / 242.6) | 325.3 (12) / 253.5 (8) |
| x86 c7a.4xlarge (original x86 engine) | AMD EPYC 9R14 | 40.6 / 32.1 | 103.4 / 104.3 | 113.0 (8) / 104.3 (16) |

From 8 threads up this engine is faster than llama.cpp on every Graviton generation. At the best thread count of each it is ahead by 16% (Graviton2), 19% (Graviton3), 24% (Graviton4) and 66% (Graviton5). On Graviton5 most of that gap is memory placement across the two NUMA nodes: llama.cpp started under `numactl --interleave=all` reached 284 tok/s at 16 threads in an earlier run the same day, against 319-322 for this engine. On the M5 the engine is 28% ahead at the best thread count. The x86 row is the original x86 engine on a newer EPYC than upstream's: 26% ahead at one thread, a tie at 16.

All thread counts, same measurement (this engine with the automatic kernel / llama.cpp):

| Threads | Graviton2 | Graviton3 | Graviton4 | Graviton5 | x86 c7a |
|---:|---:|---:|---:|---:|---:|
| 1 | 26.8 / 27.6 | 37.9 / 40.2 | 43.8 / 43.9 | 49.9 / 50.3 | 40.6 / 32.1 |
| 2 | 50.1 / 50.3 | 67.6 / 72.1 | 82.4 / 74.1 | 88.8 / 90.3 | 78.5 / 50.4 |
| 4 | 90.3 / 84.3 | 117.3 / 121.9 | 135.3 / 131.1 | 142.6 / 135.1 | 111.4 / 86.4 |
| 8 | 149.6 / 131.1 | 186.7 / 182.3 | 214.0 / 189.5 | 239.0 / 190.0 | 113.0 / 104.0 |
| 16 | 199.5 / 170.7 | 224.4 / 217.5 | 301.1 / 263.3 | 321.8 / 193.8 | 103.4 / 104.3 |
| 32 | 200.5 / 172.9 | 262.3 / 223.7 | 346.5 / 280.5 | 304.9 / 180.9 | |
| 48 | 197.2 / 158.2 | 266.9 / 214.9 | 312.7 / 253.8 | 271.1 / 167.3 | |
| 64 | 187.0 / 142.4 | 247.3 / 190.5 | 284.9 / 212.8 | 233.3 / 156.0 | |

Apple M5 (Linux VM): 4 threads 220.9 / 204.1, 8 threads 286.7 / 253.5, 12 threads 325.3 / 242.6.

### Larger models: Qwen3-1.7B and Qwen3-4B

Same method and date, real weights, Q8_0, this engine with the automatic kernel / llama.cpp, median of 3 rounds.

Qwen3-1.7B:

| Threads | Graviton2 | Graviton3 | Graviton4 | Graviton5 | x86 c7a | Apple M5 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10.0 / 10.1 | 11.5 / 14.5 | 14.3 / 15.0 | 16.9 / 18.5 | 14.2 / 11.4 | 27.5 / 30.0 |
| 4 | | | | | 37.8 / 34.7 | 76.3 / 79.1 |
| 8 | 60.6 / 54.9 | 65.7 / 76.6 | 83.0 / 74.3 | 97.3 / 73.1 | 39.4 / 39.7 | 114.3 / 107.3 |
| 12 | | | | | | 128.7 / 107.3 |
| 16 | 79.4 / 73.6 | 85.4 / 94.3 | 129.5 / 119.9 | 136.9 / 72.8 | 38.9 / 40.4 | |
| 32 | 79.3 / 75.6 | 101.7 / 104.8 | 161.2 / 152.7 | 133.8 / 73.7 | | |
| 48 | 78.8 / 73.5 | 112.8 / 110.6 | 153.5 / 145.9 | 130.1 / 74.1 | | |
| 64 | 78.3 / 70.3 | 117.3 / 105.8 | 147.4 / 134.6 | 126.7 / 75.7 | | |

Qwen3-4B:

| Threads | Graviton2 | Graviton3 | Graviton4 | Graviton5 | x86 c7a | Apple M5 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4.3 / 4.3 | 4.8 / 6.2 | 6.0 / 6.4 | 7.3 / 7.7 | 5.6 / 4.7 | 12.4 / 13.1 |
| 4 | | | | | 16.2 / 15.3 | 36.9 / 32.0 |
| 8 | 26.5 / 24.6 | 28.6 / 34.8 | 32.6 / 31.9 | 42.3 / 32.4 | 17.6 / 17.5 | 52.4 / 47.8 |
| 12 | | | | | | 57.4 / 48.8 |
| 16 | 36.0 / 33.9 | 38.9 / 43.4 | 57.6 / 55.3 | 62.0 / 31.5 | 17.6 / 17.7 | |
| 32 | 35.6 / 34.7 | 46.5 / 49.2 | 78.5 / 75.9 | 59.5 / 32.4 | | |
| 48 | 36.0 / 34.2 | 52.6 / 52.8 | 71.9 / 71.8 | 58.8 / 33.1 | | |
| 64 | 35.9 / 33.7 | 54.2 / 51.4 | 72.3 / 69.2 | 60.0 / 33.8 | | |

The lead is smaller than on Qwen3-0.6B. At the best thread count of each engine this one is ahead by 5% / 4% (1.7B / 4B) on Graviton2, 6% / 3% on Graviton3, 6% / 3% on Graviton4, 81% / 83% on Graviton5 (two NUMA nodes; llama.cpp was not run under `numactl` here) and 20% / 18% on the M5. On the EPYC the two are level from 8 threads up. llama.cpp is faster at one thread on every ARM machine, and on Graviton3 up to 32 threads (next section). The kernel table was tuned on Qwen3-0.6B and has not been retuned for the larger models.

Resident memory with a short prompt, measured on Graviton: Qwen3-1.7B 1.8 GB (2.2 GB with a kernel that copies the weights), Qwen3-4B 4.2 GB (4.7 GB).

### Method

- Date: 2026-11-29. Both engines built on the machine they ran on, the same day.
- This engine: `asm-llm -m qwen3-0.6b-q8_0.asmbin -p "Explain how a CPU cache works in 3 concise sentences." -n 64 -t N`. Greedy, fast mode, kernel chosen automatically at startup. Decode tok/s from the engine's statistics line; the engine reports 25 prompt tokens.
- llama.cpp: built from master with `-DGGML_NATIVE=ON -DGGML_OPENMP=OFF` and the GCC of Amazon Linux 2023, run as `llama-bench -m Qwen3-0.6B-Q8_0.gguf -ngl 0 -p 0 -n 64 -r 1 -t N`.
- The two engines alternate within each round; the table shows the median of 3 rounds.
- AWS: c6g, c7g, c8g and c9g `.16xlarge` (64 vCPU), us-west-2, Amazon Linux 2023, threads not pinned, nothing else running. x86: c7a.4xlarge (AMD EPYC 9R14, 16 vCPU).
- Apple M5: a MacBook running a Linux arm64 VM (Docker Desktop, 18 CPUs visible, container limited to 12), 5 rounds. llama.cpp built with `-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+i8mm`.

`make bench-a64` runs the same kind of interleaved sweep (see `scripts/bench_compare.sh`); its default prompt differs from the one above, set `PROMPT=...` in the environment and `BENCH_ROUNDS=3` to match.

### Where llama.cpp still wins, and other caveats

- One thread, on every ARM machine: by 3% on Graviton2, 6% on Graviton3, under 1% on Graviton4 and Graviton5, 4% on the M5.
- A few points at 2-4 threads: Graviton2 at 2 threads (50.1 vs 50.3), Graviton3 at 2 (67.6 vs 72.1) and 4 (117.3 vs 121.9), Graviton5 at 2 (88.8 vs 90.3).
- x86 at 16 threads is a tie (103.4 vs 104.3).
- Qwen3-1.7B and Qwen3-4B at one thread, on every ARM machine: by 1% and 0% on Graviton2, 26% and 29% on Graviton3, 5% and 7% on Graviton4, 9% and 5% on Graviton5, 9% and 6% on the M5.
- Graviton3 (Neoverse V1) with the larger models: llama.cpp leads up to 32 threads (1.7B at 8 threads: 65.7 vs 76.6; at 16: 85.4 vs 94.3), and this engine only passes it from 48 threads (1.7B) or 64 (4B). The cause is not known yet. It is not SVE: on a c7g.4xlarge, llama.cpp built without SVE, and without SVE and i8mm (checked in the disassembly), ran 1.7B at one thread at 13.1 and 13.3 tok/s against 13.4 for the native build and 10.5 for the best kernel here.
- The M5 numbers come from a Linux VM on a laptop with other work running. Treat them as indicative.
- On Graviton4 the five kernels are within run-to-run noise of each other, so the kernel table entry for it rests on small differences.
- llama.cpp was built without OpenMP. It also degrades badly when given more threads than cores (0.13 tok/s with 12 threads on 8 cores); that case is not in the table.
- Single day, one instance per type. An earlier run on another c8g host measured 42.3 tok/s at one thread for the kernel that gave 44.0 here.

---

## What is here

1. The ARM64 engine (`aarch64/`): Qwen3 Q8_0 inference for AArch64 Linux in pure A64 assembly (Qwen3-0.6B, and the larger tied-embedding models 1.7B and 4B, see [Supported models](#supported-models)). Exact mode (`A64_EXACT=1`) gives output byte-identical to the x86 engine. Fast mode (the default) has five int8 matmul kernels and picks one at startup from the CPU model and thread count (`--kernel` overrides). It uses a `clone()` + `futex()` thread pool, copies the weights interleaved across nodes on NUMA machines, and takes its default thread count from a container's CPU quota. See [AArch64 port](#build-run-and-test) and [AArch64 vs llama.cpp](#aarch64-vs-llamacpp).
2. A `--worker` mode on both engines: a framed protocol on stdin/stdout, specified in [aarch64/DESIGN.md](aarch64/DESIGN.md), "Worker mode".
3. A Go HTTP front end for either engine: OpenAI-compatible chat completions with SSE streaming, `/healthz`, `/readyz`, `/metrics`. See [server/README.md](server/README.md).
4. One `Dockerfile` that builds an `eval` image and a `server` image for linux/amd64 and linux/arm64, also as a single multi-arch tag. See [docker/README.md](docker/README.md).
5. AWS ECS task and service files for either architecture (untested templates). See [deploy/aws/README.md](deploy/aws/README.md).
6. The x86-64 engine (`01-qwen3-inference/`, `shared/`) from upstream, with three changes: on a CPU without AVX2, FMA or F16C it prints one error line and exits with status 4 instead of crashing; upstream's automatic thread count (one less than the CPUs in the affinity mask, at most 32) also respects a cgroup CPU quota; a model file whose shape the engine cannot run, or that is shorter than its header says, is rejected at load time with one error line and exit status 2 (the same check and text as the ARM engine).
7. Upstream's exporter (`scripts/export_weights.py`), extended: it reads sharded checkpoints (`model-0000N-of-0000M.safetensors`, with or without the index file), quantizes a block of rows at a time (peak RSS 148 MB on a full-size 4B checkpoint), and refuses models the format cannot hold, such as the untied LM head of Qwen3-8B and larger. Its output for Qwen3-0.6B is byte-identical to upstream's exporter (`make test-export`).

On AWS Graviton2 to Graviton5 the ARM engine decodes faster than llama.cpp from 8 threads up on every generation, by 16-24% at the best thread count on Graviton2-4 and by 66% on Graviton5. llama.cpp is still slightly faster at one thread. Numbers and method: [AArch64 vs llama.cpp](#aarch64-vs-llamacpp). What was tested and what was not: [Verification](#verification).

With the worker mode, the CPU check, the quota cap and the model checks the x86 binary is 20,296 B, up from upstream's 15,064 B. The AArch64 fast binary is 33,256 B, the exact one 24,240 B.

### Supported models

Qwen3 dense text models with tied embeddings. All share the vocabulary (151,936), head_dim 128, RMSNorm eps 1e-6, RoPE theta 1e6 and SiLU; the engines read every dimension from the `.asmbin` header.

| Model | Shape (dim / hidden / layers / heads / KV heads) | `.asmbin` v2 (default) | v1 (`--scale-dtype fp32`) | Status |
|---|---|---:|---:|---|
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | 1024 / 3072 / 28 / 16 / 8 | 643,469,504 B | 680,718,528 B | verified on hardware (Graviton2-5, Apple M5, EPYC) |
| [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | 2048 / 6144 / 28 / 16 / 8 | 1,838,448,832 B | 1,945,977,024 B | verified on hardware with the real weights (Graviton2-5, Apple M5, EPYC) |
| [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | 2560 / 9728 / 36 / 32 / 8 | 4,284,422,336 B | 4,535,814,336 B | verified on hardware with the real weights (Graviton2-5, Apple M5, EPYC) |
| Qwen3-8B and larger | untied LM head | - | - | not supported: the exporter and the engines refuse them |

"Verified on synthetic shapes" means: random-weight models with the 1.7B and 4B structure at reduced width (36 layers, 32 query / 8 KV heads with a query width larger than `dim`, head_dim 128 with 28 layers, row lengths that are not multiples of 128), byte-identical between the x86 engine and ARM exact mode and across all ARM fast kernels and thread counts; a model file larger than 4 GiB with its tensors above the 2^32-byte mark; and a full-size random-weight Qwen3-4B checkpoint (three BF16 shards, 8 GB) exported to a 4,283,449,344-byte file (the real tokenizer makes it 4,284,422,336) that the x86 engine and ARM exact mode run to the same bytes, and every ARM fast kernel to the same bytes as each other. The real Qwen3-1.7B and Qwen3-4B weights were then run on hardware, see [Larger models](#larger-models-qwen3-17b-and-qwen3-4b) and [Verification](#verification); `scripts/verify_real_model.sh` is the procedure (prompts, hashes to compare between machines, optional comparison with llama.cpp).

Export a sharded checkpoint the same way as a single file (the directory holds `config.json`, `tokenizer.json` and `model-0000N-of-0000M.safetensors`; `model.safetensors.index.json` is used when present):

```bash
hf download Qwen/Qwen3-1.7B --include "*.json" "*.safetensors" --local-dir models/qwen3-1.7b-bf16
python3 scripts/export_weights.py --model-dir models/qwen3-1.7b-bf16 --out models/qwen3-1.7b-q8_0.asmbin
scripts/verify_real_model.sh -e build/a64/exact/asm-llm -m models/qwen3-1.7b-q8_0.asmbin   # hashes to compare with x86
```

Memory. The weights are mapped from the file and every page is read for each token, so the resident size is about the file size, plus the KV cache as the context fills (224 KiB per position for 0.6B and 1.7B, 288 KiB for 4B: 448, 448 and 576 MiB at the default `-c 2048`), plus a few MB. The ARM fast build adds the embedding once more (165, 331 and 413 MB) when it copies the weights (kernels `il16sdot` / `il8mmla`, or the NUMA copy, see [Kernel selection](#kernel-selection)). Estimates for a full context of 2048: Qwen3-0.6B 1.1 GB (1.3 GB with the copy; measured 631 / 849 MB with a short prompt), Qwen3-1.7B 2.3 GB (2.6 GB), Qwen3-4B 4.9 GB (5.3 GB). The exporter peaked at 148 MB RSS on a full-size random-weight 4B checkpoint (Qwen's real tokenizer adds some tens of MB) and needs the output's size in free disk.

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
| Neoverse N1 | Graviton2 | `r1legacy` |
| Neoverse V1 | Graviton3 | `il16sdot` up to 8 threads, `r2pf512` above |
| Neoverse V2 | Graviton4 | `il8mmla` |
| Neoverse V3 | Graviton5 | `il16sdot` up to 2 threads, `r1none` above |
| Apple, or any other / unreadable | - | `r2pf512` |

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
- `test-bigfile`: a model file larger than 4 GiB (sparse) on the x86 engine, exact mode and every fast kernel. `test-export`: the exporter on fabricated single-file and sharded checkpoints, byte-identical to upstream's exporter.

x86 targets: `make test-math` and `python3 scripts/test_math.py build/test_math` (math kernels), `make test-threads-x86` (automatic thread count with the quota cap), `make test-worker-x86` and `make test-server-x86` (worker protocol and front end with the x86 engine).

Natively on an aarch64 host. The references can only be recorded on x86-64, so record them there and copy the tarball over:

```bash
make golden-pack                                          # x86-64: -> build/golden-a64.tar.gz
make test-a64-native GOLDEN=/path/to/golden-a64.tar.gz    # aarch64: every a64 suite, one PASS/FAIL/SKIP line each
```

`test-a64-native` unpacks the tarball into `build/golden-native/`, runs `test-kernels-a64`, `test-cpus-a64`, `test-e2e-a64`, `test-fast-a64`, `test-rt-a64`, `test-numa-a64`, `test-tune-a64`, `test-repack-e2e-a64`, `test-tp-stress-a64-all`, `test-worker-a64`, `test-rss-a64`, `test-server` (if Go is installed), `test-bigfile` and `test-export` (in a git checkout only), records nothing and exits non-zero if any suite fails (logs in `build/native-logs/`; `NATIVE_SUITES="e2e rt"` runs a subset). Checks that need qemu (the `-strace` trace of `set_mempolicy`, a `-cpu neoverse-n1` runner without i8mm) print `SKIP`; on a CPU without i8mm the `il8mmla` kernel and the smmla tunables are left out.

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

Larger models, real weights (2026-11-29): exact mode on Graviton2, 3, 4 and 5 and in the M5 Linux VM and the x86 engine on the EPYC give the same output for Qwen3-0.6B, 1.7B and 4B (48 tokens, 8 threads; exact mode also at 32 threads on the Gravitons). In fast mode every kernel, with the NUMA copy on and off, gives the same bytes as every other on each Graviton. The real Qwen3-4B v2 file is under 2^32 bytes, so files over 4 GiB are covered by `test-bigfile` only. The code as published was then checked once more on Graviton2, 3, 4 and 5 (c6g, c7g and c8g `.4xlarge`, c9g.16xlarge) and the EPYC: the same hashes for all three models, `make test-a64-native` with the `bigfile` suite added (thirteen suites pass; `export` needs a git checkout and is skipped from a source tarball), and on the EPYC the x86 targets plus the over-4-GiB file test for the x86 engine. `test-export` itself ran on the x86 development host only.

Not tested:

- The ECS deployment in `deploy/aws/`: never applied to an AWS account.
- Real pre-AVX2 x86 hardware: the CPU check was only exercised under qemu.
- The amd64 half of the published images as pulled from the registry. The arm64 eval and server images were pulled and run on the M5 (same output hash as the local build); the amd64 images tested on the EPYC were the same Dockerfile built and loaded locally.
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
