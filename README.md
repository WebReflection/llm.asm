# llm.asm

**Three complete LLM projects written in 100% pure x86-64 NASM assembly.**
Zero C, zero C++, zero Rust, zero libc, zero libm, zero runtime dependencies.

Assembled directly with `nasm` and linked with `ld`. Every math kernel (`expf`, `sincosf`, `RMSNorm`, `RoPE`, `SiLU`, `Softmax`), AVX2+FMA+F16C GEMM/GEMV engine, BPE tokenizer, `clone()`/`futex()` thread pool, bare-metal SMP kernel, analytical backward pass, AdamW optimizer, and live Unicode Braille TUI is hand-written x86-64 assembly (`17,252` lines total across all three projects).

## This fork

This repository is a fork of [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm). The text about projects 01-05 and the x86 benchmark below is upstream's. This fork adds:

1. An AArch64 Linux port of project 01 (Qwen3-0.6B Q8_0 inference) in pure A64 assembly. Exact mode (`A64_EXACT=1`) gives output byte-identical to the x86 engine. Fast mode (the default) has five int8 matmul kernels and picks one at startup from the CPU model and thread count (`--kernel` overrides). It uses a `clone()` + `futex()` thread pool, copies the weights interleaved across nodes on NUMA machines, and takes its default thread count from a container's CPU quota. See [AArch64 port](#aarch64-arm64-linux-port-of-project-01) and [AArch64 vs llama.cpp](#aarch64-vs-llamacpp).
2. A `--worker` mode on both the x86 and the ARM engine: a framed protocol on stdin/stdout, specified in [aarch64/DESIGN.md](aarch64/DESIGN.md), "Worker mode".
3. A Go HTTP front end for either engine: OpenAI-compatible chat completions with SSE streaming, `/healthz`, `/readyz`, `/metrics`. See [server/README.md](server/README.md).
4. One `Dockerfile` that builds an `eval` image and a `server` image for linux/amd64 and linux/arm64, also as a single multi-arch tag. See [docker/README.md](docker/README.md).
5. AWS ECS task and service files for either architecture (untested templates). See [deploy/aws/README.md](deploy/aws/README.md).
6. x86 engine changes: on a CPU without AVX2, FMA or F16C it prints one error line and exits with status 4 instead of crashing; without `-t` it uses the usable CPU count (affinity mask capped by a cgroup CPU quota, at most 32) instead of a fixed 32.

On AWS Graviton2 to Graviton5 the ARM engine decodes faster than llama.cpp from 8 threads up on every generation, by 16-24% at the best thread count on Graviton2-4 and by 66% on Graviton5. llama.cpp is still slightly faster at one thread. Numbers and method: [AArch64 vs llama.cpp](#aarch64-vs-llamacpp). What was tested and what was not: [Verification](#verification-this-fork).

With the worker mode and the CPU check the x86 binary is 18,728 B, up from upstream's 14,712 B. The AArch64 fast binary is about 31 KB.

## The Projects

| Project | Binary | Size | Deps | Key Numbers |
|---|---|---:|---:|---|
| **[01-qwen3-inference/](01-qwen3-inference/)** | `build/asm-llm` | **14,712 B** *(14,008 B `FAST_Q8=0`; 18,728 B in this fork)* | **0** | Pure x86-64 NASM static Linux ELF running `Qwen/Qwen3-0.6B` (Q8_0, built-in BPE tokenizer, GQA + QK-Norm + RoPE + SwiGLU, single-shot & `--chat` multi-turn KV-cache REPL). **`FAST_Q8=1` (default):** **126.8 tok/s** decode at 40T (**20.7 tok/s** at 1T), **+18% to +36% faster than `llama.cpp` CPU (`Q8_0`) across 1..40T**, **`0.99965`** cosine & **64/64** exact greedy tokens vs PyTorch FP32. |
| **[02-baremetal-os/](02-baremetal-os/)** | `build/asm-llm-os.elf` | **24,252 B** *(23,612 B `FAST_Q8=0`)* | **0** | Pure x86-64 NASM bootable bare-metal `Qwen3-0.6B` OS with no Linux or Windows. Multiboot 1 -> Long Mode -> AVX2/FMA/F16C -> ACPI/APIC SMP -> VGA + PS/2 + COM1 multi-turn KV-cache chat (`/clear`, `/think`, `/bench`). **74–94 ms** boot, **134.9 tok/s** KVM EPYC (**23.7 tok/s** 1 vCPU, **136.6 tok/s** peak), **55.4 tok/s** live on Proxmox Xeon E5-2670 v3 with **0 GB** disk. |
| **[03-minigpt-train/](03-minigpt-train/)** | `build/asm-gpt-train` | **32,944 B** | **0** | Pure x86-64 NASM FP32 Mini-GPT trainer and sampler. Register-blocked `6x16` AVX2+FMA SGEMM, full analytical backward pass (**`1.0000000000`** cosine across all 21 gradient tensors vs PyTorch CPU), decoupled AdamW, **27,662 train tok/s**, live 80x24 Braille TUI, `val_loss 4.19 -> 1.51` on TinyShakespeare in 4 min. |
| **[04-ring1-kernel-surgeon/](04-ring1-kernel-surgeon/)** | `04-ring1-kernel-surgeon/build/surgeon.elf` | **75,424 B** | **0** *(freestanding NASM + zero-libc C)* | Bare-metal Type-1 AMD SVM hypervisor (`Ring -1`) running beneath unmodified Linux `5.15` (`Ring 0`) with an embedded **MiniCPM5-2B `Q4_K_M`** engine across 24 LAPIC SMP cores, NPT memory isolation, live `efifb` HUD, static x86-64 patch validator, and single-level KVM verifier RL. **97.54% pass@1** (`119/122` unseen test scenarios, `0%` dangerous continues) vs **16.39%** base. |
| **[05-ebpf-jev/](05-ebpf-jev/)** | `05-ebpf-jev/ml/out/ebpf_jev_model.bin` | **21,280 B** *(INT8 weights)* | **0** *(in-kernel eBPF LSM)* | Fixed-point INT8 recurrent decision model (`64 -> 64 -> 4` + FNV-1a 3-gram embeddings) running directly inside four Linux `6.12.118` eBPF LSM hooks (`21,457` verified insns / 1M limit, `0` floats, `0` tail calls, `0` userspace RTT). Carries 32-byte `h[32]` state in `BPF_MAP_TYPE_TASK_STORAGE` across `fork()`/`execve()`, blocks secret exfiltration with `-EPERM` at **5.65 µs** median hook latency (**12.25 µs** p99), **0** false denies / 1,000 across 3,840 unseen workflows (**75%** strict-gate recall vs **50%** stateless, **0.947** evasion F1), **500/500** `0-LSB` parity, and live atomic weight hot-swap. |

---

## Head-to-Head CPU Decode Benchmark: `llm.asm` vs `llama.cpp` (`Qwen3-0.6B Q8_0`)

Measured on the same machine (**AMD EPYC 7642**, 47C online, 256 MiB L3, DDR4, CPU-only `-ngl 0`), same model (`Qwen3-0.6B Q8_0`: `613.66 MiB` `.asmbin` v2 FP16-scale vs `604.15 MiB` GGUF `Q8_0`), `34` prompt tokens / `64` generated tokens, `3`-run average:

| Threads | `llm.asm` (`FAST_Q8=0`, FP32 act) | `llama.cpp` (`Q8_0`, `-ngl 0`) | **`llm.asm` (`FAST_Q8=1`, 14.7 KB)** | **vs `llama.cpp`** | **Bare-Metal OS KVM (`FAST_Q8=1`)** |
|---:|---:|---:|---:|---:|---:|
| **1** | 7.18 tok/s | 16.63 tok/s | **20.70 tok/s** | **1.24x (+24.5%)** | **23.67 tok/s** |
| **4** | 28.12 tok/s | 51.08 tok/s | **69.24 tok/s** | **1.36x (+35.6%)** | **78.89 tok/s** |
| **8** | 53.09 tok/s | 80.79 tok/s | **103.64 tok/s** | **1.28x (+28.3%)** | **118.08 tok/s** |
| **16** | 77.50 tok/s | 103.03 tok/s | **121.86 tok/s** | **1.18x (+18.3%)** | **134.94 tok/s** |
| **24** | 91.88 tok/s | 104.11 tok/s | **123.72 tok/s** | **1.19x (+18.8%)** | **132.90 tok/s** |
| **32** | 96.63 tok/s | 103.82 tok/s | **122.51 tok/s** | **1.18x (+18.0%)** | **133.75 tok/s** |
| **40** | 98.50 tok/s | 105.08 tok/s | **125.86 tok/s** *(peak 126.81)* | **1.20x (+19.8%)** | — |

*(Note: `llama.cpp` uses batched GEMM for prompt prefill `pp34`, whereas `llm.asm` runs token-by-token GEMV. For autoregressive decode `tg64`, `llm.asm` (`FAST_Q8=1`) combines INT8xINT8 AVX2 `vpmaddubsw`/`vpmaddwd`, `.asmbin` v2 FP16 block scales (`F16C vcvtph2ps`), monotonic next-row prefetch, contiguous head-major KV-cache, and parallel GQA attention — beating `llama.cpp` by +18%..+36% across 1..40 threads while producing bit-exact deterministic outputs across all thread counts. The bare-metal OS gains another ~10% from 2 MiB huge-page identity mapping.)*

---

## AArch64 vs llama.cpp

*(This fork.)* Decode throughput in tok/s, `Qwen3-0.6B Q8_0`, this engine / llama.cpp. Median of 3 interleaved rounds (5 on the M5). "best" is the highest median over the thread counts measured, with its thread count.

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
- The M5 numbers come from a Linux VM on a laptop with other work running. Treat them as indicative.
- On Graviton4 the five kernels are within run-to-run noise of each other, so the kernel table entry for it rests on small differences.
- llama.cpp was built without OpenMP. It also degrades badly when given more threads than cores (0.13 tok/s with 12 threads on 8 cores); that case is not in the table.
- Single day, one instance per type. An earlier run on another c8g host measured 42.3 tok/s at one thread for the kernel that gave 44.0 here.

---

## Live Output & Visual Proof

### Phase 2: Booting Qwen3-0.6B Directly on Bare Metal (QEMU KVM, 16 vCPUs)

![Bare-Metal Qwen3-0.6B OS VGA Console](assets/baremetal-vga.png)

### Phase 2: Running Live on a Proxmox VE VM (0 GB Disk, Intel Xeon E5-2670 v3, 12 Cores)

![Running on Real Proxmox VE VM (0 GB Disk, Intel Xeon KVM)](assets/proxmox-vm250-vga.png)

### Phase 3: Pure-Assembly Live 80x24 UTF-8 Braille TUI (`build/asm-gpt-train`)

```text
╭──────────────────────────────────────────────────────────────────────────────╮
│ asm-gpt-train │ 100% Pure x86-64 Assembly (Zero libc, AVX2+FMA)              │
│ L=6 D=192 H=6 FF=512 V=65 │ params=2681664 │ B=16 T=128 │ threads=20         │
├──────────────────────────────────────────────────────────────────────────────┤
│ Loss Curve (0..400)    ⣿⣿⣿ train   ◆ val    best_val=1.8399                  │
│ 4.34 ┤◆   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·  │
│      │⡇                                                                      │
│ 3.61 ┤⢱   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·  │
│      │ ⢱                                                                     │
│ 2.87 ┤· ⠣⣀·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·  │
│      │    ⠑⠢⠤⣀◆                                                              │
│ 2.14 ┤·   ·   ·⠉⠉⠑⠒⠒⠢⠤⠤◆⠤⣀⣀⣀⡀⣀⣀◆  ·   · ◆ ·   ·   ·   ·   ·   ·   ·   ·   ·  │
│      │                      ⠈  ⠉⠉⠉⠊⠉⠊⠒⠊⠒⠊⠒⠔⠒⠢⠤⠤⠔⠢◆⠤⠤⠤⢄⣀⣀⢄◆⣀⣀⣀⣀⡀⣀⣀⢀◆⡀ ⡀⢀   ⣀◆ │
│ 1.40 ┤·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ⠈  ⠁⠁⠈⠉⠈⠁⠉⠉⠉·⠈ │
│      └step 0 ───────────────────────── 200 ────────────────────────── 400    │
├──────────────────────────────────────────────────────────────────────────────┤
│ Step 400/400 [████████████████████████████] 100% │ elapsed 35.2s             │
│ loss=1.6604  val=1.8399  best=1.8399  gnorm=0.53  lr=0.000200  25470 tok/s   │
├─ Live Sample (step 400) ─────────────────────────────────────────────────────┤
│ ROMEO:                                                                       │
│ Nay, to lond, in if as my kears, some with death.                            │
│                                                                              │
│ DUKE VINCENTIO:                                                              │
╰──────────────────────────────────────────────────────────────────────────────╯
```

---

## Quick Start

Clone the repo and build everything with `make all`:

```bash
git clone https://github.com/alesha-pro/llm.asm.git
cd llm.asm
make all
```

### 1. Run Qwen3-0.6B Inference in 19 KB (`01-qwen3-inference/`)

```bash
# Export compact .asmbin v2 (FP16 block scales, 613.66 MiB; or --scale-dtype fp32 for legacy v1)
python3 scripts/export_weights.py --model-dir models/qwen3-0.6b-bf16 --out models/qwen3-0.6b-q8_0.asmbin --scale-dtype fp16
# Build with FAST_Q8=1 (default: INT8xINT8 AVX2 + parallel GQA) or FAST_Q8=0 (exact FP32 activations)
make inference FAST_Q8=1
./build/asm-llm -m models/qwen3-0.6b-q8_0.asmbin -p "Explain how a CPU cache works in 3 concise sentences." -n 128 -t 16
# Or start an interactive multi-turn chat preserving the KV-cache across turns:
./build/asm-llm -m models/qwen3-0.6b-q8_0.asmbin --chat -t 16
```

Full step-by-step setup, model download, CLI flags, and benchmarks: **[01-qwen3-inference/README.md](01-qwen3-inference/README.md)**.

### 2. Boot Bare-Metal Qwen3-0.6B OS in 24 KB (`02-baremetal-os/`)

```bash
make os FAST_Q8=1
make os-run MODEL=models/qwen3-0.6b-q8_0.asmbin SMP=16
# Or build a bootable BIOS+UEFI ISO for QEMU / Proxmox VE:
make os-iso MODEL=models/qwen3-0.6b-q8_0.asmbin
```

Full QEMU KVM, bootable ISO, and 0 GB disk Proxmox VE deployment guide: **[02-baremetal-os/README.md](02-baremetal-os/README.md)**.

### 3. Train Mini-GPT from Scratch in 32 KB (`03-minigpt-train/`)

Zero Python required to train or run inference:

```bash
mkdir -p data checkpoints && curl -fsSL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o data/tinyshakespeare.txt
make train
./build/asm-gpt-train --data data/tinyshakespeare.txt --steps 400 --seq 128 -t 16 --save checkpoints/shakespeare.ckpt
```

Full training, live Braille TUI, checkpoint chat loop, and PyTorch gradient check guide: **[03-minigpt-train/README.md](03-minigpt-train/README.md)**.

### 4. Live-Patch Linux Ring 0 Crashes from Ring `-1` (`04-ring1-kernel-surgeon/`)

```bash
cd 04-ring1-kernel-surgeon
make hv                                # Build 75 KB freestanding Ring -1 AMD SVM hypervisor (surgeon.elf)
python3 verifier/kvm_verifier.py --selftest
```

Full architecture, QEMU nested-SVM + VNC demo, SFT/GRPO training, and KVM verifier guide: **[04-ring1-kernel-surgeon/README.md](04-ring1-kernel-surgeon/README.md)**.

---

## AArch64 (ARM64) Linux Port of Project 01

*(This fork.)* `aarch64/` ports `01-qwen3-inference` to pure A64 assembly: same `.asmbin` files, same CLI flags and `--chat` REPL, static zero-libc ELF. Design, kernel mapping and test details: [aarch64/DESIGN.md](aarch64/DESIGN.md).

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

Without `-t`, both engines use the usable CPU count: the CPUs in the process's affinity mask, capped by the CPU quota of its cgroup (found through `/proc/self/cgroup`, including quotas set on parent cgroups). The A64 engine clamps this to [1, 64], the x86 engine to [1, 32]. So `docker run --cpus=4` gives 4 threads. `-t N` is used as given (clamped to [1, 64]) on both.

### Tests

On x86-64 the A64 tests run the A64 binaries under `qemu-aarch64` and record the x86 references first (`make <target>`):

- `test-kernels-a64`, `test-e2e-a64`: exact mode, byte comparison with the x86 engine.
- `test-fast-a64`: fast kernels against the exact one. `test-rt-a64`: every selectable kernel and the startup table.
- `test-numa-a64`, `test-rss-a64`: NUMA copy and released pages. `test-cpus-a64`: usable-CPU rule and quota parsing.
- `test-tp-stress-a64-all`: thread pool. `test-worker-a64`: worker protocol. `test-server`: HTTP front end with the A64 engine.
- `check-a64-clang`: every A64 source assembles with clang.

x86 targets: `make test-math` and `python3 scripts/test_math.py build/test_math` (math kernels), `make test-worker-x86` and `make test-server-x86` (worker protocol and front end with the x86 engine).

Natively on an aarch64 host. The references can only be recorded on x86-64, so record them there and copy the tarball over:

```bash
make golden-pack                                          # x86-64: -> build/golden-a64.tar.gz
make test-a64-native GOLDEN=/path/to/golden-a64.tar.gz    # aarch64: every a64 suite, one PASS/FAIL/SKIP line each
```

`test-a64-native` unpacks the tarball into `build/golden-native/`, runs `test-kernels-a64`, `test-cpus-a64`, `test-e2e-a64`, `test-fast-a64`, `test-rt-a64`, `test-numa-a64`, `test-tune-a64`, `test-repack-e2e-a64`, `test-tp-stress-a64-all`, `test-worker-a64`, `test-rss-a64` and `test-server` (if Go is installed), records nothing and exits non-zero if any suite fails (logs in `build/native-logs/`; `NATIVE_SUITES="e2e rt"` runs a subset). Checks that need qemu (the `-strace` trace of `set_mempolicy`, a `-cpu neoverse-n1` runner without i8mm) print `SKIP`; on a CPU without i8mm the `il8mmla` kernel and the smmla tunables are left out.

### Worker mode, server, images, AWS

`asm-llm --worker` (both engines) loads the model once and answers framed requests on stdin/stdout; the protocol is in [aarch64/DESIGN.md](aarch64/DESIGN.md), "Worker mode". The Go front end in [server/](server/README.md) supervises a worker and serves an OpenAI-compatible API on port 8080:

```bash
make server
build/server/server -engine build/asm-llm -model models/qwen3-0.6b-q8_0.asmbin
```

Container images: one `Dockerfile` builds an `eval` image (REPL or one-shot) and a `server` image; linux/amd64 carries the x86 engine and linux/arm64 the A64 engine, also as one multi-arch tag (`make image-server-multi`). See [docker/README.md](docker/README.md). ECS task and service templates for Graviton or x86, not yet applied to an AWS account: [deploy/aws/README.md](deploy/aws/README.md).

### Verification (this fork)

What was run, and where:

- Same output across machines: exact mode on Graviton2, 3, 4 and 5 and the x86 engine on an EPYC 9R14 (c7a), natively and inside the amd64 image, produce the same bytes on the real model at 1, 8 and 16 threads, greedy and with `--temp 0.8 --seed 7`.
- Fast mode: all five kernels, at 1, 8 and 64 threads, with the NUMA copy on and off, give identical bytes on every chip tested (30-36 combinations per chip).
- x86 references recorded on the EPYC instance match those recorded on the development host (all 246 stdout files, all 65 logit dumps, all models).
- `make test-a64-native` on Graviton2, 3, 4 and 5 (with `HOME` unset, as under cloud-init) and in the M5 Linux VM: all twelve suites pass (`kernels`, `cpus`, `e2e`, `fast`, `rt`, `numa`, `tune`, `repack-e2e`, `tp-stress`, `worker`, `rss`, `server`). On Graviton2 the `il8mmla` kernel and the smmla builds are skipped (no i8mm). The checks that need qemu (`-strace`, hiding i8mm) skip natively.
- x86 on the EPYC instance: `test-math`, `scripts/test_math.py`, `test-threads-x86`, `test-worker-x86` and `test-server-x86` pass. The server with the real model answers a chat completion, streams, and returns 400 on bad JSON.
- CPU quota: under `systemd-run --scope -p CPUQuota=400%` each Graviton picks 4 threads and runs at the `-t 4` speed (Graviton4: 128.6 vs 128.4 tok/s), and the server started the same way passes `-t 4`. The x86 engine under the same scope picks 4 threads. In containers: the arm64 eval image with `--cpus=4` picks 4 threads (M5), the amd64 eval image with `--cpus=1` picks 1, and the amd64 server image with `--cpus=4` passes `-t 4` (EPYC).
- NUMA rule as shipped, on Graviton5: no `set_mempolicy` call at 1 and 2 threads, two from 3 threads up (strace); 111 tok/s at 3 threads, 144 at 4, 242 at 8, 310 at 16.
- Images: built for both platforms with `docker buildx` on an Apple silicon Mac, and as one multi-arch OCI archive whose index lists linux/amd64 and linux/arm64. The amd64 eval and server images were loaded and run on the EPYC instance (uid 65532, read-only root filesystem, chat completion returns, health check healthy; eval output has the same sha256 as the native binaries). The arm64 images were run on the M5.
- CPUs without AVX2/FMA/F16C: the x86 engine exits with status 4 and one error line under qemu CPU models Westmere, SandyBridge and IvyBridge.

The comparisons against Python and PyTorch references in the sections above are upstream's. This fork's checks compare the engines with each other: the A64 exact mode and the x86 engine give byte-identical output, and fast mode is checked against exact mode.

Not tested:

- The ECS deployment in `deploy/aws/`: never applied to an AWS account.
- Real pre-AVX2 x86 hardware: the CPU check was only exercised under qemu.
- Pushing a multi-arch image to a registry (`make image-server-multi` / `image-eval-multi` without `OCI_OUT`).
- The amd64 image under x86 emulation on Apple silicon: with Docker Desktop the engine dies with SIGSEGV there. It runs on real x86.
- cgroup v1 hosts and machines with more than two NUMA nodes: covered by tests with fake directory trees only.
- Assemblers other than those used here: GNU binutils 2.41 and 2.42 and clang 18 for A64, nasm 2.16 for x86, and the Debian bookworm packages the Dockerfile installs.
- Benchmark repeatability across days and across instances of the same type: every number above is from one day and one instance per type.

---

## Repository Layout

```text
llm.asm/
├── LICENSE                        # MIT License
├── Makefile                       # Single build file: inference, os, os-iso, train, all, check (+ AArch64 targets)
├── Dockerfile                     # linux/amd64 and linux/arm64 images: eval (REPL) and server (HTTP front end)
├── README.md                      # You are here
├── assets/
│   ├── baremetal-vga.png          # QEMU KVM 80x25 VGA text-mode capture (EPYC 7642, 16 cores)
│   └── proxmox-vm250-vga.png      # Real Proxmox VE 0 GB disk VM capture (Xeon E5-2670 v3, 12 cores)
├── shared/                        # Pure x86-64 NASM core reused across phases (3,857 lines)
│   ├── constants.inc              # Linux syscalls, .asmbin v1/v2 header, runtime context offsets
│   ├── syscalls.asm               # Raw Linux syscalls + string/number formatting helpers
│   ├── math.asm                   # AVX2/SSE2 expf, sincosf, FP64 RoPE, RMSNorm, Softmax, SiLU, argmax, top-p
│   ├── matmul.asm                 # FAST_Q8=1 INT8xINT8 AVX2+F16C & FAST_Q8=0 Q8_0xFP32 matmul, dequant, dot, saxpy
│   ├── threads.asm                # Zero-libc Linux clone() + hybrid spin/futex thread pool (matmul + GQA attn)
│   ├── tokenizer.asm              # Fibonacci-hashed BPE encoder, UTF-8 decoder, Qwen3 chat template
│   └── transformer.asm            # Full 28-layer Qwen3 forward pass (v1/v2 auto-detect, contiguous KV, parallel GQA)
├── aarch64/                       # Pure A64 assembly port of project 01 (DESIGN.md, tests/)
├── server/                        # Go HTTP front end for either engine (OpenAI-compatible API)
├── docker/                        # Container build helper and image documentation
├── deploy/aws/                    # ECS task / service templates (Graviton or x86), untested
├── 01-qwen3-inference/            # Phase 1: 19 KB static Linux ELF inference engine + --chat + --worker (1,251 lines upstream, about 1,700 here)
│   ├── README.md
│   ├── main.asm
│   └── test_math.asm
├── 02-baremetal-os/               # Phase 2: 24 KB bare-metal bootable LLM OS (4,167 lines)
│   ├── README.md
│   ├── boot.asm                   # Multiboot 1 -> 4-level paging -> Long Mode -> AVX2/FMA -> IDT
│   ├── drivers.asm                # COM1 115200, 80x25 Color VGA, PS/2 keyboard, PIT+RDTSC, ACPI poweroff
│   ├── kernel.asm                 # Kernel entrypoint, CPUID banner, cmdline parser, multi-turn chat REPL
│   ├── linker.ld                  # Bare-metal linker script at 0x00100000
│   ├── os_constants.inc           # Hardware, Multiboot 1, Local APIC, and SMP constants
│   ├── runtime.asm                # Multiboot mmap bump allocator + bare-metal formatting runtime
│   └── smp.asm                    # ACPI MADT + 16->32->64 AP trampoline + INIT-SIPI-SIPI spin-barrier
├── 03-minigpt-train/              # Phase 3: 32 KB Mini-GPT trainer + inference engine (7,977 lines)
│   ├── README.md
│   ├── train_constants.inc        # Training context offsets, SGEMM flags, .gptckpt format
│   ├── sgemm.asm                  # Thread pool + register-blocked 6x16 AVX2+FMA FP32 SGEMM (NN/TN/NT)
│   ├── kernels.asm                # Forward/backward RMSNorm, RoPE, Causal MHA, SwiGLU, CE, AdamW, PRNG
│   ├── model.asm                  # Arena layout, deterministic init, full fwd/bwd pass, sampler
│   ├── tui.asm                    # ioctl(TCGETS) TTY detect + flicker-free 80x24 ANSI/Braille TUI
│   └── main.asm                   # CLI, auto char-vocab, 90/10 split, .gptckpt I/O, train/sample loop
├── 04-ring1-kernel-surgeon/       # Phase 4: Ring -1 AMD SVM hypervisor + MiniCPM5-2B live kernel patcher
│   ├── README.md
│   ├── ARCHITECTURE.md            # Physical memory map, NPT isolation, SVM intercepts
│   ├── Makefile                   # Builds surgeon.elf, surgeon_crash.ko, initramfs, UEFI ISO
│   ├── hv/                        # Bare-metal Ring -1 hypervisor (NASM + freestanding zero-libc C)
│   ├── guest/                     # Ring 0 fault-injection test module (crash_mod) & KVM verifier module (bench_mod)
│   ├── dataset/                   # 48-pilot & 600-scenario corpus + DeepSeek distillation script
│   ├── verifier/                  # 3-tier single-level QEMU/KVM + Capstone safety verifier
│   ├── training/                  # MiniCPM5-2B LoRA SFT, KVM-verified GRPO, eval, TensorBoard logger
│   ├── dashboard/                 # Live FastAPI training & verifier telemetry dashboard
│   └── scripts/                   # Initramfs/ISO builders, QEMU/VNC demos, GGUF/.r1m packers
├── 05-ebpf-jev/                   # Phase 5: 21 KB INT8 recurrent decision model inside Linux 6.12 eBPF LSM
│   ├── README.md
│   ├── SPEC_CONTRACT.md           # Frozen binary weight pack & bit-exact fixed-point math contract
│   ├── Makefile                   # Builds eBPF object, libbpf skeleton, warden, parity_check
│   ├── bpf/                       # 4 LSM hooks + bpf_loop INT8 forward pass + ringbuf telemetry
│   ├── src/                       # Userspace warden loader, --reload-weights hot-swap, parity & latency tools
│   ├── ml/                        # Dataset generator, INT8 recurrent & GBDT trainers, 10s CPU aligner, pretrained 21 KB pack
│   ├── demo/                      # Live curses kernel HUD, loopback listeners, 4 demo scripts
│   └── testbed/                   # Disposable Debian trixie Linux 6.12 KVM builder, split-screen demo & 7-check verifier
└── scripts/
    ├── bench_compare.sh           # AArch64 decode benchmark sweep (optionally vs llama-bench)
    ├── export_weights.py          # Offline HuggingFace Qwen3-0.6B -> .asmbin (Q8_0) converter
    ├── mkiso.sh                   # Bootable BIOS+UEFI hybrid GRUB Multiboot 1 ISO builder
    ├── test_a64_native.sh         # Runs every AArch64 test suite natively (make test-a64-native)
    ├── test_math.py               # Automated SIMD & math kernel unit test driver
    ├── verify_ref.py              # Independent NumPy Q8_0 + PyTorch FP32 parity harness
    ├── verify_os.py               # Phase 2 parity, SMP determinism, KVM benchmark & VGA capture suite
    └── verify_train_ref.py        # Phase 3 per-tensor PyTorch CPU grad-check & AdamW trajectory suite
```

---

## System Requirements

- **CPU:** x86-64 with **AVX2 + FMA + F16C** (Intel Haswell / AMD Excavator or newer). Project 01 also builds for ARMv8.2-A + dotprod + LSE (see the [AArch64 section](#aarch64-arm64-linux-port-of-project-01) above). In this fork the x86 engine exits with status 4 and one error line on a CPU without these features.
- **Build tools:** `nasm` and GNU `binutils` (`ld`, `objcopy`).
  ```bash
  sudo apt install nasm binutils
  ```
- **Phase 1 & 3 runtime:** Any Linux x86-64 kernel. Zero shared libraries (`readelf -d` reports no dynamic section).
- **Phase 2 runtime (optional):** `qemu-system-x86_64` with KVM, or any x86-64 hypervisor/bare-metal machine (Proxmox VE, VirtualBox, real hardware). Building bootable ISOs uses `grub-mkrescue` (`grub-pc-bin`, `grub-efi-amd64-bin`, `mtools`, `xorriso`).
- **AArch64 port, front end, images (this fork, optional):** `aarch64-linux-gnu-` binutils and `qemu-aarch64` to cross build and test on x86-64; `python3` + `numpy` for the tests; Go 1.24.7 or newer for `server/`; Docker with buildx for the images.
- **Offline tooling (optional):** `python3` + `numpy` only for one-time `Qwen3-0.6B` `.asmbin` export and reference verification (`torch` + `transformers` only if running PyTorch parity checks).

---

## Architecture & Verification Summary

Every phase is built on the same engineering rules: no runtime libraries, deterministic parallel partitioning, and numerical verification against independent Python/PyTorch references.

- **Shared assembly core (`shared/`):** Phase 2 compiles the exact same `math.asm`, `matmul.asm`, `tokenizer.asm`, and `transformer.asm` with `-DBARE_METAL` (swapping Linux `mmap`/`clone`/`write` for physical Multiboot modules, APIC spin-barriers, and VGA+COM1 drivers). Phase 3 reuses `syscalls.asm` and `math.asm`.
- **Phase 1 verification:** All math/SIMD kernels pass unit tests within `1e-7..1e-6` (`init_rope_freqs` FP64 `< 5e-14`) for both `FAST_Q8=1` and `FAST_Q8=0` across v1 FP32 and v2 FP16 scale formats. `FAST_Q8=1` matches PyTorch FP32 `Qwen3-0.6B` with `cosine = 0.9996517` and **64/64 exact greedy tokens** (`FAST_Q8=0` matches the Python Q8_0 reference with `cosine = 1.000000000`). Bit-exact deterministic from `1T` to `40T`.
- **Phase 2 verification:** **100% token-exact and byte-for-byte identical** to Phase 1 across 5 test prompts (English, Russian UTF-8, arithmetic, `--think` mode), multi-turn KV-cache recall + `/clear`, and across `1..32` KVM vCPUs (`134.9 tok/s` at 16 vCPUs). Verified on both QEMU KVM (AMD EPYC 7642) and a real Proxmox VE VM (Intel Xeon E5-2670 v3, 0 GB disk, BIOS GRUB ISO).
- **Phase 3 verification:** Verified against PyTorch FP32 CPU on all **21 parameter tensors** (`worst max_abs_diff = 3.35e-8`, `min cosine_sim = 1.0000000000`), 10-step AdamW + cosine LR + grad-clip trajectory (`max_loss_diff = 4.77e-7`), and bit-exact determinism across `1T`, `8T`, and `16T`.
- **Phase 4 verification (`04-ring1-kernel-surgeon/`):** MiniCPM5-2B GRPO achieves **`97.54%` pass@1 (`119/122`)** on unseen held-out fault scenarios (`16.39%` base) with **`0%` dangerous continues** under the 3-tier QEMU/KVM verifier, and runs end-to-end inside Ring `-1` (`75 KB` `surgeon.elf`, 24 LAPIC SMP cores, 2 GiB read-only NVDIMM unmapped in AMD NPT) to live-patch `#PF`/`#DE`/`#UD`, delegate `extable`, and freeze `lock_held` faults.
- **Phase 5 verification (`05-ebpf-jev/`):** Passed the real Linux `6.12.118` eBPF verifier across all 4 LSM hooks (`74` / `5,775` / `6,035` / `21,457` insns out of 1M, `0` floats, `0` tail calls), `500/500` `0-LSB` bit-exact Python/C/eBPF parity, `7/7` live KVM acceptance checks, `5.65 µs` median (`12.25 µs` p99) hook latency over 10,000 UDP `connect()` calls, `0` false denies / 1,000 across 3,840 unseen workflows (`75%` strict-gate recall vs `50%` stateless, `0.947` evasion F1), and live atomic weight hot-swap (`gen #1 -> gen #2`).

See each project's README for full tables, memory layouts, and reproduction steps:
- [01-qwen3-inference/README.md](01-qwen3-inference/README.md)
- [02-baremetal-os/README.md](02-baremetal-os/README.md)
- [03-minigpt-train/README.md](03-minigpt-train/README.md)
- [04-ring1-kernel-surgeon/README.md](04-ring1-kernel-surgeon/README.md)
- [05-ebpf-jev/README.md](05-ebpf-jev/README.md)

---

## License

MIT License. See [LICENSE](LICENSE).
