<div align="center">

# llm.asm

**AI where it doesn't belong — bare metal, Ring `-1` hypervisors, and Linux kernel eBPF.**  
*Zero libc. Zero runtime dependencies. Tens of kilobytes.*

[This fork](#this-fork) · [AArch64 vs llama.cpp](#aarch64-vs-llamacpp) · [Projects](#projects) · [Benchmarks](#benchmarks) · [Proof](#proof) · [Quick Start](#quick-start) · [Ecosystem](#ecosystem) · [Contributing](#contributing) · [MIT License](LICENSE)

</div>

---

## This fork

This repository is a fork of [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm). The text about phases 01-05, the x86 benchmark and the proof section below is upstream's. Upstream keeps `main` to x86-64 and lists ports and wrappers as out of scope (see [CONTRIBUTING.md](CONTRIBUTING.md)), so the ARM64 port, the HTTP front end and the images live here. This fork adds:

1. An AArch64 Linux port of project 01 (Qwen3-0.6B Q8_0 inference) in pure A64 assembly. Exact mode (`A64_EXACT=1`) gives output byte-identical to the x86 engine. Fast mode (the default) has five int8 matmul kernels and picks one at startup from the CPU model and thread count (`--kernel` overrides). It uses a `clone()` + `futex()` thread pool, copies the weights interleaved across nodes on NUMA machines, and takes its default thread count from a container's CPU quota. See [AArch64 port](#aarch64-arm64-linux-port-of-project-01) and [AArch64 vs llama.cpp](#aarch64-vs-llamacpp).
2. A `--worker` mode on both the x86 and the ARM engine: a framed protocol on stdin/stdout, specified in [aarch64/DESIGN.md](aarch64/DESIGN.md), "Worker mode".
3. A Go HTTP front end for either engine: OpenAI-compatible chat completions with SSE streaming, `/healthz`, `/readyz`, `/metrics`. See [server/README.md](server/README.md).
4. One `Dockerfile` that builds an `eval` image and a `server` image for linux/amd64 and linux/arm64, also as a single multi-arch tag. See [docker/README.md](docker/README.md).
5. AWS ECS task and service files for either architecture (untested templates). See [deploy/aws/README.md](deploy/aws/README.md).
6. x86 engine changes: on a CPU without AVX2, FMA or F16C it prints one error line and exits with status 4 instead of crashing; without `-t` it uses the usable CPU count (affinity mask capped by a cgroup CPU quota, at most 32) instead of a fixed 32.

On AWS Graviton2 to Graviton5 the ARM engine decodes faster than llama.cpp from 8 threads up on every generation, by 16-24% at the best thread count on Graviton2-4 and by 66% on Graviton5. llama.cpp is still slightly faster at one thread. Numbers and method: [AArch64 vs llama.cpp](#aarch64-vs-llamacpp). What was tested and what was not: [Verification](#verification-this-fork).

With the worker mode and the CPU check the x86 binary is 18,728 B, up from upstream's 14,712 B. The AArch64 fast binary is about 31 KB. The sizes in the Projects table are upstream's.

To get this fork: `git clone https://github.com/jpr5/llm.asm.git`.

---

## Projects

| Phase | Target | Size | Stack | Headline Result |
|---|---|---:|---|---|
| [`01`](01-qwen3-inference/) | [`01-qwen3-inference/`](01-qwen3-inference/) · `Qwen3-0.6B` static ELF | **14.7 KB** (`14,712 B`) | Pure x86-64 NASM | `126.8 tok/s` (40T), `+18%..+36%` vs `llama.cpp` CPU, `64/64` PyTorch parity |
| [`02`](02-baremetal-os/) | [`02-baremetal-os/`](02-baremetal-os/) · Bootable Bare-Metal OS | **24.3 KB** (`24,252 B`) | Pure x86-64 NASM | `74–94 ms` boot, `134.9 tok/s` KVM (16 vCPU), Proxmox `0 GB` disk (`55.4 tok/s`) |
| [`03`](03-minigpt-train/) | [`03-minigpt-train/`](03-minigpt-train/) · Mini-GPT Trainer + TUI | **32.9 KB** (`32,944 B`) | Pure x86-64 NASM | `27,662 tok/s`, `1.0000000000` grad cosine vs PyTorch, `80x24` Braille UI |
| [`04`](04-ring1-kernel-surgeon/) | [`04-ring1-kernel-surgeon/`](04-ring1-kernel-surgeon/) · Ring `-1` SVM Hypervisor | **75.4 KB** (`75,424 B`) | NASM + zero-libc C | MiniCPM5-2B live kernel crash patcher, `97.54%` pass@1 (`119/122`), `0%` dangerous |
| [`05`](05-ebpf-jev/) | [`05-ebpf-jev/`](05-ebpf-jev/) · Linux `6.12` eBPF LSM | **21.3 KB** (`21,280 B`) | eBPF C + INT8 RNN | `5.65 µs` median hook, `0` floats, `500/500` `0-LSB` parity, atomic hot-swap |

---

## Benchmarks

**`Qwen3-0.6B Q8_0` CPU Decode** — AMD EPYC 7642 (47C online, CPU-only `-ngl 0`, `.asmbin` v2 `613.66 MiB` vs GGUF `604.15 MiB`, `pp34 / tg64`, 3-run avg):

| Threads | `llm.asm` (`FAST_Q8=0`) | `llama.cpp` (`Q8_0`) | **`llm.asm` (`FAST_Q8=1`, 14.7 KB)** | **vs `llama.cpp`** | **Bare-Metal OS KVM** |
|---:|---:|---:|---:|---:|---:|
| **1** | 7.18 tok/s | 16.63 tok/s | **20.70 tok/s** | **1.24x (+24.5%)** | **23.67 tok/s** |
| **4** | 28.12 tok/s | 51.08 tok/s | **69.24 tok/s** | **1.36x (+35.6%)** | **78.89 tok/s** |
| **8** | 53.09 tok/s | 80.79 tok/s | **103.64 tok/s** | **1.28x (+28.3%)** | **118.08 tok/s** |
| **16** | 77.50 tok/s | 103.03 tok/s | **121.86 tok/s** | **1.18x (+18.3%)** | **134.94 tok/s** |
| **24** | 91.88 tok/s | 104.11 tok/s | **123.72 tok/s** | **1.19x (+18.8%)** | **132.90 tok/s** |
| **32** | 96.63 tok/s | 103.82 tok/s | **122.51 tok/s** | **1.18x (+18.0%)** | **133.75 tok/s** |
| **40** | 98.50 tok/s | 105.08 tok/s | **125.86 tok/s** *(peak 126.81)* | **1.20x (+19.8%)** | — |

<sub>`FAST_Q8=1` uses an INT8xINT8 AVX2+F16C kernel (`vpmaddubsw`/`vpmaddwd`, `.asmbin` v2 FP16 block scales via `vcvtph2ps`), contiguous head-major KV-cache, and parallel GQA; Bare-Metal OS gains another ~10% from 2 MiB huge-page identity mapping (bit-exact across all thread counts).</sub>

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

## Proof

<table>
<tr>
<td align="center" width="50%">
<img src="assets/baremetal-vga.png" alt="Bare-Metal Qwen3-0.6B OS VGA Console" width="480" />
<br />
<sub><b>Phase 2:</b> QEMU KVM · AMD EPYC 7642 (16 vCPUs)</sub>
</td>
<td align="center" width="50%">
<img src="assets/proxmox-vm250-vga.png" alt="Proxmox VE VM 0 GB Disk Intel Xeon VGA Console" width="480" />
<br />
<sub><b>Phase 2:</b> Proxmox VE · Intel Xeon E5-2670 v3 (0 GB Disk)</sub>
</td>
</tr>
</table>

<details>
<summary><b>Phase 3: Live 80x24 UTF-8 Braille TUI (<code>build/asm-gpt-train</code>, pure assembly)</b></summary>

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

</details>

---

## Quick Start

```bash
git clone https://github.com/alesha-pro/llm.asm.git && cd llm.asm
make all   # Builds Phase 1 (asm-llm, test_math), Phase 2 (asm-llm-os.elf), Phase 3 (asm-gpt-train)
```

- **01 · Qwen3 Inference (`14.7 KB`):** `python3 scripts/export_weights.py --model-dir models/qwen3-0.6b-bf16 --out models/qwen3-0.6b-q8_0.asmbin --scale-dtype fp16 && ./build/asm-llm -m models/qwen3-0.6b-q8_0.asmbin --chat -t 16` → [01-qwen3-inference/README.md](01-qwen3-inference/README.md)
- **02 · Bare-Metal OS (`24.3 KB`):** `make os-run MODEL=models/qwen3-0.6b-q8_0.asmbin SMP=16` *(or `make os-iso` for BIOS+UEFI ISO)* → [02-baremetal-os/README.md](02-baremetal-os/README.md)
- **03 · Mini-GPT Trainer (`32.9 KB`):** `./build/asm-gpt-train --data data/tinyshakespeare.txt --steps 400 --seq 128 -t 16 --save checkpoints/shakespeare.ckpt` → [03-minigpt-train/README.md](03-minigpt-train/README.md)
- **04 · Ring `-1` Kernel Surgeon (`75.4 KB`):** `cd 04-ring1-kernel-surgeon && make hv && python3 verifier/kvm_verifier.py --selftest` → [04-ring1-kernel-surgeon/README.md](04-ring1-kernel-surgeon/README.md)
- **05 · Linux `6.12` eBPF LSM (`21.3 KB`):** `cd 05-ebpf-jev && bash testbed/build.sh && testbed/run_vm.sh verify` → [05-ebpf-jev/README.md](05-ebpf-jev/README.md)

<details>
<summary><b>System Requirements, Repository Layout &amp; Verification Summary</b></summary>

- **Requirements:** x86-64 CPU with **AVX2 + FMA + F16C**, `nasm`, and GNU `binutils` (`ld`, `objcopy`). Phase 2 ISOs use `grub-mkrescue` (`grub-pc-bin`, `grub-efi-amd64-bin`, `mtools`, `xorriso`) and `qemu-system-x86_64` (KVM). Phase 4 requires AMD SVM + NPT (`nested=1`) and kernel headers; Phase 5 targets Linux `6.12` (`CONFIG_BPF_LSM=y`). Python (`numpy`, optional `torch`/`transformers`) is only used for offline weight export and reference harnesses.
- **Repository Map:** [`shared/`](shared/) (3,857-line shared NASM core reused across Phases 1–3), [`01-qwen3-inference/`](01-qwen3-inference/), [`02-baremetal-os/`](02-baremetal-os/), [`03-minigpt-train/`](03-minigpt-train/), [`04-ring1-kernel-surgeon/`](04-ring1-kernel-surgeon/), [`05-ebpf-jev/`](05-ebpf-jev/), [`scripts/`](scripts/), [`assets/`](assets/), [`Makefile`](Makefile).
- **Verification Highlights:**
  - **Phase 1:** `FAST_Q8=1` matches PyTorch FP32 `Qwen3-0.6B` (`cosine = 0.9996517`, `64/64` exact greedy tokens; `FAST_Q8=0` hits `1.000000000` vs Python Q8_0), deterministic across `1T..40T`.
  - **Phase 2:** 100% token-exact & byte-identical to Phase 1 across `1..32` KVM vCPUs (`134.9 tok/s` at 16 vCPUs) and real Proxmox VE (`55.4 tok/s`, `0 GB` disk).
  - **Phase 3:** `1.0000000000` min cosine (`3.35e-8` worst max diff) across all 21 gradient tensors vs PyTorch CPU; 10-step AdamW `max_loss_diff = 4.77e-7`; `val_loss 4.19 -> 1.51` in 4 min.
  - **Phase 4:** MiniCPM5-2B GRPO achieves `97.54%` pass@1 (`119/122` unseen scenarios vs `16.39%` base, `0%` dangerous continues) and live Ring `-1` `#PF`/`#DE`/`#UD` patching over 24 LAPIC cores.
  - **Phase 5:** Passed Linux `6.12.118` eBPF verifier (`74` / `5,775` / `6,035` / `21,457` insns / 1M limit, `0` floats, `0` tail calls), `500/500` `0-LSB` parity, `0` false denies / 1,000 across 3,840 unseen workflows (`75%` strict-gate recall, `0.947` evasion F1), and live atomic hot-swap.

</details>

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

Prebuilt images (linux/amd64 and linux/arm64 under one tag, Qwen3-0.6B Q8_0 weights included):

```bash
docker run --rm -it ghcr.io/jpr5/llm.asm:eval-qwen3-0.6b                       # chat REPL
docker run --rm ghcr.io/jpr5/llm.asm:eval-qwen3-0.6b -p "Hello" -n 64           # one-shot
docker run --rm -p 8080:8080 ghcr.io/jpr5/llm.asm:server-qwen3-0.6b             # OpenAI-compatible server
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
- The images as pulled from the registry: they were pushed with `make image-eval-multi` / `image-server-multi` and the registry index lists both platforms, but the tested images were the same build loaded locally, not pulled.
- The amd64 image under x86 emulation on Apple silicon: with Docker Desktop the engine dies with SIGSEGV there. It runs on real x86.
- cgroup v1 hosts and machines with more than two NUMA nodes: covered by tests with fake directory trees only.
- Assemblers other than those used here: GNU binutils 2.41 and 2.42 and clang 18 for A64, nasm 2.16 for x86, and the Debian bookworm packages the Dockerfile installs.
- Benchmark repeatability across days and across instances of the same type: every number above is from one day and one instance per type.

---

## Ecosystem

**Built on `llm.asm`:**
- [`ringzero`](https://github.com/tcsenpai/ringzero) — Rust `no_std` Limine OS running the `llm.asm` engine in ring 0.

Building an external port, language binding, or downstream OS on `llm.asm`? Host it in your own repository and open an issue or PR with a link so we can list it here.

## Contributing

We keep `main` strictly focused on zero-bloat x86-64 assembly, bare-metal OSes, hypervisors, and in-kernel ML with hard numerical verification. Read [`CONTRIBUTING.md`](CONTRIBUTING.md) before opening a PR.

**License:** [MIT](LICENSE)
