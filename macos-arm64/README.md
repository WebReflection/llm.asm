# macOS / Apple Silicon native port — Phase 01

A **native Mach-O arm64** build of the Phase 01 Qwen3-0.6B inference engine.
No Linux VM, no Rosetta, no Docker: the binary runs directly on macOS.

```text
$ make -C macos-arm64
$ ./build/macos-arm64/asm-llm -m models/qwen3-0.6b-q8_0.asmbin \
    -p "The capital of France is" -n 64 -t 2
...
 Paris. The capital of Italy is Rome. ...
[asm-llm] prefill: 5 tok in 25.6 ms (195.3 tok/s)
[asm-llm] decode : 64 tok in 380.7 ms (168.1 tok/s, threads=2, kernel=r2pf512)
```

Measured on an **M5 Max** (macOS 26 arm64, 6 performance + 12 efficiency
cores), Qwen3-0.6B Q8_0, 64 greedy tokens:

| Threads | Decode tok/s |
|---:|---:|
| 1 | 112.8 |
| **2** | **168.1** |
| 4 | 155.3 |
| 5 | 144.6 |
| 6 | 136.6 |
| 8 | 122.6 |
| 12 | 89.8 |

Decode is memory-bandwidth bound; two threads are the sweet spot on this SoC.
Output is **byte-identical at every thread count** (same MD5 for `t=1..12`),
and byte-identical to the Linux AArch64 engine for the same model and prompt.
RSS: ~653 MB at `-c 128`, ~661 MB at `-c 2048` (streaming loader; KV pages
fault in only as the context grows).

## Why this is a separate branch, not an upstream PR

Upstream `main` is deliberately x86-64-only.  Its [`CONTRIBUTING.md`](../CONTRIBUTING.md)
lists "Ports to other CPU/GPU stacks or languages: ARM64…" as **out of scope**,
and the project already links the Linux AArch64 port in its README Ecosystem
section.  There is also the maintainer-sanctioned coordination issue
[alesha-pro/llm.asm#55](https://github.com/alesha-pro/llm.asm/issues/55).

So this is a **macOS-specific** fork branch, not a request to merge into
`main`.  The upstream path for ports is: own repository/branch, then a link in
the Ecosystem section.

There is **no other native macOS/Darwin port** of this engine (checked forks,
issues and PRs): the existing AArch64 ports target Linux ELF and run on Apple
Silicon only inside a Linux VM/container.

## What is native here, and what is reused

Reused (vendored, MIT, unmodified): the AArch64 math, Q8/Q4 matmul, tokenizer,
transformer, loader and GGUF code from [`jpr5/llm.asm`](https://github.com/jpr5/llm.asm).
18,010 lines of A64 assembly.  See [`NOTICE`](NOTICE).

New macOS platform layer:

| File | Purpose |
|---|---|
| `tools/prepare.py` | ELF/GNU-as → Mach-O translation (`@PAGE`/`@PAGEOFF`, sections, drop `.type`/`.size`) and the three platform patches |
| `src/syscalls_darwin.s` | BSD syscalls (`open`, `read`, `pread`, `write`, `mmap`, `poll`, `exit`), `lseek`-based file size, `clock_gettime` via libSystem |
| `src/threads_pthread.s` | worker pool with pthread mutex/condition variables and jpr5's static row/head partition |
| `src/threads_single.s` | single-thread reference implementation (kept for debugging; not linked) |

Darwin differs from Linux in ways the patches handle:

- syscall number is in `x16` (not `x8`), `svc #0x80`, failure = carry set + `errno` in `x0`
- `struct stat` is 144 bytes with `st_size` at **+96** (Linux AArch64: 128/+48); `fstat` returns a zero size here, so `sys_fstat` uses `lseek(SEEK_END)`
- `MAP_ANON` is `0x1000`; no `MADV_HUGEPAGE`; no `clone`/`futex`
- Mach-O forbids text relocations on arm64, so read-only pointer tables live in `__DATA,__const`
- a static Mach-O without `libSystem` is killed by the OS (exit 137), so the binary is a normal dynamic Mach-O; the engine makes no libc I/O calls

## Requirements

- macOS on Apple Silicon (ARMv8.2-A + dotprod + LSE; every M-series chip)
- Xcode Command Line Tools (`clang`, `ld`) — **no `nasm` needed**
- Python 3 + NumPy, only once, to export the weights

## Build

```bash
make -C macos-arm64          # -> build/macos-arm64/asm-llm (Mach-O arm64)
make -C macos-arm64 run      # prints usage
```

The port is deliberately self-contained under `macos-arm64/`: it adds no
files or edits outside this directory, so rebasing the branch onto a newer
upstream `main` cannot conflict with upstream changes.

## Model

The `.asmbin` format is unchanged; use the upstream exporter:

```bash
mkdir -p models
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 hf download Qwen/Qwen3-0.6B \
  config.json model.safetensors tokenizer.json \
  --local-dir models/qwen3-0.6b-bf16

python3 scripts/export_weights.py \
  --model-dir models/qwen3-0.6b-bf16 \
  --out models/qwen3-0.6b-q8_0.asmbin --scale-dtype fp16
```

Expected size `643,469,504` bytes, MD5 `f5f3f75a2f151dec058b4df0c985e8ea`
(the same file the Linux/Pi reports use).

## Run

```bash
# single shot, greedy
./build/macos-arm64/asm-llm -m models/qwen3-0.6b-q8_0.asmbin \
  --raw -p "The capital of France is" -n 64 -t 2

# interactive chat (KV-cache across turns: /clear /think /nothink /quit)
./build/macos-arm64/asm-llm -m models/qwen3-0.6b-q8_0.asmbin --chat -t 2

# temperature / top-p
./build/macos-arm64/asm-llm -m models/qwen3-0.6b-q8_0.asmbin \
  --raw -p "Write a motto." -n 32 -t 2 --temp 0.6 --topp 0.95 --seed 7
```

The full upstream CLI is preserved (`--tokens`, `--dump-logits`,
`--print-tokens`, `--think`, `--worker`, …).

## Verification performed

1. **Synthetic model parity** — `aarch64/tests/gen_synth_model.py` fixture:
   native macOS stdout is byte-identical to the Linux AArch64 binary.
2. **Real weights parity** — Qwen3-0.6B Q8_0 v2 (the MD5 above), greedy 32
   tokens: native macOS stdout is byte-identical to the Linux AArch64 fast
   build.
3. **Thread determinism** — `-t 1 2 4 5 6 8 12`, 64 tokens: one unique MD5.
4. **Chat/REPL** — piped `/quit` and one turn with `-t 2` work (the stdin
   reader got a real frame for the Darwin `bl`).
5. **Memory** — `/usr/bin/time -l` max RSS 653 MB (`-c 128`), 661 MB
   (`-c 2048`), single thread.

Not yet run: the full jpr5 golden suites (they need x86 recordings), the
`--worker` framing protocol, and Q4/Qwen3.5 real weights.

## Redistribution

- **Code:** MIT (upstream + vendored port).  Redistribution is allowed with
  the copyright notices in [`NOTICE`](NOTICE) and the two LICENSE files.
- **Binary:** a Mach-O arm64 executable linked against `libSystem`.  The linker
  applies an ad-hoc signature, so a locally built binary runs as-is and can be
  shipped.  Gatekeeper/notarization matters only for quarantined downloads
  (browser); a Homebrew formula or building from source avoids it.
- **No fully static binary is possible on macOS** for userland executables:
  the kernel kills a static Mach-O (confirmed, exit 137).  "Zero libc *calls*"
  is preserved; "zero dynamic libraries" is not achievable on Darwin.
- **Weights:** Qwen3-0.6B is Apache-2.0; the `.asmbin` file is a derived
  redistribution, so keep its model license/attribution.

## Limits and next steps

- **Apple Silicon only.** Baseline is ARMv8.2-A + dotprod + LSE (all M-series).
  Raspberry Pi 4 / Pi 3 / Zero 2 (Cortex-A72/A53) lack dotprod and LSE and
  need a separate baseline (`smlal`/`smull` matmul, LL/SC atomics).  Pi 5
  (Cortex-A76) already runs the Linux AArch64 port; see upstream issue #76.
- File-backed item mapping (`ld_linux_map`) is disabled on macOS; the loader
  streams through `pread`.  This keeps RSS low and avoids an unresolved
  Darwin `mmap`-offset issue.
- `--kernel il8mmla` is unavailable: `g_hwcap2` is 0 because macOS has no
  Linux `AT_HWCAP2`.  The default runtime kernel (`r2pf512`) is faster here
  anyway.
- `--cpus`, `--cgroup-root`, `--proc-cgroup` are accepted and ignored (Linux
  cgroup test hooks).  Default `-t` uses `hw.perflevel0.logicalcpu` (P cores).
- The usage banner says `macOS arm64, libSystem` instead of `zero libc`.

## License

MIT.  See [`../LICENSE`](../LICENSE) and [`vendor/aarch64/LICENSE`](vendor/aarch64/LICENSE).
