# AArch64 Linux port of 01-qwen3-inference: design brief

Port of the x86-64 NASM Qwen3-0.6B inference engine (`shared/*.asm`,
`01-qwen3-inference/main.asm`) to a static, zero-libc AArch64 Linux ELF in
pure A64 assembly. Pinned to upstream commit 9389c88.

## Hard requirements

- 100% A64 assembly for the engine. No C, no libc, no dynamic section.
- Same `.asmbin` model format (v1 fp32 scales and v2 fp16 scales), same CLI
  flags and `--chat` REPL behaviour as the x86 binary.
- Only the `FAST_Q8=1` path is ported. The legacy `FAST_Q8=0` path is dropped.
- **Bit-exact with the x86 build**: every kernel must produce byte-identical
  output to the x86 kernel on the same input, and the full binary must produce
  byte-identical stdout on the same model + prompt + seed.
- Output identical at every thread count.
- Baseline ISA: ARMv8.2-A + NEON + dotprod (`sdot`) + LSE atomics. No SVE,
  no i8mm, no SME, no FP16 arithmetic. (`fcvtl` half->single is base NEON.)
- Source must assemble with BOTH `aarch64-linux-gnu-as` and clang's
  integrated assembler (`clang --target=aarch64-linux-gnu -c`). Plain `.s`
  files, GAS `.macro` / `.equ`; no C preprocessor.
- Never use `x18`. Keep `sp` 16-byte aligned at every memory access through
  it (x86 code pushes single 8-byte values; pair or pad them).

## Layout

New directory `aarch64/`, one file per x86 file, same function names and the
same argument order (mapped to AAPCS64: x0..x7, v0..v7; callee-saved x19-x28
and low 64 bits of v8-v15):

    aarch64/constants.inc   <- shared/constants.inc (aarch64 syscall numbers, stat=128 bytes)
    aarch64/syscalls.s      <- shared/syscalls.asm
    aarch64/math.s          <- shared/math.asm
    aarch64/matmul.s        <- shared/matmul.asm
    aarch64/threads.s       <- shared/threads.asm
    aarch64/tokenizer.s     <- shared/tokenizer.asm
    aarch64/transformer.s   <- shared/transformer.asm
    aarch64/main.s          <- 01-qwen3-inference/main.asm
    aarch64/test_math.s     <- 01-qwen3-inference/test_math.asm
    aarch64/tests/          <- test harnesses, golden-vector tooling

Makefile targets (added to the top-level Makefile, x86 targets untouched):
`inference-a64` -> `build/a64/asm-llm`, `test-math-a64`, `check-a64`,
`bench-a64`. Variable `A64_PREFIX ?= aarch64-linux-gnu-` selects tools;
`A64_RUN ?= qemu-aarch64 -cpu max` is the runner used by test targets when
the host is not aarch64.

## AArch64 Linux syscall numbers (asm-generic)

read 63, write 64, close 57, fstat 80, mmap 222, munmap 215, clone 220,
exit 93, futex 98, clock_gettime 113, exit_group 94, openat 56,
sched_getaffinity 123. Number in x8, args x0..x5, `svc #0`, result in x0
(-errno on failure). `clone` argument order on aarch64 is
(flags, stack, parent_tid, tls, child_tid). `struct stat` is 128 bytes with
`st_size` at offset 48.

## Kernel mapping rules (bit-exactness)

- Each 256-bit ymm register maps to a fixed PAIR of 128-bit v registers
  (low half, high half). Preserve lane positions.
- Q8 dot: x86 does vpabsb + vpsignb + vpmaddubsw + vpmaddwd(ones). Each
  resulting int32 lane is the sum of 4 adjacent signed byte products.
  `sdot` gives exactly that lane grouping from signed x signed directly.
  Then `scvtf`, then `fmla` with the broadcast (weight_scale * x_scale).
- Reproduce the x86 ORDER of floating-point additions exactly, including the
  row reduction: (acc0+acc1)+(acc2+acc3), then vhaddps twice within each
  128-bit half ((l0+l1)+(l2+l3)), then low half + high half.
- Fusion must match: x86 `vfmadd231ps` -> `fmla`/`fmadd`; x86 separate
  `vmulps` + `vaddps` -> `fmul` + `fadd` (never fuse those).
- vcvtph2ps -> fcvtl / fcvt; vcvtps2dq (RNE) -> fcvtns; vroundps/vroundsd
  mode 0 -> frintn; vsqrtss -> fsqrt; vblendvps -> bsl/bit/bif with a mask
  built from the sign bit; vcvtdq2ps -> scvtf; vpackssdw/vpacksswb ->
  sqxtn (twice); vpmovsxbd -> sxtl twice.
- x86 min/max (`vmaxps`, `vminps`) return the SECOND operand when either is
  NaN or both are zero. A64 `fmax`/`fmin` differ on NaN and +-0. Where it
  can matter, use compare + select to mirror x86 exactly.
- Scalar x86 SSE ops on xmm leave upper lanes; make sure later reads of upper
  lanes are mirrored only where the x86 code actually depends on them.
- FPCR is left at its default (round-to-nearest, no flush-to-zero), matching
  the x86 default MXCSR.

## Thread pool (aarch64/threads.s)

x86 relies on TSO and on `lock`-prefixed instructions being full barriers.
On ARM:

| Operation                         | x86                | AArch64                         |
|-----------------------------------|--------------------|---------------------------------|
| Publish job (bump generation)     | lock xadd          | `ldaddal` after plain stores     |
| Worker reads generation           | plain mov          | `ldar`                           |
| Worker signals done               | plain store        | `stlr`                           |
| Main waits on done slots          | plain cmp          | `ldar` then cmp                  |
| Sleep/wake (Dekker) re-check      | lock inc; re-read  | atomic; `dmb ish`; `ldar`        |
| Spin hint                         | pause              | `isb`                            |

Same static row partitioning as x86 so output is identical across thread
counts. 64-byte cache-line-isolated done slots. Worker stacks via mmap.

## Verification

1. Kernel golden vectors: for each exported kernel, a harness runs the x86
   kernel natively (host has AVX2/FMA/F16C) and the A64 kernel under
   `qemu-aarch64 -cpu max` on the same deterministic inputs and compares raw
   output bytes. Inputs must include edge cases (zeros, negative zero,
   denormals, large magnitudes, tails that are not multiples of the unroll).
2. Synthetic model fixture: a script writes a small random-weight `.asmbin`
   (real vocab size and tokenizer tables, tiny dim/layers) valid for both
   binaries. x86 stdout must equal A64 stdout byte for byte, greedy and
   seeded sampling, single-shot and `--chat`.
3. Thread determinism: same output for -t 1,2,3,4,8,16 under QEMU.

Real Qwen3 weights are not reachable from the build workspace; real-hardware
soak and benchmarks happen later on Graviton.

## Phase 1-2 findings (kernels; verified by `make test-kernels-a64`)

Corrections / additions to the mapping rules above, found while making the
kernels byte-exact:

- **`sdot` is not exact for weight byte -128.** x86 computes
  `|x| * vpsignb(w, x)`; `vpsignb(-128, x<0)` wraps to -128, so the product
  has the wrong sign versus `w*x`. `matmul.s` therefore computes
  `b = (x<0) ? neg(w) : w` (wrapping) and `sdot(|x|, b)`. Plain `sdot(w, x)`
  matches only when every weight byte is in [-127, 127] (what the exporter
  writes). Activations never hold -128 (quantize clamps).
- **float->int conversions differ out of range.** `vcvtps2dq`/`vcvtsd2si`/
  `vcvttsd2si` return INT_MIN ("indefinite") for NaN and overflow; A64
  `fcvtns`/`fcvtzs` saturate and give 0 for NaN. Mirrored in
  `quantize_x_q8_0` (reachable with denormal block max: 127/max = inf),
  `fast_sincos_f64`, `exp_f64` and `write_f64_2dp`.
- **Default NaN sign.** An invalid operation (inf*0, inf-inf) yields
  0xFFC00000 / 0xFFF8000000000000 on x86 and 0x7FC00000 / 0x7FF8... on A64.
  With finite inputs this is reachable only in `matmul_q8_0_range`,
  `dot_f32_avx2` (accumulator overflow) and `exp_f64` (|x| near DBL_MAX);
  those map the A64 default NaN to the x86 one at the end. Any new kernel
  that can overflow into inf*0 / inf-inf needs the same treatment.
- `vpackssdw`/`vpacksswb` + `vpermd`: with lanes kept linear in A64
  registers, `sqxtn`/`sqxtn2` twice already gives the linear byte order; no
  permute is needed.
- Non-standard register contracts (documented in `math.s`):
  `fast_expf_avx2`/`fast_expf_scalar` clobber only x9, v0-v7, v24-v31;
  `fast_sincos_f64`/`fast_sincosf` only x9, x10, v0-v5; `log_f64` only
  x9-x11, v0-v4; `exp_f64` only x9, x10, v0-v3. Checked by the A64-only
  `contract_a64` test group.
- Domain of the byte-exact guarantee: all inputs finite, except
  `fast_expf_*`, `log_f64`, `quantize_x_q8_0`, `argmax_f32`, which are exact
  for arbitrary bit patterns (NaN, SNaN, Inf) and tested that way.
  NaN/Inf inputs to the other kernels can diverge through NaN propagation
  rules (x86 does not prioritise SNaN operands; A64 does) and default-NaN
  sign.
- The golden-vector flow is split: `make golden-x86` (x86 host: nasm, AVX2)
  writes `build/golden/`; `make test-kernels-a64` only needs that directory,
  the A64 toolchain and python3 (stdlib).
