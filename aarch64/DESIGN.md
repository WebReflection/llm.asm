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

## Phase 3 findings (full binary; verified by `make test-e2e-a64`)

Files: `transformer.s`, `tokenizer.s`, `main.s` (full ports, same symbols,
same CLI / REPL / stdout / stderr), `threads.s` (single-thread stub),
`tests/gen_synth_model.py`, `tests/e2e.py`. Binary: `make inference-a64` ->
`build/a64/asm-llm` (static, stripped, no dynamic section).

### Thread-pool contract (what phase 4 must keep)

All entry points are plain AAPCS64 (clobber only x0-x17, v0-v7, v16-v31;
never x18). Callers (`transformer_forward`, `main.s`) rely on nothing else.

- `tp_init(x0 = n_threads)`: x86 clamps to [1, MAX_THREADS] with SIGNED
  compares (so `-t 0` -> 1, `-t 1000` -> 64) and spawns n-1 workers. The CLI
  prints the user's raw `-t` value in the `threads=` field, never the clamped
  count, so the pool must not write back to `opt_threads`. The stub stores the
  clamped value in a private `tp_n_req` and spawns nothing.
- `tp_shutdown()`: called once from the `.Lshutdown` path before
  `model_free`; never on error exits (usage / model / prompt errors exit via
  `sys_exit_group` directly, before or without `tp_init`).
- `tp_matmul_q8_0(x0 W, x1 x, x2 out, x3 M, x4 K)`: MUST call
  `quantize_x_q8_0(x, K)` exactly once on the calling thread BEFORE any
  `matmul_q8_0_range` runs (also in the single-thread path, as x86), then
  cover rows [0, M) with `matmul_q8_0_range(W, x, out, K, r0, r1)`
  (x0 W, x1 x, x2 out, x3 K, x4 r0, x5 r1). x86 FAST_Q8 partition, to keep:
  tid t of N gets `r0 = (t*M + N-1) / N`, `r1 = ((t+1)*M + N-1) / N`
  (last tid: r1 = M); the main thread is tid 0 and runs `[0, ceil(M/N))`.
  Any partition gives identical bytes (rows are independent), but keep this one.
- `tp_gqa_attn(x0 layer_kv_base, x1 pos, x2 (gqa_ratio << 32) | att_scale_bits,
  x3 n_heads)`: covers heads [0, n_heads) with
  `gqa_attn_range(x0, x1, x2, x3 h0, x4 h1)`, same partition formula with
  M = n_heads. x86 signals an attention job to workers with `tp_K = 0`.
- Shared state the workers touch (ordering needed on ARM, see the table above):
  - written by the main thread before dispatch, read by workers:
    `q8_xq`, `q8_xs` (matmul.s, file-local; written by `quantize_x_q8_0`),
    `g_fp16_scales` (written once at model load), the KV cache rows for `pos`
    (copied by `transformer_forward` just before `tp_gqa_attn`), `buf_q`
    (QK-norm + RoPE output), every `g_ctx` field (read-only after
    `model_init`; `gqa_attn_range` reads CTX_HEAD_DIM, CTX_MAX_SEQ, CTX_BUF_Q,
    CTX_BUF_ATT_SCR, CTX_BUF_ATT_OUT, CTX_BUF_K_CACHE, CTX_BUF_V_CACHE).
  - written by workers, read by the main thread after the join: `out[r0..r1)`
    of each matmul (fused QKV -> buf_q/k/v, o-proj -> buf_xb, gate+up ->
    buf_gate/buf_up, down -> buf_xb, LM head -> buf_logits); per head h:
    `buf_att_scr[h*max_seq .. +pos]` and `buf_att_out[h*head_dim .. +head_dim]`.
    Slices are disjoint, so the only synchronisation needed is the
    release (publish) / acquire (join) pair per job.
  - `gqa_attn_range` keeps everything else on its own stack (128-byte frame
    plus callee frames of dot/softmax/saxpy, well under the 64 KiB worker
    stacks) and is reentrant.

### Behaviour notes

- Startup CPU check (A64 only): `main.s` walks argv/envp to the auxiliary
  vector and reads AT_HWCAP (16). Bits checked: HWCAP_ASIMDDP = 1 << 20,
  HWCAP_ATOMICS = 1 << 8 (from arch/arm64/include/uapi/asm/hwcap.h;
  AT_HWCAP from include/uapi/linux/auxvec.h). Missing either -> one line on
  stderr and exit code 4, before argument parsing. QEMU 8.2: passes on
  `max`, `neoverse-n1`, `neoverse-v1`, `cortex-a76`, `cortex-a55`; fails on
  `a64fx` (LSE but no dotprod), `cortex-a72/a57/a53` (neither).
- Intentional text difference: usage banner
  `asm-llm (pure AArch64 NEON Qwen3-0.6B Q8_0, zero libc)` instead of
  `asm-llm (pure x86-64 AVX2/FMA Qwen3-0.6B Q8_0, zero libc)`; plus the
  A64-only CPU-check message. Everything else is byte-identical.
- x86 quirks reproduced on purpose: QK-norm loops and the KV-copy head loop are
  do-while (n_heads / n_kv_heads = 0 would wrap); KV copies and the attention
  zeroing work in 32-byte chunks (head_dim not a multiple of 8 overruns exactly
  as x86 does); token ids are used as full 64-bit indexes (ids >= vocab read past
  the embedding table, same bytes on both); `--tokens` wraps mod 2^64 and stores
  the low 32 bits; `tok_encode_bpe` truncates the prompt to `max_toks` BYTES
  before merging (chat template uses 8192 - 16).
- Not reproducible bit-for-bit (unreachable with a valid model): x86 `div`
  traps (SIGFPE) when n_kv_heads = 0 or gqa_ratio = 0; A64 `udiv` returns 0.
- RoPE is shift-invariant: an off-by-one position changes outputs only through
  float rounding, and is caught only by the `--dump-logits` cases. Keep plenty
  of dump-logits cases in the matrix.
- With x86 thread counts above the host's core count the x86 pool spins and
  runs very slowly (2-core host: `-t 64` ~25 s for a few tokens). Recording is
  a one-time cost; keep high `-t` cases short.

### End-to-end comparison (`aarch64/tests/e2e.py`)

- `make golden-e2e-x86` (x86 host: nasm, AVX2): `gen_synth_model.py` writes
  six models (shapes s1 dim64/4h/2kv/hd32/2L, s2 dim96/3h/1kv/hd64/3L with
  boosted EOS rows, s3 dim32/2h/2kv/hd32/1L; each v1 fp32 and v2 fp16 scales;
  real 151936 vocab, synthesized BPE tokenizer) plus broken files into
  `build/golden-e2e/models/`, then records the x86 binary over the matrix
  (argv, stdin, stdout, stderr, exit code, `--dump-logits` file) into
  `build/golden-e2e/{MANIFEST.json,cases/}`. `make golden-e2e-pack` ->
  `build/golden-e2e.tar.gz` (recordings + models).
- `make test-e2e-a64` (any host, python3 stdlib only) runs the A64 binary over
  the matrix stored in the MANIFEST and compares bytes. `E2E=<regex>` selects
  cases (write `$$` for a literal `$` on the make command line),
  `E2E_JOBS=N` parallelism, `E2E_TIMEOUT` seconds per invocation (40 native,
  600 under QEMU). Every run uses cwd = `build/golden-e2e/models`.
- Comparison rules, the only transformations applied:
  1. Timing mask, stderr only, applied to both recordings: in
     `[asm-llm] prefill: <N> tok in <MS> ms (<TPS> tok/s)\n` and
     `[asm-llm] decode : <N> tok in <MS> ms (<TPS> tok/s, threads=<T>` the
     `<MS>` and `<TPS>` fields (`[0-9]+\.[0-9][0-9]`, from `write_f64_2dp` of
     clock_gettime deltas) become `#`. `<N>`, `<T>` and all other bytes are
     compared. The number of masked lines must match on both sides and the
     manifest.
  2. Banner: the x86 banner line in the golden stderr is replaced by the A64
     banner line before comparing.
