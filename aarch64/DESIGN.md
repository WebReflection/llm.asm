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

Native test runs: references are recorded on x86 only. `make golden-pack`
(x86) writes `build/golden-a64.tar.gz` with `golden/` (kernel vectors),
`golden-e2e/` (recordings and synthetic models) and `golden-rss/` (the
`test-rss-a64` model); `make test-a64-native GOLDEN=<tarball>` on aarch64
unpacks it to `build/golden-native/` and runs every a64 suite through
`scripts/test_a64_native.sh` with `A64_PREFIX= A64_RUN=` and the unpacked
directories (one PASS / FAIL / SKIP line per suite, logs in
`build/native-logs/`, exit 1 on any failure). On non-x86 hosts the suites
depend on `golden-check` / `golden-e2e-check`, which name the missing
directory instead of trying to record. qemu-only checks (`rt_sel.py numa`'s
`-strace` of set_mempolicy, `rt_sel.py sel`'s no-i8mm runner) print SKIP;
without i8mm the `il8mmla` rows of the selection test expect the il16sdot
fallback and the script leaves il8mmla and the smmla tunables out.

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
  3. Default thread count (phase 4), only for cases whose argv has no `-t`
     element: the golden decode line's `threads=32` is rewritten to
     `threads=<D>` with D = the usable CPUs (affinity mask and cgroup quota,
     same rule as the engine) of the harness process clamped to [1, 64] (the
     binary inherits mask and cgroup), and the number of
     rewritten lines must equal the number of decode lines. The `-t` usage
     line is rewritten like the banner (rule 2). See "Phase 4".

## Phase 4: real thread pool (`aarch64/threads.s`)

Files: `threads.s` (pool), `main.s` (default `-t`), `tests/tp_stress.s`
(pool stress driver), `tests/e2e.py` (thread-determinism groups, paced chat
stdin, default-`-t` rule, `soak`), Makefile targets `inference-a64-tiny`,
`test-e2e-a64-tiny`, `test-tp-stress-a64`, `test-tp-stress-a64-all`,
`soak-a64`.

### Pool structure

Like `shared/threads.asm`: `n-1` workers from raw `clone`, private 64 KiB
mmap'd stacks, a generation word that is also the workers' futex word,
spin-then-futex waiting. Differences, all for performance under real core
counts (native measurements by the coordinator showed the x86 design
collapsing from ~250 to 4.4 tok/s at `-t 18` on 18 vCPUs):

1. **Dynamic chunk claiming (default).** Every participant, main thread
   included, claims the next chunk of rows (matmul) or heads (attention) from
   a shared counter until the job is exhausted; a slow or descheduled thread
   holds at most one chunk. Rows and heads are independent (Phase 3), so who
   computes which row cannot change the output bytes. Matmul chunk =
   `max(A64_MM_CHUNK_MIN, ceil(M / (N * A64_CHUNKS_PER_THREAD)))` (defaults
   16 and 4: LM head 151936 rows at 18 threads -> 2111-row chunks, 72 claims;
   a 1024-row projection -> 16-row chunks); attention chunk =
   `A64_ATTN_CHUNK` heads (default 1). `A64_STATIC_PARTITION=1` assembles the
   x86 static ceiling partition with per-worker done slots instead (kept,
   tested byte-identical; tid t of N: `r0 = (t*M + N-1)/N`,
   `r1 = ((t+1)*M + N-1)/N`, last tid `r1 = M`, main is tid 0).
2. **Bounded spins on both sides.** x86 lets the main thread spin forever in
   its join and workers spin a fixed `pause` count. Here every spin ends at
   `A64_SPIN_LIMIT` polls or a time budget measured with the generic timer
   (`cntvct_el0`, frequency from `cntfrq_el0`), whichever comes first, so the
   bound does not depend on how long `isb` takes on a given core. The time
   budget (workers and main join alike) is chosen by `tp_init`: 500 us when
   the pool has no more threads than usable CPUs, 50 us otherwise (see
   "Spin budget and usable CPUs").
3. **Main-thread join sleep path**: after its spin budget the main thread
   blocks on a second futex word (`tp_join.JOIN_WORD`) that the thread
   completing the job wakes.

Shared words (all `.bss`, each group on its own 128-byte line: Apple cores
have 128-byte L2 lines, Neoverse 64):

| Word | Writer(s) | Reader(s) |
|------|-----------|-----------|
| `tp_ctl.gen` u32 (futex word) | main `ldaddal`; tp_init plain (no workers alive) | workers `ldar`; kernel futex |
| `tp_ctl.stop` u64: 0 or `(1<<32)\|G_s` | main plain (tp_shutdown, tp_init) | workers plain after `ldar gen` |
| `tp_ctl.{n,W,x,out,M,K,chunk}` | main plain | workers plain after `ldar gen` |
| `tp_ctl.{spin,join}_ticks` | tp_init plain (before clone) | workers / main |
| `tp_waiters` u32 | workers `ldaddal` +1/-1 | main `ldr` after `dmb ish` |
| `tp_claim.CLAIM_WORD` u64 `(gen<<32)\|next` | main plain (publish); all participants `casal` | all participants `ldar` |
| `tp_claim.CLAIM_DONE` u64 | main plain (publish, = 0); all participants `ldaddal` +rows | main `ldar` (join) |
| `tp_join.JOIN_WAIT` u32 | main `swpal` 1 / `stlr` 0 | completing thread `ldr` after `dmb ish` |
| `tp_join.JOIN_WORD` u32 (futex word, never reset) | completing thread `ldaddal` +1 | main `ldar`; kernel futex |
| `tp_done_arr[t]` u32, 128 B stride | worker t `stlr` (static mode per job; both modes: exit ack); tp_init plain | main `ldar` |
| `tp_stacks[t]` | main | main |

Register/stack details: the worker's tid is in callee-saved `x21` at the
`svc` and the child inherits the register file (only `x0` = 0 and `sp` =
stack top differ), so nothing is popped from the new stack; the stack top is
page aligned, so `sp` is 16-byte aligned at the first instruction. The worker
zeroes `x29`/`x30` and keeps its state in x19-x27 across AAPCS64 calls.

### Phase 4: ordering argument

Rules used (ARMv8, other-multi-copy-atomic): an acquire (`ldar`, or the
read half of `ldaddal`/`casal`/`swpal`) that reads the value written by a
release (`stlr`, or the write half of those RMWs) synchronises-with it:
everything program-ordered before the release (loads AND stores) happens
before everything program-ordered after the acquire. `dmb ish` orders all
earlier accesses before all later ones. Reads of one location are coherent.
RMWs on one location are totally ordered and never lose updates.
`A -> B` means A happens-before B. Main publishes job G as: inputs (callers:
`quantize_x_q8_0` -> `q8_xq`/`q8_xs`, KV rows for `pos`, `buf_q`; long before:
`g_fp16_scales`, `g_ctx`), plain stores of `W x out M K chunk`,
`CLAIM_WORD = G<<32`, `CLAIM_DONE = 0`, then `ldaddal gen` (G-1 -> G).

**Fix 1 (found on Apple M5 hardware; the version in commit 5db362a was wrong).**
The first claiming protocol read `M` and `chunk` from `tp_ctl` with plain
loads right after the `ldar gen` that returned G, and main published the
claim word with a plain store. A worker that latched G but arrived late
(main had finished G without it: M_G = 0, or the others drained it) could
then see job G+1's `M`/`chunk` while its `ldar CLAIM_WORD` still returned G's
final word `(G<<32)|next` with `next >= M_G`. Since `next < M_{G+1}`, its
`casal` on the OLD word succeeded: it computed rows of "job G" using G+1's
fields with no synchronisation on G+1's inputs (wrong bytes, e.g. the first
head of an attention job), and added them to `CLAIM_DONE` after main had reset
it for G+1, so the count overshot M and the join never finished (watchdog,
matmul jobs: the chunk >= 16 makes the stale range large). qemu could not show
it: on a TSO host the window is the few instructions between main's `M` store
and its claim-word store. Widening exactly that window
(`plant_bugs.py b13w_claim_trusts_ctl_M_widened`) reproduces both the hang
(`done_rows=26 M=21` in the dump) and the attention mismatch under qemu
within seconds, while the fixed protocol with the same delay passes
(`b13w_fixed_widened`); `b13_claim_trusts_ctl_M` is the unwidened bug.

Fixed protocol: the claim word is self-describing,
`[63:49] tag = G & 0x7FFF | [48] attention | [47:24] M | [23:0] next`
(jobs with M >= 2^23 run on the caller), and main publishes it with `stlr`
AFTER the job fields, `CLAIM_DONE = 0` and all inputs, then bumps `gen`.

**1. Publish -> claimant.** A claimant trusts nothing but the claim word.
It takes M, the type (hence the chunk; any chunk >= 1 tiles correctly) and
`next` from a word it read, and reads the job fields only AFTER its `casal`
succeeded. That `casal` read a value in the release chain headed by main's
`stlr` publish of the job (every claim is a `casal`: acquire read, release
write), so the fields, `CLAIM_DONE = 0` and the inputs of THAT job are
visible. The `ldar gen` is only a wake-up signal now; nothing is read on its
authority except `stop`.

**2. Claim exclusivity and liveness of the job.** A `casal` from
`(T|M|next)` to `(T|M|next+chunk)` with `next < M` succeeds for exactly one
thread per `next`; successful claims tile `[0, M)`. A successful claim implies
the job is unfinished (those rows were unclaimed), so main is still inside
that job's join and cannot touch its fields or `CLAIM_DONE`. This holds even
under ABA (a word identical to an old one): the claim is then simply a claim
of the CURRENT job, with the current job's fields (1). The tag check is only
an early exit for stale threads; correctness does not depend on it (planted
b9, which removes it, is therefore harmless now).

**3. Fields read by a claimant are its job's.** Main writes the next job's
fields only after its join saw `CLAIM_DONE == M`, which needs this claimant's
release add, program-ordered after its field loads.

**4. Completion -> main join (airtight).** Each claimant, after the range
function wrote its rows, executes `ldaddal CLAIM_DONE += rows` (release).
Main returns only after `ldar CLAIM_DONE == M`. By (2) chunks are disjoint and
cover `[0, M)`, and only completed chunks are added, so `CLAIM_DONE == M`
implies every chunk was claimed and completed. The `ldar` reading M reads the
last of these RMWs (they are the only writers after main's reset, which is
ordered before them by the `stlr` publish, and the counter only grows); each
increment is an `ldaddal` (acquire read of the previous one, release write),
so the chain carries happens-before from every claimant to main. No add can
belong to an older job: an add follows a successful claim of the job it is
counted in (2), and that job cannot end before the add. The pre-fix protocol
broke exactly this (fix 1). A worker that never woke for a job claims nothing
and is not waited for. Static mode keeps per-tid `stlr done[t] = G` / `ldar`.

**5. Never a job twice / never a stale job.** A worker latches `my_gen = G`
from the `ldar gen` that started it and acts only when `gen != my_gen`; `gen`
never goes back (coherence), so it enters job G at most once. Within a job it
can claim each chunk at most once (2). Entering G late is harmless (2, 3).
In static mode the original argument holds: main publishes G+1 only after
`done[t] == G` for every t, so `gen` advances one step per job and each
worker runs every generation exactly once with its fields (edge 1).

**6. Worker sleep, lost-wakeup freedom (Dekker 1).** Worker: `ldaddal
waiters +1 ; dmb ish ; ldar gen`; if still `my_gen`, `futex_wait(&gen,
my_gen)`; afterwards `ldaddal waiters -1` and back to polling. Main:
`ldaddal gen ; dmb ish ; ldr waiters`; if non-zero, `FUTEX_WAKE(&gen, all)`.
Store-buffering shape with a full barrier between each side's write and read:
"worker reads old gen AND main reads waiters without this worker" is
forbidden. So either the worker sees G (no sleep) or main wakes. If the
worker has not entered the kernel yet, the futex value check closes the gap:
`futex_wait` compares `gen` with `my_gen` atomically with queuing, and main's
`gen` write precedes its wake, so the wait returns `-EAGAIN` or is queued
before the wake. The worker never trusts a futex return: it always re-polls
with `ldar`. Necessity: the worker side would already be ordered without
the `dmb` (store-release half of `ldaddal` then `ldar` is RCsc-ordered), but
main reads `waiters` with a plain `ldr`, which the model does not order after
the store half of the RMW without a barrier.

**7. Main join sleep, lost-wakeup freedom (Dekker 2).** Main, after its
spin budget: `v = ldar JOIN_WORD ; swpal JOIN_WAIT = 1 ; dmb ish ; ldar
CLAIM_DONE`; if `!= M`, `futex_wait(&JOIN_WORD, v)`; then `stlr JOIN_WAIT = 0`
and back to the spin. The completing claimant (the one whose `ldaddal` makes
`CLAIM_DONE == M`; in static mode every worker after its `stlr done`):
`dmb ish ; ldr JOIN_WAIT`; if set, `ldaddal JOIN_WORD +1 ;
FUTEX_WAKE(&JOIN_WORD, 1)`. (a) SB shape again (`CLAIM_DONE`/`done[t]` vs
`JOIN_WAIT`, full barrier on both sides): either main's re-check sees the
completion (no sleep) or the completer sees `JOIN_WAIT = 1` and wakes. (b) The
wake cannot be lost to the futex value check: main read `v` before writing
the flag (acquire orders it), the completer read that flag write before its
increment (control dependency to a store, plus `dmb`), so the increment is
coherence-after the value `v`; `futex_wait(v)` therefore returns `-EAGAIN`
if it sees the increment, or is queued before the completer's wake. (c)
Stale flags are harmless: a completer that sees an old `JOIN_WAIT = 1` only
bumps the counter and issues a spurious wake; main re-checks after every
return. `JOIN_WORD` is never reset, so a late bump from a previous job (or an
exiting worker) can only turn a later sleep into `-EAGAIN`.

**8. Shutdown.** tp_shutdown: G_s = gen + 1, plain `stop = (1<<32) | G_s`,
`ldaddal gen` (-> G_s), `dmb ish`, unconditional `FUTEX_WAKE(&gen, all)`.
Every worker reaches an `ldar gen` that returns a new value (it was asleep and
is woken, or between its `waiters++` and the syscall and gets `-EAGAIN`, or
polling); at the latest the one returning G_s is followed by a read of the
stop word that sees it (edge 1). The worker acknowledges with `stlr done[t] =
low32(stop)` = G_s, NOT with the generation it just read: with dynamic
claiming a worker can be late for the last job G, read `gen = G`, and then
already see the stop store (which precedes the bump). An earlier version
acked with the generation read and hung in tp_shutdown (main waits for G_s);
`tp_stress` found it within seconds (tiny-spin, `-t 33 -r 50`, watchdog
reporting stage = shutdown), and it is kept as planted bug b12. In static
mode (and on x86) it cannot happen because main joins every worker on every
job, so no worker can still latch G at shutdown. Then the worker runs the join-wake check (static `.bss` only, no
stack), and calls `SYS_exit`. Main waits for `done[t] == G_s` for every t with
the same bounded-spin + Dekker-2 sleep path as a static-mode join, then
`munmap`s the stacks and sets `n = 1`. When tp_shutdown returns no worker
will touch its stack or anything tp_init resets; at most a late
`ldaddal JOIN_WORD` / `FUTEX_WAKE` on the never-freed, never-reset
`tp_join` line can still happen (harmless by 7c). x86, by contrast, returns
right after the wake while workers still run on their stacks: fine for the
CLI (`model_free` + `exit_group`; workers touch no model memory after their
last done store), but no re-init and leaked stacks. With the A64 join,
`tp_init` after `tp_shutdown` is supported (stress driver `-r`), and `tp_*`
after `tp_shutdown` runs single-threaded. Not supported (nor on x86): two
`tp_init` without `tp_shutdown`, or concurrent `tp_*` calls.

**9. tp_init.** Resets (`gen`, `stop`, `waiters`, `JOIN_WAIT`, done slots,
`n`, tick budgets) are plain stores before the `clone` that creates each
worker; thread creation orders them before the child's first instruction
(the guarantee pthread_create relies on). After a partial spawn failure `n`
is lowered with a plain store, read by running workers only after a later
publish (edge 1). x86 leaks the stack of a failed clone; A64 unmaps it.

### Diagnostics and isolation builds (after the hardware failures)

- Stress binaries link `A64_TP_DEBUG=1` pools: per-thread state word
  (spinning-for-job / sleeping-on-gen / claiming / computing [lo,hi) / left-job
  / main-spinning-in-join / main-sleeping-in-join / exited ...), last latched
  generation, and a 4096-entry claim log `{gen, tid, tag, lo, hi}`. Cost: one
  plain store per state change (not per poll), one `ldadd` + two stores per
  claim. `asm-llm` never links them; `.text.tpdbg` is garbage-collected.
- `tp_stress` watchdog / mismatch / late-write paths print the job, the
  whole pool state (`tp_dbg_dump`) and, for a mismatch, the differing word
  classified as poison / adjacent-job value / other, plus the claim-log
  entries that covered the differing row. Arenas alternate between two pairs
  so each job's output is re-verified after the next job (late writes).
- `stage=` in the watchdog line: 1 in tp_shutdown (re-init), 2 in tp_init,
  3 inside a job, 4 final shutdown. `last_type=`: 1 matmul, 2 attention.
- Isolation variants `make test-tp-stress-var TPV=...`: `dyn`, `static`,
  `nosleep`, `wsleep`, `jsleep`, each also `-tiny`, and `dyn-nodbg`;
  switches `A64_WORKER_SLEEP=0`, `A64_JOIN_SLEEP=0`.
- Planted bugs: `aarch64/tests/plant_bugs.py`, `make tp-stress-plant`,
  `make test-tp-stress-plant PLANT=<name>`.

### Kernel precondition found by the stress driver

`gqa_attn_range` is thread-safe per head only when `head_dim` is a multiple
of 32: `saxpy_f32_avx2` (as on x86) updates `att_out` in 32-float chunks, so a
head_dim of 8/16/24 makes head h's accumulation overrun into head h+1's
slice. Sequentially this is harmless (head h+1 is zeroed afterwards); with the
pool it is a data race when h+1 belongs to another thread (seen immediately
by `tp_stress` with head_dim 16). x86 has the same race. Real Qwen3
(head_dim 128) and every synthetic model (32, 64) satisfy it; `tp_stress`
uses head_dim in {32, 64, 96, 128}.

### Tuning knobs (assemble time; Makefile passes `--defsym`)

`A64_SPIN_LIMIT` (1000000), `A64_SPIN_US` / `A64_JOIN_SPIN_US` (unset: chosen
at run time, see below; set: that fixed budget in us), `A64_SPIN_US_FIT` (500),
`A64_SPIN_US_OVER` (50), `A64_STATIC_PARTITION` (0), `A64_MM_CHUNK_MIN` (16), `A64_CHUNKS_PER_THREAD`
(4), `A64_ATTN_CHUNK` (1). `make ... NAME=value` for the main build (a stamp
file rebuilds `threads.o` when the set changes); the `build/a64/tiny/`
binaries use `A64_SPIN_LIMIT=$(A64_TINY_SPIN)` (2), which sends nearly every
wait through both futex paths. `tp_spin_limit` (.rodata) exposes the poll cap.
Defaults were chosen under qemu on a 2-core x86 host (where time runs ~10-30x
slow), so they are a starting point: spin budgets of 20/50/100/300 us were
compared (decode tok/s at -t 2/4/8/16: 20 us flattest when oversubscribed,
300 us collapses to 0.5x; 50 us within noise of the best at -t 2 and close to
flat beyond the core count); chunk minimum 8/16/32 and chunks-per-thread
2/4/8 were within noise. They must be re-tuned natively.

Native correction (Graviton2, reported measurement, not reproduced here): with
the 50 us spin budgets decode throughput collapsed at 56-64 threads (56 tok/s,
against 190 tok/s with 500 us), and 500 us was no worse at 32 threads. Both
spin defaults became 500 us. The qemu result above (300 us halving throughput
when oversubscribed) then showed up natively too, which led to the run-time
choice below.

### Spin budget and usable CPUs

Rule: `U` = usable CPUs = min(CPUs in the affinity mask, cgroup CPU quota).
`tp_init(n)` (after clamping n to [1, 64]) uses 500 us spin budgets when
`n <= U` and 50 us when `n > U`, for both the worker wait and the main-thread
join. Without `-t` the thread count is `U` clamped to [1, 64], so the default
always gets 500 us.

Measured on Graviton (decode tok/s, `taskset` to 8 cores, reported, not
reproduced here): 500 us against 50 us was 188 vs 212 at 12 threads, 113 vs
174 at 16, 45-64 vs 74-96 at 32; with threads <= cores 500 us is the better
one (Graviton2, 56-64 threads on 64 cores: 190 vs 56). A container with a CPU
quota is the realistic oversubscribed case: its affinity mask still shows
every host CPU.

`tp_usable_cpus` (computed once, cached):
- affinity: raw `sched_getaffinity(0, 1024, buf)` + popcount (failure:
  unknown);
- cgroup v2: `/sys/fs/cgroup/cpu.max`, `max <period>` = no limit,
  `<quota> <period>` -> ceil(quota / period);
- cgroup v1: `/sys/fs/cgroup/cpu/cpu.cfs_quota_us` (-1 = no limit) and
  `cpu.cfs_period_us`, same rounding;
- an unreadable or malformed file, a zero quota or period: no limit; both
  readable: the smaller limit. `/proc/self/cgroup` is not consulted: inside a
  container `/sys/fs/cgroup` is the container's own cgroup; on a host the
  root cgroup has no quota file, so no limit applies;
- `U` = min(affinity, limit); affinity unknown: the limit, or 32 without one.

`A64_SPIN_US` / `A64_JOIN_SPIN_US` given on the build line keep the old
behaviour (that budget, fixed). Test hooks, not in the usage text:
`--cpus <n>` replaces `U`, `--cgroup-root <dir>` reads the quota files under
`<dir>`. `make test-cpus-a64` (`tests/cpus_test.py`, driver
`tests/cpus_probe.s`) covers quota parsing (v2 max, whole and fractional
quotas, malformed, v1, v1 -1, both, missing), the 500/50 choice, a fixed-budget
build, and the default `-t` of `asm-llm`. The server (`server/cpus.go`)
applies the same rule when `THREADS` is 0.

### Deviations from the pre-phase-4 plan / from x86

- Dynamic chunk claiming by default, static x86 partition behind a switch.
- Bounded spins with a timer budget on both sides and a main-thread join
  futex (x86: unbounded main spin).
- `clone` flags are x86's `CLONE_THREAD_FLAGS | CLONE_SYSVSEM`: qemu-user's
  `do_fork()` returns EINVAL for a `CLONE_VM` clone without the full glibc set
  (VM|FS|FILES|SIGHAND|THREAD|SYSVSEM). CLONE_SYSVSEM only shares SysV
  semaphore undo state, which nothing uses. (With x86's exact flags the pool
  silently ran single-threaded under qemu: `n` dropped to 1.)
- tp_shutdown joins the workers and unmaps their stacks (8).
- 128-byte line stride.
- New A64-only symbols: `tp_default_threads` (main.s), `tp_usable_cpus`,
  `tp_set_cpus`, `tp_set_cgroup_root` (main.s test hooks), `tp_get_nthreads`,
  `tp_get_spin_us`, `tp_affinity_cpus`, `tp_cgroup_cpus`, `tp_spin_limit`
  (drivers).

### Intentional behaviour difference: default `-t`

Without `-t`, x86 uses 32 threads; A64 uses the usable CPU count `U`
(affinity mask and cgroup CPU quota, "Spin budget and usable CPUs"), clamped
to [1, 64]. `-t N` behaves exactly as on x86 (signed clamp to [1, 64], raw
value printed in `threads=`). The usage line reads `-t <threads>  Thread
count (default: usable CPUs, max 64)`. e2e rule 3 is the only comparison change for it, and applies only
to cases without `-t`.

### Tests (phase 4)

- e2e matrix: 147 phase-3 cases plus 99 thread-determinism cases:
  for each shape s1/s2/s3, `greedy` (`--dump-logits`), `sample`, and `chat`
  (paced stdin, 0.25 s per line, so the pool sleeps on the futex between
  turns) at `-t 1 2 3 4 5 7 8 16`, plus `short` at those and `-t 64`. Recording
  asserts the x86 outputs of each group are identical.
- `tp_stress`: header of `tests/tp_stress.s`; Makefile `test-tp-stress-a64`
  (one configuration from `TP_*` variables) and `test-tp-stress-a64-all`
  (preset). Hangs are caught by a watchdog THREAD (nanosleep, no signals: a
  signal would interrupt a stuck `futex_wait` and the re-check loop would
  silently recover, which is how the first, SIGALRM-based watchdog hid a
  planted missing-wake bug).
- `soak-a64`: e2e.py `soak`, see the e2e.py docstring.

## Exact and fast kernels (`A64_EXACT`, `Q8_VARIANT`)

`matmul_q8_0_range` exists in two modes, chosen at assemble time with
`--defsym` (upstream's `FAST_Q8` convention):

- `A64_EXACT=1`: the phase 1-3 kernel, unchanged (identical instructions;
  bit-exact with x86 for any weight byte including -128). `make
  test-kernels-a64` and `make test-e2e-a64` always build and test this mode
  (`build/a64/exact/`, `build/a64/kt_a64`, `build/a64/test_math`), whatever
  the default is. `matmul.s` assembled without any `--defsym` is exact.
- `A64_EXACT=0` (the Makefile default): fast kernel, `Q8_VARIANT=n`
  (default 15). Contract: weight bytes in [-127, 127] (what the exporter
  writes).

Builds (only `matmul.o` depends on the mode; it is assembled per mode into its
own directory, so modes cannot mix):

| path | contents |
|---|---|
| `build/a64/asm-llm` | the `A64_EXACT`-selected binary (relinked when the mode changes) |
| `build/a64/exact/asm-llm`, `build/a64/fast/asm-llm` | both modes side by side (`inference-a64-exact`, `inference-a64-fast`; fast uses `Q8_VARIANT`) |
| `build/a64/var/{asm-llm,q8_bench,kt_a64}-vN` | every variant in `Q8_VARIANTS` (`make a64-variants`); `q8_bench-exact` too |

Targets: `test-fast-kernels-a64`, `test-fast-e2e-a64`, `test-fast-a64` (both),
`test-fast-bugs-a64` (planted bugs), `test-a64-modes` (exact golden tests +
fast tests), `check-a64-clang` (now also assembles every fast variant).
All comparison scripts are python3 stdlib only; native runs use
`A64_PREFIX= A64_RUN=`.

### Variants

Ops are instructions per 32-byte block per row in the inner loop (ldp = 1),
excluding the per-128-byte loop overhead (~13 instructions: scale loads and
fp16 convert, fmul, prefetch, pointer and counter updates).

| v | change | ops/32 B | family |
|---|---|---|---|
| exact | abs/cmlt/neg/bit sign fix-up, 2 int lanes | 18 | x86 |
| 1 | plain `sdot`, two int32x4, two scvtf, two fmla (x86 float order) | 10 | x86 (byte-identical in contract) |
| 2 | both sdots into one int32x4, one scvtf, one fmla into acc[b%4]; prefetch as exact | 7 | A2 |
| 15 | V2 arithmetic, 2 rows per pass sharing each x load, software prefetch of each row stream 512 B ahead of its weight pointer + each row's scale area once per pass (DEFAULT) | 6.5 (+0.5 prfm) | A2 |
| 16 | as 15 with 4 rows per pass, 256 B ahead | 6.25 (+0.5 prfm) | A2 |
| 19 | per 128 B an addp tree reduces the 4 block int vectors to one int32x4 of block totals, one scvtf, one lane-wise fmla; 4 rows per pass, 256 B prefetch | 5.5 (+0.5 prfm) | A5 |

Families {1}, {2, 15, 16}, {19} are byte-identical internally: multi-row
passes keep independent accumulators per row and run the single-row
instruction sequence per row; leftover rows take the single-row path of the
same family. Variant numbers are those of the native measurements.

Measured natively (Apple M5 P-core, one thread, real Qwen3-0.6B, decode
tok/s, median of 5): exact 45.8; V1 75.5; V2 77.5-78.3; 2/4-row passes with
the exact kernel's prefetch scheme 74.7 / 67.6 (A5 4-row 63.7); with per-row
software prefetch: 2 rows 256 B 91.3, 2 rows 512 B 91.8 (V15), 4 rows 256 B
92.0 (V16), 4 rows 512 B 88.6; V2 prefetching the next row 80.3; llama.cpp
81.3-83.2. In cache (q8_bench) multi-row wins without prefetch; streaming from
DRAM, more concurrent streams per core defeat the hardware prefetcher unless
each stream is prefetched explicitly. Measured and removed: no prefetch,
prefetch w+1024, 8-block unroll, post-increment addressing, 64-byte loop
alignment, cumulative int accumulators without `movi`, A5 with 1/2 rows,
multi-row without software prefetch, next-row prefetch for one row.

Prefetch note: the exact kernel (like x86) prefetches `s_cur + b_q`. In the
v2 layout `row_stride = K + K/16`, so that address is first the row's own
scale area and then the next row's weights shifted back by K/16 bytes: the
next row's last K/16 weight bytes and its scale area are never prefetched,
and its scales are prefetched only in the iteration that already loads them.
(A next-row variant fixing this gained ~3% at one row; the per-row-stream
prefetch of the multi-row variants is what pays.)

### Tunable build (`Q8_VARIANT=0`, `make tune-a64`)

For native parameter sweeps: the memory walk comes from `Q8T_*` assemble-time
symbols (list and defaults in the matmul.s header of the variant block):
rows per pass, arithmetic family, software prefetch distance / hint / step,
per-pass scale prefetch, next-pass prefetch, the legacy x86-style prefetch of
the one-row path, and a 4- or 8-block inner loop (8 = the 128 B group body
twice per iteration, an odd group count peeled first; no cross-group
scheduling). Only prefetches and loop shape change, so every configuration is
byte-identical with its family (V2 for A2, V19 for A5). Defaults reproduce V2;
the V15/V16/V19 parameter sets assemble to the identical `.text`.

    make tune-a64 TUNE_NAME=<name> TUNE="Q8T_R=1 Q8T_PFD=512 Q8T_LEGACYPF=0"
    -> build/a64/tune/<name>/{asm-llm,q8_bench}   (only matmul.o per name)

`make test-tune-a64` checks the `.text` identities and runs `fast_kernels.py`
(parts A and B, `--tuned`) on `TUNE_TESTS` (R 1/2/4, both families, unroll 8,
all hints, next-pass and scale prefetch); `check-a64-clang` assembles them
with clang.

### Interleaved repack (`Q8T_REPACK=1`, tunable build only, default off)

`aarch64/q8il.inc`. At the end of `model_init`, `q8_prepare_model` gives every
matrix that the transformer passes to `tp_matmul_q8_0` (fused QKV, o_proj,
fused gate/up, down_proj per layer, then the tied embedding as the LM head)
to `q8_register`. That makes an interleaved copy in its own anonymous mmap
(`madvise(MADV_HUGEPAGE=14)` when `Q8T_THP=1`; 14 and `__NR_madvise` 233 come
from the asm-generic uapi headers), single-threaded, and adds `{W, copy}` to a
table. `matmul_q8_0_range` looks W up in that table. The table is written
before `tp_init` and is read-only afterwards. A miss (test drivers, the stress
driver) takes the plain A5 path. `dequant_row_q8_0` (embedding lookup) keeps
reading the file mapping. Every other build links no-op stubs, so the shared
objects (transformer.o, q8_bench.o) call them unconditionally.

Layout: each group of 4 rows holds K*4 bytes of weights, with block b at
b*128 and chunk c (Q8T_IL = 8/16/32 bytes) of row r at (c*4+r)*IL. The
scales follow at 4K, in the file format, with block b of row r at
(b*4+r)*ss. The group stride is 4 * row_stride. When M is not a multiple of
4, the last group is padded with zero rows; their outputs are computed and
discarded. A range may start or end inside a group: the kernel computes the
whole group and stores only the rows inside [r0, r1), so any [r0, r1) works.
The extra memory equals the Q8 weights once more (tied embedding included).

Kernels (A5 arithmetic, rows across the 4 lanes): per block, an exact int32
total per row (IL 8: activation chunks are dup'd, then sdot, or smmla with
`Q8T_MMLA=1` via `.arch_extension i8mm`; IL 16/32: one sdot accumulator per
row, then an addp tree), one scvtf, and a lane-wise fmla into F[b%4] (tail
blocks go into t). The result is ((F0+F1)+(F2+F3))+t. Per lane this is V19's
per-row operation sequence, so the output bytes are identical to V19. Checked
by `test-tune-a64` (configs il8-mmla, il8-sdot, il16-sdot, il32-sdot with
`Q8T_REPACK_TEST=1`: an unregistered W is repacked per call into a scratch
buffer, single-threaded drivers only) and by `test-repack-e2e-a64`
(`same_bytes.py`: the whole e2e matrix, byte-identical to the V19 engine).

### Run-time kernel selection (`Q8_VARIANT=rt`, the default fast build)

`matmul.s` with `Q8_RTSEL=1` (`build/a64/fast/` when `Q8_VARIANT=rt`, and
always `build/a64/rt/`) assembles five A5 kernels from the same macros as the
tunable build, plus `q8il.inc` twice (IL 16 sdot, IL 8 smmla) and
`q8sel.inc`:

| name | walk | same as tunable |
|---|---|---|
| `r1legacy` | one row, x86-style prefetch (V2 walk) | `Q8T_ARITH=5` |
| `r1none` | one row, no software prefetch | `Q8T_ARITH=5 Q8T_LEGACYPF=0` |
| `r2pf512` | two rows, 512 B per row stream, scales once per pass (V15 walk) | `Q8T_ARITH=5 Q8T_R=2 Q8T_PFD=512 Q8T_PFSCALE=1` |
| `il16sdot` | 4-row interleaved copy made at load, sdot | `Q8T_REPACK=1 Q8T_IL=16 Q8T_THP=1` |
| `il8mmla` | same, smmla (only with `HWCAP2_I8MM`) | `Q8T_REPACK=1 Q8T_IL=8 Q8T_MMLA=1 Q8T_THP=1` |

All are A5, so they give V19's bytes on every input, at every thread count
(checked, see below). `matmul_q8_0_range` is a dispatcher: if the copy table
(`q8_tab`) has W, it jumps to the selected kernel's function for the copy,
otherwise to its function for a plain matrix (the interleaved kernels fall
back to `r2pf512`, which only test drivers and the stress driver reach).

Startup (`main.s`, after argument parsing, before `model_init`):
`q8_rt_init(hwcap2, threads, forced, midr_override)`. `threads` is `-t`
clamped to [1, 64] as `tp_init` does. MIDR_EL1 is read from
`/sys/devices/system/cpu/cpu0/regs/identification/midr_el1` (unreadable: 0,
which matches no row). HWCAP2 comes from the auxiliary vector (`AT_HWCAP2` =
26, `HWCAP2_I8MM` = 1 << 13); smmla never runs without it: `--kernel il8mmla`
then exits with status 4 and a message, and a table row that picks `il8mmla`
gets `il16sdot`. The copies (`q8_prepare_model`, `MADV_HUGEPAGE`) are made
only for `il16sdot` and `il8mmla`. The table is `q8_sel_tab` in `q8sel.inc`:

| CPU (MIDR implementer / part) | AWS | kernel |
|---|---|---|
| Arm 0x41 / Neoverse N1 0xd0c | Graviton2 | `r1legacy` |
| Arm 0x41 / Neoverse V1 0xd40 | Graviton3 | `il16sdot` at <= 8 threads, else `r2pf512` |
| Arm 0x41 / Neoverse V2 0xd4f | Graviton4 | `il8mmla` |
| Arm 0x41 / Neoverse V3 0xd84 | Graviton5 | `il16sdot` at <= 2 threads, else `r1none` |
| Apple 0x61 / any | - | `r2pf512` |
| anything else, unreadable MIDR | - | `r2pf512` |

The Graviton rows come from native decode throughput measurements of the
tune-a64 builds of these kernels (real Qwen3-0.6B weights) made outside this
repository; they are not reproduced here. The Apple row
follows the M5 one-thread measurements under "Variants" (two rows with 512 B
prefetch best). Change a row, not the code, when new measurements disagree.

CLI (fast default build only): `--kernel <name>` forces a kernel (unknown
name: message listing the names, exit 1); `--midr <hex>` replaces the sysfs
value (a test hook for the table). The decode statistics line gets
`, kernel=<name>` after `threads=<T>`. Other builds (exact, named variants,
tunable) reject `--kernel` (exit 1), ignore `--midr`, and print no kernel
name, so the exact build's output is unchanged. Neither flag is in the usage
text (the usage cases compare it with x86).

The fixed builds stay as they are: `Q8_VARIANT=n` and `make tune-a64` are the
measurement tools.

Tests (`make test-rt-a64`): `test-rt-sel-a64` (`rt_sel.py sel`: the table
through `--midr` at several thread counts including the clamps, forced
kernels, the sysfs fallback, the error exits, and under `qemu -cpu
neoverse-n1`, which has no i8mm, the `il8mmla` refusal and the V2 fallback);
`test-rt-kernels-a64` (`fast_kernels.py` parts A and B on `kt_a64` forced to
each kernel by `tests/kt_sel.s`; the interleaved kernels repack unregistered
matrices per call; each must be byte-identical with V19);
`test-rt-e2e-a64` (`rt_sel.py e2e`: the whole e2e matrix on the V19 engine
and on the rt engine with `--kernel` for every kernel and without it; stdout,
exit code, dump files and stderr identical after removing the kernel suffix).
`test-rt-plant-a64` plants a bug in `il16sdot` only and requires both tests
to fail for it and pass for the other kernels.

### NUMA weight copy (run-time selection build)

Reported measurement (not reproduced here): on a 2-node Graviton5 with kernel
`r1none`, `numactl --interleave=all` raised peak decode throughput from 228
to 303 tok/s; without it the weights sat on one node (page cache of the
model file). The engine now does the equivalent itself.

Reported measurement of the engine's own copy (2-node Graviton5, decode
tok/s, copy vs no copy, not reproduced here): 1 thread 45.5 vs 49.6 (the
copy costs about 7%), 8 threads 242 vs 200, 16 threads 315 vs 197. For
comparison, llama.cpp under `numactl --interleave=all` reached 284 tok/s at
16 threads against 319-322 for this engine. Hence the thread threshold of
the automatic rule: at least 4 threads. 2 and 4 threads are not measured;
the threshold is one constant (`Q8_NUMA_MIN_THREADS`) to move when they are.

- `q8_numa_init(mode, list)` (main.s, before `model_init`): counts the nodes
  in `/sys/devices/system/node/online` ("0", "0-1", "0,2-3"; unreadable =
  none) and keeps a mask of nodes 0..63. On by default only when more than
  one node is online and the thread count (`-t` clamped to [1, 64], or the
  default) is at least `Q8_NUMA_MIN_THREADS` (4, q8sel.inc);
  `--numa-interleave=0` / `=1` override both conditions. `--numa-online
  <list>` replaces the sysfs text (test hook). Other builds reject
  `--numa-interleave` (exit 1).
- `q8_prepare_model` (end of `model_init`, single-threaded, before
  `tp_init`): when on, `set_mempolicy(MPOL_INTERLEAVE = 3, mask, 65)`
  (aarch64 syscall 237; maxnode 65 = 64 mask bits), then every matrix that
  goes to `tp_matmul_q8_0` (the same list as the repack) is copied into a new
  anonymous mapping by `q8_register` and entered in `q8_tab`, then
  `set_mempolicy(MPOL_DEFAULT, NULL, 0)`. The policy is the calling thread's;
  pages are placed when the copy first touches them, so the copy is
  interleaved and later allocations (KV cache, worker stacks, activations)
  are not. A failing call (ENOSYS, EPERM, EINVAL: qemu-user, restricted
  containers) is ignored: the copies are still made, with the default policy.
- Plain kernels: a plain byte copy (same layout), no `madvise` (the measured
  case was 4 KiB page-cache pages). The dispatcher finds W in `q8_tab` and
  runs the selected plain kernel on the copy. Interleaved kernels: their
  repacked copy is the only copy, made under the same policy (and
  `MADV_HUGEPAGE`, as before).
- `q8_tab` is now kept sorted by W and the dispatcher does a binary search
  (113 entries for Qwen3-0.6B: 7 steps instead of a scan of up to 113 on
  every call; the plain kernels are called per chunk, often with few rows).
  The tunable repack build still scans it linearly, which works on a sorted
  table too.
- Single node, option not forced: no copy, no syscall, table empty: the plain
  kernels run exactly as before. Memory cost when on: see "Releasing the
  copied file pages".

### Releasing the copied file pages

Reported measurement (Graviton, not reproduced here): with a copy (NUMA or
the interleaved repack) peak RSS went from 629 to 1248 MB, because the file
mapping stayed resident next to the copy. Now `q8_prepare_model` calls
`q8_release_src(W, M, K)` right after each layer matrix's copy is made:
`madvise(MADV_DONTNEED)` on the pages lying wholly inside the matrix's M rows
(`[roundup(W, page), rounddown(W + M * row_stride, page))`). Pages shared
with data still read from the mapping (the per-layer norm weights between
the matrices) are kept, and so is the whole tied embedding: it is copied for
the LM head, but token lookups (`dequant_row_q8_0`) keep reading the file.
The mapping is private and never written, so a stray later read would only
fault the same bytes back in. The page size is not looked up: 4 KiB
alignment first, then 16 and 64 KiB while madvise returns EINVAL. Releasing
per matrix (not after all copies) keeps the peak at about one copy plus one
matrix. Expected for Qwen3-0.6B: every layer matrix released, the embedding
(151936 x 1088 bytes, about 165 MB) resident twice; not measured on
hardware yet. `--keep-mapped-weights` (test hook, every build) skips the
release.

`make test-rss-a64` (`tests/rss_test.py`, model from `gen_synth_model.py
--shapes rss`: 12 layers of 1.9 MB next to a 41 MB embedding) starts the
engine as a worker, waits for READY and reads VmRSS / VmHWM from
`/proc/<pid>/status`, with and without `--keep-mapped-weights`: for the NUMA
copy (r2pf512, r1legacy), il16sdot (with and without NUMA) and il8mmla, idle
and peak RSS drop by the computed page interior (22.4 MB; measured under
qemu 22.0-22.3 MB), nothing changes without a copy, and the output of a
single-shot run is the same. The e2e suites with copies (`test-numa-a64`,
`test-rt-a64`, `test-repack-e2e-a64`) run with the release.

Tests: `make test-numa-a64` (`rt_sel.py numa`: copy made or not, seen as
peak RSS growth over a no-copy run at the same thread count, for the auto
rule through `--numa-online` at -t 1, 2, 3, 4, 8, 16 and for the overrides; under qemu `-strace` that
set_mempolicy is called as interleave then default exactly when on; the
exact build's refusal; then the e2e matrix with `--numa-interleave=1` for
every kernel and without `--kernel`, byte-identical with V19).
`make test-numa-plant-a64`: a broken plain copy changes the output of every
plain kernel with `--numa-interleave=1` and not without, so the kernels do
read the copy. Not tested here: real placement across nodes (qemu-user has
no set_mempolicy; the host has one node), and the mask bits themselves
beyond the node count.

### Row independence (hard rule for every fast variant)

The float result of a row depends only on that row's bytes and on
`q8_xq`/`q8_xs`, never on r0, r1, the row's position in the range or the
other rows in a pass. So output is byte-identical across thread counts and
any dynamic chunking of rows. Checked by `fast_kernels.py` part B.

### Error bound (kernel, derived)

For a row let `s_b = fl(ws_b * xs_b)` (computed identically by all modes) and
`d_{b,j}` the exact int lane dots (8 lanes of 4 products per block). All
modes compute the same real `S = sum_b s_b * sum_j d_{b,j}`: integer parts
(sdot, addp) are exact and every block total is < 2^24, so scvtf is exact.
The float part sums terms `D * s_b` (D = a partial integer sum) with fmla
(one rounding, product exact) and fadd/faddp (one rounding each). With `h`
the most roundings any term sees and `N` the number of rounded operations:

    |computed - S| <= gamma_h * T + N * 2^-150
    T = sum_b |s_b| * sum_j |d_{b,j}|,  gamma_h = h*u/(1-h*u),  u = 2^-24
    h <= ceil(nb/4) + 8,  N <= 8*nb + 16
    |fast - exact| <= 2 * gamma_h * T + 2 * N * 2^-150

(`N * 2^-150` covers gradual underflow.) Rows whose exact result is not finite
or where `T * (1 + gamma_h)` overflows float32 are excluded from the bound
check and counted. Observed worst case: 0.15 of the bound (A2), 0.20 (A5).

### Fast-mode tests

- `fast_kernels.py` part A: matmul golden records whose processed rows have
  no -128 weight (448 of 658; rows outside [r0, r1) may hold -128, they are
  never read). V1 byte-identical with the golden; others within the bound;
  families byte-identical; rows outside the range untouched.
- Part B: random in-contract matrices (K from 32 to 16384 incl. tails,
  v1/v2, M up to 37, a saturated all-±127 matrix); each row alone, the whole
  range, every length 1-9 at offsets 0-3 and end-aligned, random, empty and
  reversed ranges: every row byte-identical with its single-row result; V1 ==
  exact; bound vs exact.
- `fast_e2e.py`: non-numeric cases (no statistics line in the golden stderr:
  usage, errors, argument parsing, chat command handling without inference)
  byte-identical under the e2e.py rules. Numeric cases: exit code and line
  counts; `--dump-logits` within `TOL = 0.04 * max|L_exact|` (an EMPIRICAL
  bound: a rounding change can flip one `quantize_x_q8_0` rounding of an
  activation, which is not small in the kernel bound's sense; worst observed
  0.0076 * max|L|); a differing output must be a near tie: the first
  differing generated token (chat turns are replayed from the printed tokens
  and checked against `ctx=N`) is reproduced with `--tokens ... --dump-logits`
  on both builds; its logits must be within TOL and, for greedy cases, the
  exact top-2 margin must be <= 2*TOL.
- `plant_bugs.py`: six mutants of `matmul.s` (wrong row accumulator in the
  2-row pass, tail dropped in the 4-row pass, fp16 scales read as fp32,
  grouping-dependent reduction order, activation scale pointer not rewound
  per row, V1 hi/lo mix-up); each must fail the kernel tests and, where the
  bug is numeric, the e2e test.

## Worker mode (`--worker`)

`asm-llm -m MODEL [-t N] [-c CTX] --worker` turns the binary into a
long-lived worker that a front end (`server/`) drives over stdin/stdout with
binary frames, one request at a time. The flag is additive: without it the
CLI and REPL are unchanged (all e2e cases byte-identical; the usage text does
not mention the flag, because changing it would change the usage cases).
In worker mode `-p`, `-n`, `--chat`, `--think`, `--raw`, `--tokens`,
`--temp`, `--topp`, `--seed`, `--dump-logits` and `--print-tokens` are
ignored; every request carries its own settings. Nothing is written to
stderr and nothing is written to disk.

### Framing

All integers little-endian. Every frame is an 8-byte header plus payload:

| off | type | field |
|---|---|---|
| 0 | u32 | payload length (bytes after the header), at most 65536 |
| 4 | u8 | protocol version, 1 |
| 5 | u8 | frame type |
| 6 | u16 | reserved, 0 |

Front end -> engine: `0x01` GENERATE, `0x02` CANCEL (empty payload).
Engine -> front end: `0x81` READY, `0x82` TOKEN, `0x83` DONE, `0x84` ERROR.

**READY** (sent once after the model is loaded and the pool started;
36 bytes): u32 protocol version, vocab size, context length (`max_seq`
after `-c`), max prompt tokens (8192), max generated tokens (8192), EOS id 1,
EOS id 2, `-t` value as given, threads in the pool.

**GENERATE** payload: 32 fixed bytes, then `n_segments` segments.

| off | type | field |
|---|---|---|
| 0 | u32 | flags: bit 0 RESET (new conversation: KV position 0), bit 1 THINK (for CHAT segments), bit 2 SEED (reseed the sampler); other bits must be 0 |
| 4 | u32 | max_tokens, 0..8192 |
| 8 | f32 | temperature, 0..100 (0 = greedy) |
| 12 | f32 | top_p, (0, 1] |
| 16 | u64 | seed (used with SEED; 0 is treated as 1, like `--seed`) |
| 24 | u32 | n_segments, 1..4096 |
| 28 | u32 | reserved, 0 |

Segment: u32 kind, u32 n, then data (no padding).
Kind 1 TOKENS: n token ids (u32 each, each < vocab size).
Kind 2 TEXT: n bytes of UTF-8 (any bytes), encoded with the built-in BPE, no
template (as `--raw`). Kind 3 CHAT: n bytes, no NUL, wrapped exactly like a
CLI prompt (`tok_build_chat_prompt`: user turn, assistant header, empty think
block unless THINK). Segments are concatenated into the prompt.

Validation, in order; a failure answers with ERROR and the worker keeps
serving: fixed part present, flags, max_tokens, temperature, top_p (NaN is
rejected), reserved, segment count; every segment header and its data must
lie inside the payload; token ids < vocab; the prompt buffer (8192 tokens)
must hold every segment without truncation (TEXT: n bytes <= free slots,
since BPE starts from one token per byte; CHAT: n + 16 <= free slots, the
template's reserve); no bytes after the last segment; total tokens >= 1 and
<= context length.

A valid request runs through the CLI's own `run_tokens` with `opt_chat = 1`,
so without RESET the KV cache continues from the previous request exactly as
in the `--chat` REPL, including the REPL's automatic reset when
`pos + n_prompt + 64 >= max_seq` (reported in DONE flags) and the closing
`<|im_end|>\n` it feeds after each reply. The sampler state persists between
requests unless SEED is set (as in the REPL).

**TOKEN** (one per generated token, written as soon as it is sampled):
u32 token id, u32 n, n raw token bytes (a token can hold part of a UTF-8
sequence; the front end must buffer). EOS tokens are not sent.

**DONE** (40 bytes, ends every request that started generating):

| off | type | field |
|---|---|---|
| 0 | u32 | stop reason: 1 EOS, 2 max_tokens, 3 context full, 4 cancelled, 5 error |
| 4 | u32 | flags: bit 0 KV cache was reset before prefill (context full), bit 1 KV cache discarded (cancel during prefill) |
| 8 | u32 | prompt tokens processed |
| 12 | u32 | generated tokens (= number of TOKEN frames) |
| 16 | u64 | prefill nanoseconds |
| 24 | u64 | decode nanoseconds |
| 32 | u32 | KV position after the request |
| 36 | u32 | context length |

**ERROR**: u32 code, u32 n, n bytes of ASCII message. Codes: 1 bad frame
header (reserved bits, CANCEL with payload), 2 unsupported version, 3 frame
too large, 4 unknown frame type, 5 invalid request field, 6 malformed
segment list, 7 token id out of range, 8 prompt too long, 9 empty prompt,
10 unexpected frame during generation, 11 truncated frame. Codes 2, 3, 10
and 11 are fatal: the worker sends ERROR and exits with status 5 (after a
bad length or version it cannot find the next frame boundary). All others
reject one request.

### Cancellation and end of input

Between tokens (after each TOKEN frame) and before each prefill token the
worker polls stdin with `ppoll` and a zero timeout (one syscall per token).
If a frame is pending it reads its header: CANCEL stops the request with
reason 4. During decode the last emitted token is fed and `<|im_end|>\n`
closed into the KV cache exactly as when max_tokens is reached, so the
conversation can continue; during prefill the partial prompt is dropped (KV
position 0, DONE flag bit 1). EOF stops the request with reason 4, sends
DONE and exits 0. Any other frame stops it with reason 5, then ERROR 10 and
exit 5. A CANCEL that arrives while idle is ignored (the race where the
request ended just before the cancel was sent). EOF at a frame boundary
exits 0 (`tp_shutdown`, `model_free`). A write error on stdout exits 5.

### Implementation notes

- `main.s` only: `worker_main` (frame loop, validation, prompt assembly with
  `tok_encode_bpe` / `tok_build_chat_prompt`), `w_read_exact`, `w_send_tx`,
  `w_send_error`, `w_emit_token`, `w_poll_cancel`. Static buffers in `.bss`
  (64 KiB receive buffer, chat text copy, 256-byte transmit buffer).
- `run_tokens` changes, all inert without `--worker`: stop reasons stored in
  `w_stop` at each decode exit; TOKEN frame instead of `tok_write_stdout`;
  cancel poll in prefill and decode; no trailing newline, no statistics and
  no `[chat] context full` line in worker mode; counts and KV position
  stored for DONE.
- Tests: `aarch64/tests/worker_test.py` (`make test-worker-a64`): READY;
  CHAT segment == CLI `-p` (greedy, seeded sampling, think, UTF-8), TOKENS ==
  `--tokens`, TEXT == `--raw`, the front end's template == CHAT; several
  requests per process; continue == REPL multi-turn per turn (incl. the
  automatic KV reset with a small `-c`); limits (0 / 8192 / 8193 tokens,
  context full == CLI `-c`, prompt length bounds, token range, NUL, sampling
  ranges); cancel between tokens, during prefill, idle, EOF and unexpected
  frames during generation; every error code; and a seeded fuzz pass of
  mutated, truncated, oversized and garbage frames that fails on any exit
  other than 0 or 5 (a signal shows as a negative status, also under qemu)
  or on a malformed response frame.
