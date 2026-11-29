// ============================================================================
// tp_stress.s -- thread-pool stress driver for aarch64/threads.s.
// Static, no libc, raw syscalls. Links with threads.o, matmul.o, math.o,
// syscalls.o and transformer.o (for gqa_attn_range / g_ctx; no model is loaded:
// the g_ctx fields gqa_attn_range reads are set per job).
//
// Issues matmul (tp_matmul_q8_0) and attention (tp_gqa_attn) jobs back to back
// with random shapes, including M = 0, M < n_threads, M = N, N+1, 2N-1, 2N+1
// (some workers get empty ranges), and checks after EVERY job that
//   - the output equals the single-threaded result, computed first on the
//     calling thread by the range function itself into a second arena, and
//   - no byte outside the job's outputs changed: both arenas are filled with
//     the same per-job random 32-bit poison over [0, hi) where hi covers this
//     job's and the previous job's output extent plus a guard, then the two
//     arenas are compared byte for byte over [0, hi).
// Inputs (x vector, scale format, offsets / alignment of W, q, KV base) are
// re-randomised per job, so stale results from an earlier job never match.
//
// Usage: tp_stress [-t threads] [-s seconds] [-i max_jobs] [-m mixed|matmul|attn]
//                  [-z mixed|small|large] [-p pause_us] [-P pause_every]
//                  [-r reinit_every] [-S seed] [-w watchdog_seconds]
//   -s 0 and -i 0 mean "no limit" (if both are 0, -s 10 is used).
//   -p/-P: nanosleep pause_us after every pause_every-th job (futex path).
//   -r: tp_shutdown + tp_init every reinit_every jobs; the new pool size
//       alternates between a random value in [1, threads] and threads.
//   -w: progress watchdog (default 10, 0 = off): a separate clone()d thread
//       (not part of the pool) wakes every w seconds; if no job completed since
//       its last check it reports a hang (e.g. a lost futex wakeup: a pool
//       thread asleep forever) and exits 4. It uses nanosleep, not signals:
//       a signal would interrupt the stuck futex_wait and the pool's re-check
//       loop would then "recover", hiding the bug.
// Diagnostics (see DESIGN.md "Diagnostics and isolation builds"): arenas alternate between two pairs per
// job, so after job j passes, the pair of job j-1 is compared AGAIN (catches a
// late write into a job that already returned). On a mismatch / late write /
// watchdog the driver prints the job parameters, the pool state
// (tp_dbg_dump: words, claim word, per-thread state with A64_TP_DEBUG=1) and,
// for a mismatch, the differing 32-bit word classified as
// poison (never written) / adjacent-job-value / other, plus the claim-log
// entries (thread, chunk) that covered the differing row.
// Output: one summary line on stdout; on a mismatch, the job index and its
// parameters on stderr and exit code 1. Usage errors: exit 2. Pool spawned
// fewer threads than asked: exit 3. Watchdog: exit 4.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "constants.inc"

        .equ    SYS_nanosleep,  101
        .equ    WD_CLONE_FLAGS, 0x00050F00      // VM|FS|FILES|SIGHAND|THREAD|SYSVSEM
        .equ    WD_STACK,       16384

        .equ    W_POOL,         (2 << 20)       // random weight bytes
        .equ    KV_POOL,        (2 << 20)       // bytes each for K and V cache
        .equ    Q_POOL,         (64 << 10)      // bytes of random q floats
        .equ    ARENA,          (128 << 10)     // output arena (x2: test, ref)
        .equ    GUARD,          256
        .equ    JREC_Q,         20              // quads j_index .. j_gen (checked at the end)
        .equ    MAX_KB_SMALL,   4               // K <= 128
        .equ    MAX_KB_LARGE,   16              // K <= 512
        .equ    MAX_M_LARGE,    2048
        .equ    MAX_HEADS,      80
        .equ    MAX_SEQ_T,      40

        .text
        .global _start

.macro  ADDR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm
.macro  STQ reg, sym
        adrp    x9, \sym
        str     \reg, [x9, :lo12:\sym]
.endm
.macro  LDQ reg, sym
        adrp    x9, \sym
        ldr     \reg, [x9, :lo12:\sym]
.endm
.macro  PUTS fd, sym
        mov     x0, #\fd
        ADDR    x1, \sym
        bl      write_cstr
.endm
// write " name=" then the u64 in global sym, to fd
.macro  PUTKV fd, namesym, valsym
        PUTS    \fd, \namesym
        mov     x0, #\fd
        LDQ     x1, \valsym
        bl      write_u64
.endm

// ----------------------------------------------------------------------------
_start:
        ldr     x19, [sp]                       // argc
        add     x20, sp, #8                     // argv

        mov     x10, #8
        STQ     x10, o_threads
        mov     x10, #10
        STQ     x10, o_seconds
        STQ     xzr, o_iters
        STQ     xzr, o_mix
        STQ     xzr, o_size
        STQ     xzr, o_pause_us
        STQ     xzr, o_pause_every
        STQ     xzr, o_reinit
        mov     x10, #1
        STQ     x10, o_seed
        mov     x10, #10
        STQ     x10, o_watchdog

        mov     x21, #1
.Larg:
        cmp     x21, x19
        b.hs    .Largs_done
        ldr     x22, [x20, x21, lsl #3]
        ldrb    w9, [x22]
        cmp     w9, #'-'
        b.ne    .Lusage
        ldrb    w23, [x22, #1]                  // option letter
        ldrb    w9, [x22, #2]
        cbnz    w9, .Lusage
        add     x21, x21, #1
        cmp     x21, x19
        b.hs    .Lusage
        ldr     x24, [x20, x21, lsl #3]         // value
        add     x21, x21, #1
        cmp     w23, #'m'
        b.eq    .Lopt_m
        cmp     w23, #'z'
        b.eq    .Lopt_z
        ldrb    w9, [x24]
        sub     w9, w9, #'0'
        cmp     w9, #9
        b.hi    .Lusage                         // numeric options need a digit
        mov     x0, x24
        bl      parse_u64
        cmp     w23, #'t'
        b.ne    1f
        STQ     x0, o_threads
        b       .Larg
1:      cmp     w23, #'s'
        b.ne    1f
        STQ     x0, o_seconds
        b       .Larg
1:      cmp     w23, #'i'
        b.ne    1f
        STQ     x0, o_iters
        b       .Larg
1:      cmp     w23, #'p'
        b.ne    1f
        STQ     x0, o_pause_us
        b       .Larg
1:      cmp     w23, #'P'
        b.ne    1f
        STQ     x0, o_pause_every
        b       .Larg
1:      cmp     w23, #'r'
        b.ne    1f
        STQ     x0, o_reinit
        b       .Larg
1:      cmp     w23, #'w'
        b.ne    1f
        STQ     x0, o_watchdog
        b       .Larg
1:      cmp     w23, #'S'
        b.ne    .Lusage
        cbnz    x0, 2f
        mov     x0, #1                          // xorshift state must be non-zero
2:      STQ     x0, o_seed
        b       .Larg

.Lopt_m:
        mov     x0, x24
        ADDR    x1, s_mixed
        bl      str_eq
        mov     x25, #0
        cbnz    x0, 3f
        mov     x0, x24
        ADDR    x1, s_matmul
        bl      str_eq
        mov     x25, #1
        cbnz    x0, 3f
        mov     x0, x24
        ADDR    x1, s_attn
        bl      str_eq
        mov     x25, #2
        cbz     x0, .Lusage
3:      STQ     x25, o_mix
        b       .Larg
.Lopt_z:
        mov     x0, x24
        ADDR    x1, s_mixed
        bl      str_eq
        mov     x25, #0
        cbnz    x0, 3f
        mov     x0, x24
        ADDR    x1, s_small
        bl      str_eq
        mov     x25, #1
        cbnz    x0, 3f
        mov     x0, x24
        ADDR    x1, s_large
        bl      str_eq
        mov     x25, #2
        cbz     x0, .Lusage
3:      STQ     x25, o_size
        b       .Larg

.Lusage:
        PUTS    2, msg_usage
        mov     x0, #2
        bl      sys_exit_group

.Largs_done:
        // clamp threads to [1, MAX_THREADS] (what tp_init will do)
        LDQ     x0, o_threads
        cmp     x0, #1
        b.ge    1f
        mov     x0, #1
1:      cmp     x0, #MAX_THREADS
        b.le    2f
        mov     x0, #MAX_THREADS
2:      STQ     x0, o_threads
        LDQ     x0, o_seconds
        LDQ     x1, o_iters
        orr     x2, x0, x1
        cbnz    x2, 3f
        mov     x0, #10
        STQ     x0, o_seconds
3:
        LDQ     x0, o_seed
        STQ     x0, rng_state

        // ---- pools (anonymous mmaps, zeroed) ----
        mov     x0, #W_POOL
        bl      sys_mmap_anon
        tbnz    x0, #63, .Lerr_mem
        STQ     x0, p_w
        mov     x0, #KV_POOL
        bl      sys_mmap_anon
        tbnz    x0, #63, .Lerr_mem
        STQ     x0, p_k
        mov     x0, #KV_POOL
        bl      sys_mmap_anon
        tbnz    x0, #63, .Lerr_mem
        STQ     x0, p_v
        mov     x0, #Q_POOL
        bl      sys_mmap_anon
        tbnz    x0, #63, .Lerr_mem
        STQ     x0, p_q
        ADDR    x19, pair_a                     // pair_a[2], pair_b[2]
        mov     x20, #0
5:      mov     x0, #ARENA
        bl      sys_mmap_anon
        tbnz    x0, #63, .Lerr_mem
        str     x0, [x19, x20, lsl #3]          // pair_a[0], pair_a[1], pair_b[0], pair_b[1]
        add     x20, x20, #1
        cmp     x20, #4
        b.lo    5b

        // W bytes: (r & 0xBF) per byte -> int8 in [0,63] U [-128,-65], and every
        // fp16 / fp32 scale read from it is finite.
        LDQ     x19, p_w
        mov     x20, #W_POOL
        mov     x21, #0xBFBF
        movk    x21, #0xBFBF, lsl #16
        movk    x21, #0xBFBF, lsl #32
        movk    x21, #0xBFBF, lsl #48
4:      bl      rnd
        and     x0, x0, x21
        str     x0, [x19], #8
        subs    x20, x20, #8
        b.ne    4b
        LDQ     x0, p_k
        mov     x1, #KV_POOL
        bl      fill_rand_f32
        LDQ     x0, p_v
        mov     x1, #KV_POOL
        bl      fill_rand_f32
        LDQ     x0, p_q
        mov     x1, #Q_POOL
        bl      fill_rand_f32

        // ---- pool ----
        LDQ     x0, o_threads
        STQ     x0, cur_threads
        bl      tp_init
        bl      check_pool_size

        STQ     xzr, n_jobs
        STQ     xzr, n_mm
        STQ     xzr, n_attn
        STQ     xzr, n_reinit
        STQ     xzr, n_pause
        STQ     xzr, prev_hi
        ADDR    x9, pair_hi
        stp     xzr, xzr, [x9]

        bl      arm_watchdog
        bl      sys_clock_ns
        mov     x26, x0                         // t_start
        LDQ     x9, o_seconds
        movz    x10, #0xCA00
        movk    x10, #0x3B9A, lsl #16           // 1e9
        mul     x27, x9, x10                    // duration ns (0 = no limit)

        mov     x28, #0                         // job index
.Lloop:
        LDQ     x9, o_iters
        cbz     x9, 1f
        cmp     x28, x9
        b.hs    .Lfinish
1:      cbz     x27, 2f
        bl      sys_clock_ns
        sub     x0, x0, x26
        cmp     x0, x27
        b.hs    .Lfinish
2:
        // periodic re-init
        LDQ     x9, o_reinit
        cbz     x9, 3f
        cbz     x28, 3f
        udiv    x10, x28, x9
        msub    x10, x10, x9, x28
        cbnz    x10, 3f
        mov     x10, #1
        STQ     x10, stage                      // 1 = in tp_shutdown
        bl      tp_shutdown
        bl      tp_get_nthreads
        cmp     x0, #1
        b.ne    .Lerr_shutdown
        LDQ     x10, n_reinit
        add     x10, x10, #1
        STQ     x10, n_reinit
        LDQ     x0, o_threads
        tbz     x10, #0, 4f                     // even re-inits: full size
        bl      rnd_hi
        LDQ     x1, o_threads
        udiv    x2, x0, x1
        msub    x0, x2, x1, x0
        add     x0, x0, #1                      // odd: random in [1, threads]
4:      STQ     x0, cur_threads
        mov     x10, #2
        STQ     x10, stage                      // 2 = in tp_init
        bl      tp_init
        bl      check_pool_size
3:      mov     x10, #3
        STQ     x10, stage                      // 3 = in a job
        STQ     x28, j_index
        and     x11, x28, #1                    // arena pair of this job
        ADDR    x12, pair_a
        ldr     x13, [x12, x11, lsl #3]
        STQ     x13, p_a
        add     x12, x12, #16                   // pair_b
        ldr     x13, [x12, x11, lsl #3]
        STQ     x13, p_b
        eor     x10, x11, #1
        ldr     x13, [x12, x10, lsl #3]
        STQ     x13, p_b_other                  // previous job's reference arena
        ADDR    x12, pair_hi
        ldr     x13, [x12, x11, lsl #3]
        STQ     x13, prev_hi
        ldr     x13, [x12, x10, lsl #3]
        STQ     x13, hi_other
        LDQ     x9, o_mix
        cmp     x9, #1
        b.eq    5f
        cmp     x9, #2
        b.eq    6f
        bl      rnd_hi
        tbnz    x0, #0, 6f
5:      bl      job_matmul
        LDQ     x10, n_mm
        add     x10, x10, #1
        STQ     x10, n_mm
        b       7f
6:      bl      job_attn
        LDQ     x10, n_attn
        add     x10, x10, #1
        STQ     x10, n_attn
7:
        // remember this pair's extent, then re-check the PREVIOUS job's pair
        and     x11, x28, #1
        ADDR    x12, pair_hi
        LDQ     x13, prev_hi
        str     x13, [x12, x11, lsl #3]
        cbz     x28, 8f
        bl      post_check
8:      bl      save_jrec                       // jprev = this job's record
        add     x28, x28, #1
        STQ     x28, n_jobs

        // deliberate pause (lets the workers fall asleep on the futex)
        LDQ     x9, o_pause_every
        cbz     x9, .Lloop
        udiv    x10, x28, x9
        msub    x10, x10, x9, x28
        cbnz    x10, .Lloop
        LDQ     x0, o_pause_us
        bl      sleep_us
        LDQ     x10, n_pause
        add     x10, x10, #1
        STQ     x10, n_pause
        b       .Lloop

.Lfinish:
        bl      sys_clock_ns
        sub     x26, x0, x26                    // elapsed ns
        mov     x10, #4
        STQ     x10, stage
        bl      tp_shutdown                     // (still under the watchdog)
        bl      tp_get_nthreads
        cmp     x0, #1
        b.ne    .Lerr_shutdown

        PUTS    1, msg_ok
        PUTKV   1, k_jobs, n_jobs
        PUTKV   1, k_matmul, n_mm
        PUTKV   1, k_attn, n_attn
        PUTKV   1, k_threads, o_threads
        PUTKV   1, k_reinit, n_reinit
        PUTKV   1, k_pauses, n_pause
        PUTS    1, k_spin
        mov     x0, #1
        ADDR    x1, tp_spin_limit
        ldr     w1, [x1]
        bl      write_u64
        PUTS    1, k_elapsed
        ucvtf   d0, x26
        movz    x9, #0xCA00
        movk    x9, #0x3B9A, lsl #16            // 1e9
        ucvtf   d1, x9
        fdiv    d0, d0, d1
        mov     x0, #1
        bl      write_f64_2dp
        PUTS    1, msg_s_nl
        mov     x0, #0
        bl      sys_exit_group

.Lerr_mem:
        PUTS    2, msg_err_mem
        mov     x0, #2
        bl      sys_exit_group
.Lerr_shutdown:
        PUTS    2, msg_err_shutdown
        mov     x0, #3
        bl      sys_exit_group

// ----------------------------------------------------------------------------
// Watchdog thread (own stack; never touches the pool; killed by exit_group).
// ----------------------------------------------------------------------------
arm_watchdog:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        LDQ     x19, o_watchdog
        cbz     x19, 1f
        mov     x10, #-1
        STQ     x10, wd_last                    // never equals a job count
        mov     x0, #WD_STACK
        bl      sys_mmap_anon
        tbnz    x0, #63, 1f
        add     x1, x0, #WD_STACK
        movz    x0, #(WD_CLONE_FLAGS & 0xFFFF)
        movk    x0, #(WD_CLONE_FLAGS >> 16), lsl #16
        mov     x2, #0
        mov     x3, #0
        mov     x4, #0
        mov     x8, #SYS_clone
        svc     #0
        cbz     x0, .Lwd_thread                 // child (x19 = interval, inherited)
1:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

.Lwd_thread:
        mov     x29, #0
        mov     x30, #0
2:      sub     sp, sp, #16
        stp     x19, xzr, [sp]                  // timespec {w, 0}
        mov     x0, sp
        mov     x1, #0
        mov     x8, #SYS_nanosleep
        svc     #0
        add     sp, sp, #16
        adrp    x9, n_jobs
        ldr     x0, [x9, :lo12:n_jobs]
        adrp    x9, wd_last
        ldr     x1, [x9, :lo12:wd_last]
        str     x0, [x9, :lo12:wd_last]
        cmp     x0, x1
        b.ne    2b
        PUTS    2, msg_watchdog
        PUTKV   2, k_job, n_jobs
        PUTKV   2, k_threads, cur_threads
        PUTKV   2, k_type, j_type
        PUTKV   2, k_stage, stage
        PUTS    2, msg_nl
        PUTS    2, msg_wd_job
        bl      print_params                    // the job in progress (stage 3)
        PUTS    2, msg_nl
        mov     x0, #2
        bl      tp_dbg_dump
        mov     x0, #4
        bl      sys_exit_group

// ----------------------------------------------------------------------------
// check_pool_size: tp_get_nthreads() must equal cur_threads, else exit 3.
// ----------------------------------------------------------------------------
check_pool_size:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      tp_get_nthreads
        LDQ     x1, cur_threads
        cmp     x0, x1
        b.ne    1f
        ldp     x29, x30, [sp], #16
        ret
1:
        STQ     x0, j_tmp
        PUTS    2, msg_err_spawn
        PUTKV   2, k_asked, cur_threads
        PUTKV   2, k_got, j_tmp
        PUTS    2, msg_nl
        mov     x0, #3
        bl      sys_exit_group

// ----------------------------------------------------------------------------
// One matmul job. Exits the process on a mismatch.
// ----------------------------------------------------------------------------
job_matmul:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]

        mov     x10, #1
        STQ     x10, j_type
        bl      rnd_hi
        and     x0, x0, #1
        STQ     x0, j_fp16
        bl      matmul_set_fp16

        LDQ     x25, cur_threads                // N
        // size class: small (K <= 128, M <= 4N+8 with edge cases) or large
        LDQ     x9, o_size
        cmp     x9, #1
        b.eq    .Lmm_small
        cmp     x9, #2
        b.eq    .Lmm_large
        bl      rnd_hi
        and     x0, x0, #7
        cbz     x0, .Lmm_large
.Lmm_small:
        mov     x0, #MAX_KB_SMALL
        bl      rnd_mod
        add     x21, x0, #1                     // KB
        bl      pick_count                      // x0 = M from the edge distribution
        mov     x20, x0
        b       .Lmm_shape
.Lmm_large:
        mov     x0, #MAX_KB_LARGE
        bl      rnd_mod
        add     x21, x0, #1
        mov     x0, #MAX_M_LARGE
        bl      rnd_mod
        add     x20, x0, #1
.Lmm_shape:
        lsl     x21, x21, #5                    // K = KB * 32
        STQ     x20, j_m
        STQ     x21, j_k
        // row stride: fp16 K + K/16, fp32 K + K/8
        LDQ     x9, j_fp16
        mov     x10, #3
        add     x10, x10, x9                    // 3 or 4
        lsr     x11, x21, x10
        add     x22, x21, x11                   // stride
        mul     x9, x22, x20                    // bytes of W used
        mov     x10, #W_POOL
        sub     x0, x10, x9
        add     x0, x0, #1
        bl      rnd_mod
        LDQ     x9, p_w
        add     x19, x9, x0                     // W (any byte alignment)

        // fresh x[0..K)
        ADDR    x0, x_buf
        lsl     x1, x21, #2
        bl      fill_rand_f32

        // output offset and checked extent
        mov     x0, #64
        bl      rnd_mod
        mov     x23, #GUARD
        add     x23, x23, x0, lsl #2            // out offset (4-byte aligned)
        add     x24, x23, x20, lsl #2           // end
        STQ     x23, j_off
        STQ     x24, j_end
        mov     x0, x24
        bl      poison_arenas                   // fills A and B over [0, hi)

        // reference: same calls the pool makes, on this thread, into B
        ADDR    x0, x_buf
        mov     x1, x21
        bl      quantize_x_q8_0
        mov     x0, x19
        ADDR    x1, x_buf
        LDQ     x2, p_b
        add     x2, x2, x23
        mov     x3, x21
        mov     x4, #0
        mov     x5, x20
        bl      matmul_q8_0_range

        // pool: into A
        mov     x0, x19
        ADDR    x1, x_buf
        LDQ     x2, p_a
        add     x2, x2, x23
        mov     x3, x20
        mov     x4, x21
        bl      tp_matmul_q8_0
        bl      tp_get_gen
        STQ     x0, j_gen

        bl      compare_arenas

        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #96
        ret

// ----------------------------------------------------------------------------
// One attention job. Exits the process on a mismatch.
// ----------------------------------------------------------------------------
job_attn:
        stp     x29, x30, [sp, #-112]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]

        mov     x10, #2
        STQ     x10, j_type
        mov     x0, #4
        bl      rnd_mod
        add     x22, x0, #1                     // gqa ratio 1..4
        LDQ     x9, o_size
        cmp     x9, #2
        b.eq    1f
        bl      pick_count                      // heads: 0, 1, <N, N, N+1, ...
        b       2f
1:      mov     x0, #MAX_HEADS
        bl      rnd_mod
        add     x0, x0, #1
2:      cmp     x0, #MAX_HEADS
        b.le    3f
        mov     x0, #MAX_HEADS
3:      mov     x20, x0                         // n_heads
        add     x9, x20, x22
        sub     x9, x9, #1
        udiv    x21, x9, x22                    // n_kv = ceil(heads / gqa)
        // head_dim 32, 64, 96, 128. Must be a multiple of 32: saxpy_f32_avx2
        // (as x86) works in 32-float chunks, so a smaller remainder overruns
        // into the NEXT head's att_out slice -- harmless sequentially, a data
        // race when that head belongs to another thread (DESIGN.md "Kernel precondition found by the stress driver").
        mov     x0, #4
        bl      rnd_mod
        add     x0, x0, #1
        lsl     x23, x0, #5
        mov     x0, #MAX_SEQ_T
        bl      rnd_mod
        add     x24, x0, #1                     // max_seq 1..40
        mov     x0, x24
        bl      rnd_mod
        mov     x25, x0                         // pos in [0, max_seq)
        STQ     x20, j_m
        STQ     x22, j_gqa
        STQ     x23, j_hd
        STQ     x24, j_seq
        STQ     x25, j_pos

        // KV base: any 4-byte aligned offset with n_kv*seq*hd floats in the pool
        mul     x9, x21, x24
        mul     x9, x9, x23                     // floats needed
        mov     x10, #(KV_POOL / 4)
        sub     x0, x10, x9
        add     x0, x0, #1
        bl      rnd_mod
        lsl     x26, x0, #2                     // layer_kv_base (bytes)
        // q
        mul     x9, x20, x23
        mov     x10, #(Q_POOL / 4)
        sub     x0, x10, x9
        add     x0, x0, #1
        bl      rnd_mod
        LDQ     x9, p_q
        add     x27, x9, x0, lsl #2             // buf_q
        // scale bits: 0x3E000000 | random mantissa (0.125 .. 0.25)
        bl      rnd_hi
        and     x0, x0, #0x7FFFFF
        orr     x0, x0, #0x3E000000
        orr     x28, x0, x22, lsl #32           // (gqa << 32) | scale

        // arena layout: [GUARD+r] scr (heads*seq f32) [GUARD] att_out (heads*hd f32)
        mov     x0, #16
        bl      rnd_mod
        mov     x19, #GUARD
        add     x19, x19, x0, lsl #2            // scr offset
        mul     x9, x20, x24
        add     x9, x19, x9, lsl #2
        add     x11, x9, #GUARD                 // att_out offset
        STQ     x11, j_off2
        mul     x10, x20, x23
        add     x10, x11, x10, lsl #2           // end
        STQ     x19, j_off
        STQ     x10, j_end
        mov     x0, x10
        bl      poison_arenas

        // g_ctx fields read by gqa_attn_range
        ADDR    x9, g_ctx
        str     x23, [x9, #CTX_HEAD_DIM]
        str     x24, [x9, #CTX_MAX_SEQ]
        str     x27, [x9, #CTX_BUF_Q]
        LDQ     x10, p_k
        ADDR    x9, g_ctx
        str     x10, [x9, #CTX_BUF_K_CACHE]
        LDQ     x10, p_v
        ADDR    x9, g_ctx
        str     x10, [x9, #CTX_BUF_V_CACHE]

        // reference into B
        mov     x0, #0                          // arena B
        bl      set_att_bufs
        mov     x0, x26
        mov     x1, x25
        mov     x2, x28
        mov     x3, #0
        mov     x4, x20
        bl      gqa_attn_range

        // pool into A
        mov     x0, #1
        bl      set_att_bufs
        mov     x0, x26
        mov     x1, x25
        mov     x2, x28
        mov     x3, x20
        bl      tp_gqa_attn
        bl      tp_get_gen
        STQ     x0, j_gen

        bl      compare_arenas

        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #112
        ret

// set_att_bufs(x0 = 1 for arena A, 0 for arena B): g_ctx scr / att_out pointers
set_att_bufs:
        LDQ     x10, p_b
        cbz     x0, 1f
        LDQ     x10, p_a
1:      LDQ     x11, j_off
        add     x11, x10, x11
        LDQ     x12, j_off2
        add     x12, x10, x12
        ADDR    x9, g_ctx
        str     x11, [x9, #CTX_BUF_ATT_SCR]
        str     x12, [x9, #CTX_BUF_ATT_OUT]
        ret

// ----------------------------------------------------------------------------
// pick_count -> x0: edge-heavy count for N = cur_threads
//   0, 1, [1, N-1], N, N+1, 2N-1, 2N+1, or uniform [1, 4N+8]
// ----------------------------------------------------------------------------
pick_count:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        LDQ     x19, cur_threads
        mov     x0, #10
        bl      rnd_mod
        cmp     x0, #0
        b.ne    1f
        mov     x0, #0
        b       9f
1:      cmp     x0, #1
        b.ne    2f
        mov     x0, #1
        b       9f
2:      cmp     x0, #2
        b.ne    3f
        cmp     x19, #1
        b.gt    21f
        mov     x0, #1
        b       9f
21:     sub     x0, x19, #1
        bl      rnd_mod
        add     x0, x0, #1                      // M < N
        b       9f
3:      cmp     x0, #3
        b.ne    4f
        mov     x0, x19
        b       9f
4:      cmp     x0, #4
        b.ne    5f
        add     x0, x19, #1
        b       9f
5:      cmp     x0, #5
        b.ne    6f
        lsl     x0, x19, #1
        sub     x0, x0, #1
        b       9f
6:      cmp     x0, #6
        b.ne    7f
        lsl     x0, x19, #1
        add     x0, x0, #1
        b       9f
7:      lsl     x0, x19, #2
        add     x0, x0, #8
        bl      rnd_mod
        add     x0, x0, #1
9:
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ----------------------------------------------------------------------------
// poison_arenas(x0 = this job's end offset): hi = round64(max(end, prev_end) +
// GUARD); fill A and B over [0, hi) with a fresh random 32-bit pattern.
// ----------------------------------------------------------------------------
poison_arenas:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        add     x0, x0, #GUARD + 63
        and     x0, x0, #~63                    // this job's extent
        LDQ     x1, prev_hi
        STQ     x0, prev_hi
        cmp     x1, x0
        csel    x19, x1, x0, hi                 // hi = max(prev, cur)
        STQ     x19, j_hi
        bl      rnd_hi
        mov     w20, w0
        STQ     x20, j_poison
        LDQ     x0, p_a
        mov     x1, x19
        mov     w2, w20
        bl      fill32
        LDQ     x0, p_b
        mov     x1, x19
        mov     w2, w20
        bl      fill32
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// fill32(x0 ptr, x1 bytes (multiple of 64), w2 pattern)
fill32:
        dup     v0.4s, w2
1:      stp     q0, q0, [x0]
        stp     q0, q0, [x0, #32]
        add     x0, x0, #64
        subs    x1, x1, #64
        b.hi    1b
        ret

// compare_arenas: A vs B over [0, j_hi). On a difference: report, exit 1.
compare_arenas:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        LDQ     x0, p_a
        LDQ     x1, p_b
        LDQ     x2, j_hi
        bl      cmp_region
        tbnz    x0, #63, 9f
        STQ     xzr, j_late
        b       report_mismatch
9:      ldp     x29, x30, [sp], #16
        ret

// post_check: the previous job's pair (A_other vs B_other over hi_other)
// must still be identical: catches writes into a job after it returned.
post_check:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        and     x11, x28, #1
        eor     x11, x11, #1
        ADDR    x12, pair_a
        ldr     x0, [x12, x11, lsl #3]
        add     x12, x12, #16
        ldr     x1, [x12, x11, lsl #3]
        LDQ     x2, hi_other
        bl      cmp_region
        tbnz    x0, #63, 9f
        // report as the PREVIOUS job, comparing against its own pair
        mov     x19, x0                         // diff offset
        and     x11, x28, #1
        eor     x10, x11, #1
        ADDR    x12, pair_a
        ldr     x13, [x12, x10, lsl #3]
        STQ     x13, p_a
        add     x12, x12, #16
        ldr     x13, [x12, x10, lsl #3]
        STQ     x13, p_b
        ldr     x13, [x12, x11, lsl #3]
        STQ     x13, p_b_other                  // the job after it
        ADDR    x12, pair_hi
        ldr     x13, [x12, x11, lsl #3]
        STQ     x13, hi_other
        LDQ     x14, j_racy
        bl      load_jprev                      // j_* = previous job's record
        STQ     x14, j_racy
        mov     x0, x19
        mov     x10, #1
        STQ     x10, j_late
        b       report_mismatch
9:      ldp     x29, x30, [sp], #16
        ret

// cmp_region(x0 A, x1 B, x2 bytes) -> x0 = first differing byte offset, or -1.
// Sets j_racy if the differing 16-byte chunk compares equal on a re-read.
cmp_region:
        mov     x3, #0
1:      cmp     x3, x2
        b.hs    9f
        add     x8, x0, x3
        ldp     x4, x5, [x8]
        add     x8, x1, x3
        ldp     x6, x7, [x8]
        cmp     x4, x6
        ccmp    x5, x7, #0, eq
        b.ne    2f
        add     x3, x3, #16
        b       1b
9:      mov     x0, #-1
        ret
2:      add     x5, x3, #16
        mov     x10, x3
        STQ     xzr, j_racy
21:     ldrb    w4, [x0, x3]
        ldrb    w6, [x1, x3]
        cmp     w4, w6
        b.ne    3f
        add     x3, x3, #1
        cmp     x3, x5
        b.lo    21b
        mov     x11, #1                         // equal now: a concurrent writer
        STQ     x11, j_racy
        mov     x3, x10
3:      mov     x0, x3
        ret

// save_jrec / load_jprev: copy the j_* record (JREC_Q quads)
save_jrec:
        ADDR    x9, j_index
        ADDR    x10, jprev
        b       1f
load_jprev:
        ADDR    x9, jprev
        ADDR    x10, j_index
1:      mov     x11, #0
2:      ldr     x12, [x9, x11, lsl #3]
        str     x12, [x10, x11, lsl #3]
        add     x11, x11, #1
        cmp     x11, #JREC_Q
        b.lo    2b
        ret

// print_params: " type=... threads=... <job parameters> out_off=... gen=..."
print_params:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        PUTKV   2, k_job, j_index
        LDQ     x9, j_type
        cmp     x9, #1
        b.ne    1f
        PUTS    2, msg_t_matmul
        PUTKV   2, k_threads, cur_threads
        PUTKV   2, k_M, j_m
        PUTKV   2, k_K, j_k
        PUTKV   2, k_fp16, j_fp16
        b       2f
1:      PUTS    2, msg_t_attn
        PUTKV   2, k_threads, cur_threads
        PUTKV   2, k_heads, j_m
        PUTKV   2, k_gqa, j_gqa
        PUTKV   2, k_hd, j_hd
        PUTKV   2, k_seq, j_seq
        PUTKV   2, k_pos, j_pos
        PUTKV   2, k_off2, j_off2
2:      PUTKV   2, k_out, j_off
        PUTKV   2, k_end, j_end
        PUTKV   2, k_hi, j_hi
        PUTKV   2, k_poison, j_poison
        PUTKV   2, k_gen, j_gen
        ldp     x29, x30, [sp], #16
        ret

// ----------------------------------------------------------------------------
// report_mismatch(x0 = first differing byte offset in p_a vs p_b). Exit 1.
// ----------------------------------------------------------------------------
report_mismatch:
        mov     x19, x0
        STQ     x19, j_diff
        LDQ     x9, j_late
        cbz     x9, 1f
        PUTS    2, msg_late
        b       2f
1:      PUTS    2, msg_mismatch
2:      bl      print_params
        PUTKV   2, k_diff, j_diff
        // the aligned 32-bit word at the difference
        and     x20, x19, #~3
        LDQ     x9, p_a
        ldr     w21, [x9, x20]                  // got
        LDQ     x9, p_b
        ldr     w22, [x9, x20]                  // want
        PUTS    2, k_gotw
        mov     x0, #2
        mov     x1, x21
        bl      tp_dbg_hex
        PUTS    2, k_wantw
        mov     x0, #2
        mov     x1, x22
        bl      tp_dbg_hex
        PUTS    2, k_class
        LDQ     x9, j_poison
        cmp     w21, w9
        b.ne    3f
        PUTS    2, s_cl_poison
        b       5f
3:      LDQ     x9, hi_other
        cmp     x20, x9
        b.hs    4f
        LDQ     x9, p_b_other
        ldr     w10, [x9, x20]
        cmp     w21, w10
        b.ne    4f
        PUTS    2, s_cl_adj
        b       5f
4:      PUTS    2, s_cl_other
5:
        // which row / head, and who claimed it
        LDQ     x10, j_off
        cmp     x19, x10
        b.lo    .Lrm_guard
        LDQ     x9, j_type
        cmp     x9, #1
        b.ne    6f
        LDQ     x11, j_end
        cmp     x19, x11
        b.hs    .Lrm_guard
        sub     x23, x19, x10
        lsr     x23, x23, #2                    // matmul row
        PUTS    2, k_row
        b       .Lrm_claims
6:      LDQ     x11, j_seq                      // attention: scratch region?
        LDQ     x12, j_m
        mul     x13, x11, x12
        add     x13, x10, x13, lsl #2           // end of scr
        cmp     x19, x13
        b.hs    7f
        sub     x23, x19, x10
        lsl     x11, x11, #2
        udiv    x23, x23, x11
        PUTS    2, k_scrhead
        b       .Lrm_claims
7:      LDQ     x10, j_off2
        cmp     x19, x10
        b.lo    .Lrm_guard
        LDQ     x11, j_end
        cmp     x19, x11
        b.hs    .Lrm_guard
        sub     x23, x19, x10
        LDQ     x11, j_hd
        lsl     x11, x11, #2
        udiv    x23, x23, x11
        PUTS    2, k_outhead
.Lrm_claims:
        mov     x0, #2
        mov     x1, x23
        bl      write_u64
        PUTS    2, k_claims
        mov     x0, #2
        LDQ     x1, j_gen
        mov     x2, x23
        bl      tp_dbg_claims
        b       8f
.Lrm_guard:
        PUTS    2, k_guard
8:      LDQ     x9, j_racy
        cbz     x9, 9f
        PUTS    2, msg_racy
9:      PUTS    2, msg_nl
        mov     x0, #2
        bl      tp_dbg_dump
        mov     x0, #1
        bl      sys_exit_group

// ----------------------------------------------------------------------------
// rnd -> x0 (xorshift64*). Clobbers x9-x11.
// ----------------------------------------------------------------------------
rnd:
        adrp    x9, rng_state
        ldr     x10, [x9, :lo12:rng_state]
        eor     x10, x10, x10, lsr #12
        eor     x10, x10, x10, lsl #25
        eor     x10, x10, x10, lsr #27
        str     x10, [x9, :lo12:rng_state]
        movz    x11, #0xDD1D
        movk    x11, #0x4F6C, lsl #16
        movk    x11, #0xF491, lsl #32
        movk    x11, #0x2545, lsl #48
        mul     x0, x10, x11
        ret

// rnd_hi -> x0 = high 32 bits of rnd. Clobbers x9-x11.
rnd_hi:
        stp     x29, x30, [sp, #-16]!
        bl      rnd
        lsr     x0, x0, #32
        ldp     x29, x30, [sp], #16
        ret

// rnd_mod(x0 = n > 0) -> x0 in [0, n). Clobbers x9-x12.
rnd_mod:
        stp     x29, x30, [sp, #-16]!
        mov     x12, x0
        bl      rnd
        lsr     x0, x0, #16
        udiv    x9, x0, x12
        msub    x0, x9, x12, x0
        ldp     x29, x30, [sp], #16
        ret

// fill_rand_f32(x0 ptr, x1 bytes, multiple of 4): floats in [-2, 2)
fill_rand_f32:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, x1
        movz    w9, #0x3080, lsl #16            // 2^-30
        fmov    s1, w9
1:      cbz     x20, 2f
        bl      rnd
        asr     x0, x0, #32
        scvtf   s0, w0
        movz    w9, #0x3080, lsl #16
        fmov    s1, w9
        fmul    s0, s0, s1
        str     s0, [x19], #4
        sub     x20, x20, #4
        b       1b
2:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// sleep_us(x0 = microseconds) via nanosleep
sleep_us:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        movz    x9, #0x4240
        movk    x9, #0xF, lsl #16               // 1e6
        udiv    x10, x0, x9                     // sec
        msub    x11, x10, x9, x0                // us
        mov     x12, #1000
        mul     x11, x11, x12                   // ns
        stp     x10, x11, [sp, #16]
        add     x0, sp, #16
        mov     x1, #0
        mov     x8, #SYS_nanosleep
        svc     #0
        ldp     x29, x30, [sp], #32
        ret

// ----------------------------------------------------------------------------
        .section .rodata
s_mixed:        .asciz "mixed"
s_matmul:       .asciz "matmul"
s_attn:         .asciz "attn"
s_small:        .asciz "small"
s_large:        .asciz "large"
msg_usage:
        .ascii  "usage: tp_stress [-t threads] [-s seconds] [-i max_jobs] [-m mixed|matmul|attn]\n"
        .ascii  "                 [-z mixed|small|large] [-p pause_us] [-P pause_every]\n"
        .asciz  "                 [-r reinit_every] [-S seed] [-w watchdog_seconds]\n"
msg_err_mem:    .asciz "tp_stress: mmap failed\n"
msg_err_spawn:  .asciz "tp_stress: pool size mismatch (clone/mmap failed?)"
msg_err_shutdown: .asciz "tp_stress: tp_get_nthreads() != 1 after tp_shutdown\n"
msg_ok:         .asciz "tp_stress: OK"
msg_watchdog:   .asciz "tp_stress: WATCHDOG no job completed within the watchdog interval (hang / lost wakeup?)"
k_type:         .asciz " last_type="
k_stage:        .asciz " stage="                // 1 tp_shutdown, 2 tp_init, 3 job, 4 final shutdown
msg_mismatch:   .asciz "tp_stress: MISMATCH"
msg_late:       .asciz "tp_stress: LATE-WRITE (previous job's output changed after it returned)"
msg_wd_job:     .asciz "tp_stress: job in progress:"
k_gen:          .asciz " gen="
k_gotw:         .asciz " got_word="
k_wantw:        .asciz " want_word="
k_class:        .asciz " class="
s_cl_poison:    .asciz "poison(never-written)"
s_cl_adj:       .asciz "adjacent-job-value(stale-fields-or-inputs?)"
s_cl_other:     .asciz "other(written-wrong)"
k_row:          .asciz " row="
k_scrhead:      .asciz " region=att_scr head="
k_outhead:      .asciz " region=att_out head="
k_claims:       .asciz " claimed_by:"
k_guard:        .asciz " region=guard(outside-output)"
msg_t_matmul:   .asciz " type=matmul"
msg_t_attn:     .asciz " type=attn"
msg_s_nl:       .asciz "s\n"
msg_nl:         .asciz "\n"
msg_racy:       .asciz " (arena changed while being compared: concurrent writer)"
k_jobs:         .asciz " jobs="
k_matmul:       .asciz " matmul="
k_attn:         .asciz " attn="
k_threads:      .asciz " threads="
k_reinit:       .asciz " reinits="
k_pauses:       .asciz " pauses="
k_spin:         .asciz " spin_limit="
k_elapsed:      .asciz " elapsed="
k_asked:        .asciz " asked="
k_got:          .asciz " got="
k_job:          .asciz " job="
k_M:            .asciz " M="
k_K:            .asciz " K="
k_fp16:         .asciz " fp16="
k_heads:        .asciz " heads="
k_gqa:          .asciz " gqa="
k_hd:           .asciz " head_dim="
k_seq:          .asciz " max_seq="
k_pos:          .asciz " pos="
k_off2:         .asciz " att_out_off="
k_out:          .asciz " out_off="
k_end:          .asciz " out_end="
k_hi:           .asciz " checked_bytes="
k_diff:         .asciz " first_diff_off="
k_gotb:         .asciz " got_byte="
k_wantb:        .asciz " want_byte="
k_poison:       .asciz " poison="

        .bss
        .balign 64
x_buf:          .skip   MAX_KB_LARGE * 32 * 4
        .balign 8
o_threads:      .skip 8
o_seconds:      .skip 8
o_iters:        .skip 8
o_mix:          .skip 8
o_size:         .skip 8
o_pause_us:     .skip 8
o_pause_every:  .skip 8
o_reinit:       .skip 8
o_seed:         .skip 8
o_watchdog:     .skip 8
wd_last:        .skip 8
stage:          .skip 8
rng_state:      .skip 8
p_w:            .skip 8
p_k:            .skip 8
p_v:            .skip 8
p_q:            .skip 8
p_a:            .skip 8
p_b:            .skip 8
cur_threads:    .skip 8
n_jobs:         .skip 8
n_mm:           .skip 8
n_attn:         .skip 8
n_reinit:       .skip 8
n_pause:        .skip 8
prev_hi:        .skip 8
j_index:        .skip 8
j_type:         .skip 8
j_fp16:         .skip 8
j_m:            .skip 8
j_k:            .skip 8
j_gqa:          .skip 8
j_hd:           .skip 8
j_seq:          .skip 8
j_pos:          .skip 8
j_off:          .skip 8
j_off2:         .skip 8
j_end:          .skip 8
j_hi:           .skip 8
j_poison:       .skip 8
j_diff:         .skip 8
j_got:          .skip 8
j_want:         .skip 8
j_tmp:          .skip 8
j_racy:         .skip 8
j_gen:          .skip 8
jrec_end:                                       // j_index .. j_gen = JREC_Q quads
jprev:          .skip JREC_Q * 8
j_late:         .skip 8
pair_a:         .skip 16
pair_b:         .skip 16
pair_hi:        .skip 16
p_b_other:      .skip 8
hi_other:       .skip 8
        .if (jrec_end - j_index) != JREC_Q * 8
        .error "JREC_Q does not match the j_* record"
        .endif
