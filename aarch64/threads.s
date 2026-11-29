// ============================================================================
// threads.s -- AArch64 port of shared/threads.asm: zero-libc clone() + futex()
// thread pool for matmul_q8_0_range / gqa_attn_range.
//
//   tp_init            (x0 = requested n_threads)       -> void
//   tp_shutdown        ()                               -> void
//   tp_matmul_q8_0     (x0 W, x1 x (f32), x2 out (f32), x3 M, x4 K)
//                      quantize_x_q8_0(x, K) ONCE on the caller, then out[r] for
//                      r in [0, M) via matmul_q8_0_range(W, x, out, K, r0, r1)
//   tp_gqa_attn        (x0 layer_kv_base, x1 pos, x2 (gqa_ratio << 32) | scale_bits,
//                       x3 n_heads)
//                      heads [0, n_heads) via gqa_attn_range(x0, x1, x2, h0, h1)
//   tp_default_threads ()  -> x0 = popcount(sched_getaffinity) clamped to
//                      [1, MAX_THREADS] (A64-only helper for main.s's -t default)
//   tp_get_nthreads    ()  -> x0 = threads in the running pool (incl. main;
//                      1 if none / after tp_shutdown), for test drivers
//   tp_spin_limit      (.rodata u32) = A64_SPIN_LIMIT, for test drivers
//
// All entry points are AAPCS64 (clobber only x0-x17, v0-v7, v16-v31; never x18).
//
// Architecture (same as x86):
//   - n_threads - 1 workers via raw SYS_clone with CLONE_VM|CLONE_FS|
//     CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD and private mmap'd stacks.
//     The worker tid is inherited in callee-saved x21 (clone copies the
//     register file; only x0 and sp differ in the child), so nothing is popped
//     from the new stack; sp = stack top (page aligned, so 16-byte aligned).
//   - Job publish: plain stores of the job fields, then the generation word is
//     bumped with LDADDAL (release half orders the field stores before it).
//     Workers poll the generation with LDAR (acquire), then read the fields.
//   - Per-worker completion slots, one cache line each (128-byte stride: the
//     L2 line size of Apple cores; Neoverse lines are 64 B): the worker STLRs
//     the generation it finished, the main thread LDARs every slot.
//   - Spin-then-futex wait, on BOTH sides (x86 lets the main thread spin
//     forever in its join). Spins are bounded by a poll count and a timer
//     budget. Worker sleep/wake is a Dekker (store-buffering) pattern between
//     tp_waiters and the generation; join sleep/wake is a second one between
//     the done slots and tp_join's JOIN_WAIT flag. Each side writes its own
//     word, executes DMB ISH, then reads the other side's word.
//   - Same static ceiling partition as x86 FAST_Q8, so bytes are identical at
//     every thread count.
//   - tp_shutdown sets stop, bumps the generation, wakes everyone and (unlike
//     x86, which returns at once) waits until every worker has acknowledged on
//     its done slot that it is leaving, then unmaps the worker stacks. After a
//     worker's ack it touches no stack and nothing tp_init resets (only the
//     join-wake check on static tp_join), so tp_init may be called again. See DESIGN.md "Phase 4: ordering argument".
// ============================================================================

        .arch   armv8.2-a+dotprod       // ARMv8.1+ includes LSE (ldaddal)
        .include "constants.inc"

// Spin bounds before blocking on a futex. A spin ends at whichever comes
// first: A64_SPIN_LIMIT polls (ldar + isb), or a time budget measured with the
// generic timer (cntvct_el0 / cntfrq_el0), so the default does not depend on
// how long `isb` takes on a given core:
//   A64_SPIN_US       worker waiting for the next job        (default 50 us)
//   A64_JOIN_SPIN_US  main thread waiting for a done slot    (default 50 us)
//   A64_SPIN_LIMIT    poll-count cap for both                (default 1000000;
//                     the tiny-spin test builds use 2 to force the futex paths;
//                     0 = straight to the futex path after one poll)
// Override at assembly time: as --defsym NAME=N (Makefile: make ... NAME=N).
        .ifndef A64_SPIN_LIMIT
        .equ    A64_SPIN_LIMIT, 1000000
        .endif
        .ifndef A64_SPIN_US
        .equ    A64_SPIN_US, 50
        .endif
        .ifndef A64_JOIN_SPIN_US
        .equ    A64_JOIN_SPIN_US, 50
        .endif

// Work distribution. Default: dynamic chunk claiming -- every participant
// (main thread included) claims the next chunk of rows / heads from a shared
// generation-tagged counter until the job is exhausted, so a slow or
// descheduled thread holds at most one chunk. Rows (heads) are independent,
// so who computes which row never changes the output bytes.
//   A64_STATIC_PARTITION=1  x86's static ceiling partition per tid instead
//   A64_MM_CHUNK_MIN        min rows per matmul chunk            (default 16)
//   A64_CHUNKS_PER_THREAD   target chunks per thread per matmul  (default 4):
//                           chunk = max(MIN, ceil(M / (N * CHUNKS_PER_THREAD)))
//   A64_ATTN_CHUNK          heads per attention chunk            (default 1)
        .ifndef A64_STATIC_PARTITION
        .equ    A64_STATIC_PARTITION, 0
        .endif
        .ifndef A64_MM_CHUNK_MIN
        .equ    A64_MM_CHUNK_MIN, 16
        .endif
        .ifndef A64_CHUNKS_PER_THREAD
        .equ    A64_CHUNKS_PER_THREAD, 4
        .endif
        .ifndef A64_ATTN_CHUNK
        .equ    A64_ATTN_CHUNK, 1
        .endif

        // tp_ctl layout (one 128-byte line, written by the main thread only)
        .equ    CTL_GEN,   0            // u32 generation / futex word
                                        // offset 4: unused
        .equ    CTL_N,     8            // u64 thread count (incl. main)
        .equ    CTL_W,     16
        .equ    CTL_X,     24
        .equ    CTL_OUT,   32
        .equ    CTL_M,     40
        .equ    CTL_K,     48           // 0 -> gqa_attn_range job (as x86)
        .equ    CTL_SPIN_TICKS, 56      // u64 worker spin budget (timer ticks)
        .equ    CTL_JOIN_TICKS, 64      // u64 join spin budget (timer ticks)
        .equ    CTL_CHUNK, 72           // u64 rows (heads) per claim, this job
        .equ    CTL_STOP,  80           // u64 0, or (1 << 32) | shutdown generation
        // tp_claim line (dynamic mode): RMW'd by every participant during a job
        .equ    CLAIM_WORD, 0           // u64 (generation << 32) | next row
        .equ    CLAIM_DONE, 8           // u64 rows completed in this job
        // tp_join line: written by workers only while main sleeps in a join
        .equ    JOIN_WORD,  0           // u32 futex word, incremented per wake
        .equ    JOIN_WAIT,  4           // u32 main thread is in the join sleep path
        .equ    DONE_SHIFT, 7           // 128-byte done slots
        .equ    CPUSET_BYTES, 1024      // sched_getaffinity buffer: 8192 CPUs
        // x86 flags (CLONE_THREAD_FLAGS) | CLONE_SYSVSEM. CLONE_SYSVSEM only
        // shares SysV semaphore undo lists (unused here), but qemu-user's
        // do_fork() rejects a CLONE_VM clone with EINVAL unless the full glibc
        // thread set VM|FS|FILES|SIGHAND|THREAD|SYSVSEM is present.
        .equ    CLONE_SYSVSEM, 0x00040000
        .equ    A64_CLONE_FLAGS, CLONE_THREAD_FLAGS | CLONE_SYSVSEM

        .text
        .global tp_init
        .global tp_shutdown
        .global tp_matmul_q8_0
        .global tp_gqa_attn
        .global tp_default_threads
        .global tp_spin_limit
        .global tp_get_nthreads

.macro  ADDR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm

// reg = A64_SPIN_LIMIT (poll-count cap)
.macro  SPIN_CAP reg
        movz    \reg, #(A64_SPIN_LIMIT & 0xFFFF)
        movk    \reg, #((A64_SPIN_LIMIT >> 16) & 0xFFFF), lsl #16
.endm

// x0 = futex word; FUTEX_WAKE_PRIVATE, wake all
.macro  FUTEX_WAKE_ALL_X0
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     w2, #FUTEX_WAKE_ALL
        mov     x3, #0
        mov     x4, #0
        mov     x5, #0
        mov     x8, #SYS_futex
        svc     #0
.endm

// ----------------------------------------------------------------------------
// void tp_init(uint64 n_threads)
// Clamp to [1, MAX_THREADS] with signed compares (as x86), reset the shared
// words, spawn tids 1 .. n-1. On a failed mmap/clone at tid k, n becomes k.
// Must not be called while a pool is running (call tp_shutdown first).
// ----------------------------------------------------------------------------
        .type tp_init, %function
tp_init:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]

        cmp     x0, #1
        b.ge    1f
        mov     x0, #1
1:
        cmp     x0, #MAX_THREADS
        b.le    2f
        mov     x0, #MAX_THREADS
2:
        ADDR    x19, tp_ctl
        str     x0, [x19, #CTL_N]
        mrs     x9, cntfrq_el0                  // timer frequency (Hz)
        movz    x10, #0x4240
        movk    x10, #0xF, lsl #16              // 1e6
        mov     x11, #A64_SPIN_US
        mul     x11, x11, x9
        udiv    x11, x11, x10
        str     x11, [x19, #CTL_SPIN_TICKS]
        mov     x11, #A64_JOIN_SPIN_US
        mul     x11, x11, x9
        udiv    x11, x11, x10
        str     x11, [x19, #CTL_JOIN_TICKS]
        ADDR    x9, tp_join
        str     wzr, [x9, #JOIN_WAIT]           // (JOIN_WORD is never reset)
        str     wzr, [x19, #CTL_GEN]
        str     xzr, [x19, #CTL_STOP]
        ADDR    x9, tp_waiters
        str     wzr, [x9]

        // Clear the per-worker completion slots
        ADDR    x9, tp_done_arr
        mov     x10, #0
3:
        lsl     x11, x10, #DONE_SHIFT
        str     wzr, [x9, x11]
        add     x10, x10, #1
        cmp     x10, #MAX_THREADS
        b.lo    3b

        cmp     x0, #1
        b.le    .Lti_done

        // Everything above is published to each worker by clone() itself
        // (the child starts after the syscall; the kernel's task creation
        // orders the parent's earlier stores before the child's first access).
        mov     x20, x0                         // total threads
        mov     x21, #1                         // worker tid = 1 .. n-1
.Lti_spawn:
        cmp     x21, x20
        b.hs    .Lti_done

        mov     x0, #WORKER_STACK_SIZE
        bl      sys_mmap_anon
        tbnz    x0, #63, .Lti_fail
        ADDR    x9, tp_stacks
        str     x0, [x9, x21, lsl #3]
        add     x1, x0, #WORKER_STACK_SIZE      // child sp = stack top (16B aligned)

        movz    x0, #(A64_CLONE_FLAGS & 0xFFFF)
        movk    x0, #(A64_CLONE_FLAGS >> 16), lsl #16
        mov     x2, #0                          // parent_tid
        mov     x3, #0                          // tls
        mov     x4, #0                          // child_tid
        mov     x8, #SYS_clone
        svc     #0
        cbz     x0, .Lworker_entry              // child: x21 = its tid
        tbnz    x0, #63, .Lti_clone_fail

        add     x21, x21, #1
        b       .Lti_spawn

.Lti_clone_fail:
        // Give back the stack that no thread uses (x86 leaks it).
        ADDR    x9, tp_stacks
        ldr     x0, [x9, x21, lsl #3]
        str     xzr, [x9, x21, lsl #3]
        mov     x1, #WORKER_STACK_SIZE
        bl      sys_munmap
.Lti_fail:
        // tids 1 .. x21-1 exist; they read CTL_N only after a later LDADDAL
        // publish (acquire on their side), so this plain store is enough.
        str     x21, [x19, #CTL_N]
.Lti_done:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// ----------------------------------------------------------------------------
// Worker thread (own mmap'd stack, never returns).
// x19 = tid, x20 = &tp_ctl (generation at offset 0), w21 = my_gen,
// w22 = spin counter, x23 = r0, x24 = r1 (static mode), x25 = &done slot,
// x26 = &tp_waiters, x27 = spin deadline (cntvct)
// ----------------------------------------------------------------------------
.Lworker_entry:
        mov     x29, #0                         // no frame chain into the parent stack
        mov     x30, #0
        mov     x19, x21                        // tid (inherited register)
        ADDR    x20, tp_ctl
        ADDR    x26, tp_waiters
        ADDR    x25, tp_done_arr
        add     x25, x25, x19, lsl #DONE_SHIFT
        mov     w21, #0                         // my_gen = 0 (tp_init reset gen to 0)

.Lw_wait:
        SPIN_CAP w22
        mrs     x27, cntvct_el0
        ldr     x9, [x20, #CTL_SPIN_TICKS]
        add     x27, x27, x9                    // spin deadline
.Lw_spin:
        ldar    w0, [x20]                       // acquire: generation
        cmp     w0, w21
        b.ne    .Lw_got
        cbz     w22, .Lw_sleep
        isb                                     // spin hint (x86 pause)
        sub     w22, w22, #1
        mrs     x9, cntvct_el0
        cmp     x9, x27
        b.lo    .Lw_spin

.Lw_sleep:
        // Dekker side A: waiters++ ; full barrier ; re-read generation.
        mov     w9, #1
        ldaddal w9, w10, [x26]
        dmb     ish
        ldar    w0, [x20]
        cmp     w0, w21
        b.ne    .Lw_unwait                      // a job was published meanwhile

        mov     x0, x20                         // futex(&gen, WAIT_PRIVATE, my_gen, NULL)
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     w2, w21
        mov     x3, #0
        mov     x4, #0
        mov     x5, #0
        mov     x8, #SYS_futex
        svc     #0                              // 0, -EAGAIN (gen moved) or -EINTR

.Lw_unwait:
        mov     w9, #-1
        ldaddal w9, w10, [x26]                  // waiters--
        b       .Lw_wait                        // re-poll with LDAR (never trust the futex)

.Lw_got:
        // w0 = new generation, read by the LDAR above; every job field read
        // below is ordered after it.
        ldr     x9, [x20, #CTL_STOP]
        cbnz    x9, .Lw_exit
        mov     w21, w0                         // latch the generation we run

        .if A64_STATIC_PARTITION == 0
        bl      tp_run_claims                   // w0 = G: claim chunks until exhausted
        b       .Lw_wait
        .else
        // Ceiling partition: r0 = (t*M + N-1) / N, r1 = ((t+1)*M + N-1) / N,
        // last tid r1 = M (x86 FAST_Q8).
        ldr     x10, [x20, #CTL_M]
        ldr     x11, [x20, #CTL_N]
        sub     x12, x11, #1
        mul     x9, x10, x19
        add     x9, x9, x12
        udiv    x23, x9, x11                    // r0
        add     x9, x19, #1
        cmp     x9, x11
        b.eq    1f
        mul     x9, x9, x10
        add     x9, x9, x12
        udiv    x24, x9, x11                    // r1
        b       2f
1:
        mov     x24, x10                        // last slice: r1 = M
2:
        cmp     x24, x23
        b.le    .Lw_done                        // empty range (signed, as x86 jle)

        ldr     x0, [x20, #CTL_W]
        ldr     x1, [x20, #CTL_X]
        ldr     x2, [x20, #CTL_OUT]
        ldr     x3, [x20, #CTL_K]
        cbz     x3, 3f
        mov     x4, x23
        mov     x5, x24
        bl      matmul_q8_0_range
        b       .Lw_done
3:
        mov     x3, x23                         // h0
        mov     x4, x24                         // h1
        bl      gqa_attn_range

.Lw_done:
        stlr    w21, [x25]                      // release: my slice + my reads are done
        bl      .Lw_signal_join
        b       .Lw_wait
        .endif

.Lw_exit:
        // x9 = stop word = (1 << 32) | G_s. Acknowledge with G_s taken from
        // the stop word, NOT with the generation just read: a worker late for
        // job G (possible with dynamic claiming) can read gen = G and then the
        // stop store, which tp_shutdown makes just before bumping gen to G_s.
        mov     w0, w9
        // Exit acknowledgement for tp_shutdown: the shutdown generation. After
        // it the worker touches no stack and nothing tp_init resets: only the
        // join-wake check (tp_join, static .bss, never freed), then SYS_exit.
        stlr    w0, [x25]
        bl      .Lw_signal_join                 // leaf, uses no stack
        mov     x0, #0
        mov     x8, #SYS_exit
        svc     #0
        brk     #0

// Join wake (Dekker side W2, after the completion store/RMW the main thread
// waits on): full barrier, then read the main thread's sleep flag; if set,
// bump the join futex word and wake it. Leaf: no stack; clobbers x0-x5,
// x8-x11. Also called from tp_run_claims (main thread or worker).
.Lw_signal_join:
        dmb     ish
        ADDR    x11, tp_join
        ldr     w9, [x11, #JOIN_WAIT]
        cbz     w9, 1f
        mov     w9, #1
        ldaddal w9, w10, [x11]                  // JOIN_WORD++ (offset 0)
        mov     x0, x11
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     w2, #1                          // only the main thread waits here
        mov     x3, #0
        mov     x4, #0
        mov     x5, #0
        mov     x8, #SYS_futex
        svc     #0
1:      ret
        .size tp_init, . - tp_init

// ----------------------------------------------------------------------------
// tp_join_all(w0 = generation G, x1 = n_threads): return when every
// tp_done_arr[1 .. n-1] holds G (each read with ldar). Per slot: bounded spin
// (A64_JOIN_SPIN_US / A64_SPIN_LIMIT), then the futex sleep path:
//   v = ldar JOIN_WORD ; swpal JOIN_WAIT = 1 ; dmb ish ; ldar done[t]
//   if still != G: futex_wait(&JOIN_WORD, v) ; stlr JOIN_WAIT = 0 ; re-check
// Leaf (no stack). Clobbers x0-x17.
// ----------------------------------------------------------------------------
        .type tp_join_all, %function
tp_join_all:
        mov     w6, w0
        mov     x7, x1
        ADDR    x16, tp_join
        ADDR    x9, tp_ctl
        ldr     x17, [x9, #CTL_JOIN_TICKS]
        ADDR    x9, tp_done_arr
        mov     x10, #1
1:
        cmp     x10, x7
        b.hs    9f
        add     x11, x9, x10, lsl #DONE_SHIFT
2:
        mrs     x13, cntvct_el0
        add     x13, x13, x17                   // spin deadline
        SPIN_CAP w14
3:
        ldar    w12, [x11]
        cmp     w12, w6
        b.eq    8f
        cbz     w14, 4f
        isb
        sub     w14, w14, #1
        mrs     x15, cntvct_el0
        cmp     x15, x13
        b.lo    3b
4:
        // Dekker side M2: JOIN_WAIT = 1 ; full barrier ; re-read the done slot.
        ldar    w5, [x16]                       // v = JOIN_WORD (before the flag)
        add     x15, x16, #JOIN_WAIT
        mov     w12, #1
        swpal   w12, w12, [x15]
        dmb     ish
        ldar    w12, [x11]
        cmp     w12, w6
        b.eq    5f
        mov     x0, x16                         // futex(&JOIN_WORD, WAIT_PRIVATE, v)
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     w2, w5
        mov     x3, #0
        mov     x4, #0
        mov     x5, #0
        mov     x8, #SYS_futex
        svc     #0                              // 0, -EAGAIN or -EINTR: re-check anyway
5:
        stlr    wzr, [x15]                      // JOIN_WAIT = 0
        b       2b
8:
        add     x10, x10, #1
        b       1b
9:
        ret
        .size tp_join_all, . - tp_join_all

// ----------------------------------------------------------------------------
// tp_run_claims(w0 = G)   (dynamic mode; main thread and workers)
// Claim chunks of job G from tp_claim.CLAIM_WORD = (gen << 32) | next with
// ldar + casal until the job is exhausted or superseded (tag != G), run each
// chunk, and add its row count to CLAIM_DONE with ldaddal (release). The
// thread whose addition completes the job runs the join-wake check.
// AAPCS64.
// ----------------------------------------------------------------------------
        .type tp_run_claims, %function
tp_run_claims:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     w20, w0                         // G
        ADDR    x19, tp_ctl
        ldr     x21, [x19, #CTL_M]              // M      (job G: see ordering note)
        ldr     x22, [x19, #CTL_CHUNK]          // chunk
1:
        ADDR    x9, tp_claim
        ldar    x10, [x9]                       // CLAIM_WORD
2:
        lsr     x11, x10, #32
        cmp     w11, w20
        b.ne    9f                              // superseded: job G is over
        and     x12, x10, #0xFFFFFFFF           // next
        cmp     x12, x21
        b.hs    9f                              // exhausted
        add     x13, x10, x22                   // claim [next, next + chunk)
        mov     x14, x10
        casal   x14, x13, [x9]
        cmp     x14, x10
        mov     x10, x14
        b.ne    2b                              // lost the race: retry with the new value
        mov     x23, x12                        // r0
        add     x24, x12, x22
        cmp     x24, x21
        csel    x24, x21, x24, hi               // r1 = min(next + chunk, M)
        ldr     x0, [x19, #CTL_W]
        ldr     x1, [x19, #CTL_X]
        ldr     x2, [x19, #CTL_OUT]
        ldr     x3, [x19, #CTL_K]
        cbz     x3, 3f
        mov     x4, x23
        mov     x5, x24
        bl      matmul_q8_0_range
        b       4f
3:
        mov     x3, x23                         // h0
        mov     x4, x24                         // h1
        bl      gqa_attn_range
4:
        ADDR    x9, tp_claim
        add     x9, x9, #CLAIM_DONE
        sub     x10, x24, x23
        ldaddal x10, x11, [x9]                  // release: this chunk is written
        add     x11, x11, x10
        cmp     x11, x21
        b.ne    1b
        bl      .Lw_signal_join                 // last rows of job G: wake a sleeping main
        b       1b
9:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret
        .size tp_run_claims, . - tp_run_claims

// ----------------------------------------------------------------------------
// tp_wait_rows(x0 = M)   (dynamic mode; main thread)
// Return when ldar CLAIM_DONE == M. Bounded spin, then the futex sleep path:
//   v = ldar JOIN_WORD ; swpal JOIN_WAIT = 1 ; dmb ish ; ldar CLAIM_DONE
//   if still != M: futex_wait(&JOIN_WORD, v) ; stlr JOIN_WAIT = 0 ; re-check
// Leaf (no stack). Clobbers x0-x17.
// ----------------------------------------------------------------------------
        .type tp_wait_rows, %function
tp_wait_rows:
        mov     x6, x0
        ADDR    x16, tp_join
        ADDR    x9, tp_ctl
        ldr     x17, [x9, #CTL_JOIN_TICKS]
        ADDR    x11, tp_claim
        add     x11, x11, #CLAIM_DONE
2:
        mrs     x13, cntvct_el0
        add     x13, x13, x17                   // spin deadline
        SPIN_CAP w14
3:
        ldar    x12, [x11]
        cmp     x12, x6
        b.eq    9f
        cbz     w14, 4f
        isb
        sub     w14, w14, #1
        mrs     x15, cntvct_el0
        cmp     x15, x13
        b.lo    3b
4:
        ldar    w5, [x16]                       // v = JOIN_WORD (before the flag)
        add     x15, x16, #JOIN_WAIT
        mov     w12, #1
        swpal   w12, w12, [x15]
        dmb     ish
        ldar    x12, [x11]
        cmp     x12, x6
        b.eq    5f
        mov     x0, x16
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     w2, w5
        mov     x3, #0
        mov     x4, #0
        mov     x5, #0
        mov     x8, #SYS_futex
        svc     #0
5:
        stlr    wzr, [x15]                      // JOIN_WAIT = 0
        b       2b
9:
        ret
        .size tp_wait_rows, . - tp_wait_rows

// ----------------------------------------------------------------------------
// void tp_shutdown(void)
// ----------------------------------------------------------------------------
        .type tp_shutdown, %function
tp_shutdown:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]

        ADDR    x19, tp_ctl
        ldr     x20, [x19, #CTL_N]
        cmp     x20, #1
        b.le    .Lts_ret

        ldr     w10, [x19, #CTL_GEN]            // main is the only writer of gen
        add     w21, w10, #1                    // shutdown generation G_s
        mov     x9, #1
        orr     x9, x21, x9, lsl #32            // (1 << 32) | G_s (x21 zero-extended)
        str     x9, [x19, #CTL_STOP]            // plain; published by the LDADDAL
        mov     w9, #1
        ldaddal w9, w10, [x19]                  // generation++ -> G_s (release + acquire)
        dmb     ish                             // (wake is unconditional; kept for symmetry)
        mov     x0, x19
        FUTEX_WAKE_ALL_X0

        // Join: every worker stores the shutdown generation to its slot just
        // before SYS_exit (A64 addition: x86 does not wait).
        mov     w0, w21
        mov     x1, x20
        bl      tp_join_all

        // No worker touches its stack any more: unmap them.
        mov     x22, #1
5:
        cmp     x22, x20
        b.hs    6f
        ADDR    x9, tp_stacks
        ldr     x0, [x9, x22, lsl #3]
        str     xzr, [x9, x22, lsl #3]
        cbz     x0, 7f
        mov     x1, #WORKER_STACK_SIZE
        bl      sys_munmap
7:
        add     x22, x22, #1
        b       5b
6:
        mov     x9, #1                          // later tp_* calls run single-threaded
        str     x9, [x19, #CTL_N]
.Lts_ret:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
        .size tp_shutdown, . - tp_shutdown

// ----------------------------------------------------------------------------
// void tp_matmul_q8_0(const void *W, const float *x, float *out, uint64 M, uint64 K)
// ----------------------------------------------------------------------------
        .equ    DF_FRAME, 80

        .type tp_matmul_q8_0, %function
tp_matmul_q8_0:
        stp     x29, x30, [sp, #-DF_FRAME]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     x19, x0                         // W
        mov     x20, x1                         // x
        mov     x21, x2                         // out
        mov     x22, x3                         // M
        mov     x23, x4                         // K

        // Quantize x[0..K) to Q8_0 ONCE, on the caller, before any range runs
        mov     x0, x1
        mov     x1, x4
        bl      quantize_x_q8_0

        ADDR    x9, tp_ctl
        ldr     x24, [x9, #CTL_N]
        cmp     x24, #1
        b.gt    .Ldispatch

        // single thread: matmul_q8_0_range(W, x, out, K, 0, M)
        mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        mov     x3, x23
        mov     x4, #0
        mov     x5, x22
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x29, x30, [sp], #DF_FRAME
        b       matmul_q8_0_range               // tail call

// Common dispatch (frame DF_FRAME pushed by tp_matmul_q8_0 / tp_gqa_attn).
// x9 = &tp_ctl, x19 = W, x20 = x, x21 = out, x22 = M, x23 = K (0: attention),
// x24 = n_threads (> 1). Uses x25 = new generation.
.Ldispatch:
        .if A64_STATIC_PARTITION == 0
        // Dynamic: job G = gen + 1 (main is the only writer of gen). Fields,
        // chunk, CLAIM_WORD = G << 32 and CLAIM_DONE = 0 are plain stores
        // published by the ldaddal on gen, exactly like the job fields.
        ldr     w10, [x9, #CTL_GEN]
        add     w25, w10, #1                    // G (x25 zero-extended)
        mov     x10, #A64_ATTN_CHUNK
        cbz     x23, 1f
        mov     x10, #A64_CHUNKS_PER_THREAD
        mul     x10, x10, x24                   // N * chunks per thread
        add     x11, x22, x10
        sub     x11, x11, #1
        udiv    x11, x11, x10                   // ceil(M / (N * CPT))
        mov     x10, #A64_MM_CHUNK_MIN
        cmp     x11, x10
        csel    x10, x11, x10, hi
1:
        str     x10, [x9, #CTL_CHUNK]
        str     x19, [x9, #CTL_W]
        str     x20, [x9, #CTL_X]
        str     x21, [x9, #CTL_OUT]
        str     x22, [x9, #CTL_M]
        str     x23, [x9, #CTL_K]
        ADDR    x11, tp_claim
        lsl     x12, x25, #32
        str     x12, [x11, #CLAIM_WORD]
        str     xzr, [x11, #CLAIM_DONE]
        mov     w10, #1
        ldaddal w10, w11, [x9]                  // publish G (release)
        dmb     ish                             // Dekker side B (worker sleep)
        ADDR    x10, tp_waiters
        ldr     w10, [x10]
        cbz     w10, 2f
        mov     x0, x9
        FUTEX_WAKE_ALL_X0
2:
        mov     w0, w25
        bl      tp_run_claims                   // main thread claims chunks too
        mov     x0, x22
        bl      tp_wait_rows                    // every claimed chunk completed
        b       .Ldisp_ret
        .else
        str     x19, [x9, #CTL_W]
        str     x20, [x9, #CTL_X]
        str     x21, [x9, #CTL_OUT]
        str     x22, [x9, #CTL_M]
        str     x23, [x9, #CTL_K]

        // Publish: generation++ with release (orders the field stores and all
        // earlier input writes -- q8_xq/q8_xs, KV rows, buf_q -- before it).
        mov     w10, #1
        ldaddal w10, w11, [x9]
        add     w25, w11, #1                    // new generation

        // Dekker side B: generation RMW ; full barrier ; read waiters.
        dmb     ish
        ADDR    x10, tp_waiters
        ldr     w10, [x10]
        cbz     w10, 1f
        mov     x0, x9
        FUTEX_WAKE_ALL_X0
1:
        // Main thread = tid 0: rows/heads [0, ceil(M / N))
        add     x9, x22, x24
        sub     x9, x9, #1
        udiv    x9, x9, x24
        cbz     x9, .Ljoin
        mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        cbz     x23, 2f
        mov     x3, x23
        mov     x4, #0
        mov     x5, x9
        bl      matmul_q8_0_range
        b       .Ljoin
2:
        mov     x3, #0                          // h0
        mov     x4, x9                          // h1
        bl      gqa_attn_range

.Ljoin:
        // Wait for tid 1 .. n-1 to store the new generation (acquire each).
        mov     w0, w25
        mov     x1, x24
        bl      tp_join_all
        .endif
.Ldisp_ret:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x29, x30, [sp], #DF_FRAME
        ret
        .size tp_matmul_q8_0, . - tp_matmul_q8_0

// ----------------------------------------------------------------------------
// void tp_gqa_attn(uint64 layer_kv_base, uint64 pos, uint64 scale_gqa_packed,
//                  uint64 n_heads)                 (K = 0 marks an attention job)
// ----------------------------------------------------------------------------
        .type tp_gqa_attn, %function
tp_gqa_attn:
        ADDR    x9, tp_ctl
        ldr     x10, [x9, #CTL_N]
        cmp     x10, #1
        b.le    1f
        stp     x29, x30, [sp, #-DF_FRAME]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x22, x3                         // M = n_heads
        mov     x23, #0                         // K = 0 -> attention
        mov     x24, x10
        b       .Ldispatch
1:
        mov     x4, x3                          // h1 = n_heads
        mov     x3, #0                          // h0 = 0
        b       gqa_attn_range                  // tail call
        .size tp_gqa_attn, . - tp_gqa_attn

// ----------------------------------------------------------------------------
// uint64 tp_default_threads(void)
// Number of CPUs in this process's affinity mask (raw sched_getaffinity +
// popcount), clamped to [1, MAX_THREADS]. If the syscall fails: 32, the x86
// default. Clobbers x0-x5, x8, v0.
// ----------------------------------------------------------------------------
        .type tp_default_threads, %function
tp_default_threads:
        mov     x0, #0                          // pid 0 = calling thread
        mov     x1, #CPUSET_BYTES
        ADDR    x2, tp_cpuset
        mov     x8, #SYS_sched_getaffinity
        svc     #0                              // -> bytes written, or -errno
        cmp     x0, #0
        b.le    3f
        mov     x3, #0                          // count
        mov     x4, #0                          // byte index
1:
        cmp     x4, x0
        b.hs    2f
        ldr     b0, [x2, x4]
        cnt     v0.8b, v0.8b
        umov    w5, v0.b[0]
        add     x3, x3, x5
        add     x4, x4, #1
        b       1b
2:
        mov     x0, x3
        cmp     x0, #1
        b.ge    4f
        mov     x0, #1
4:
        cmp     x0, #MAX_THREADS
        b.le    5f
        mov     x0, #MAX_THREADS
5:
        ret
3:
        mov     x0, #32
        ret
        .size tp_default_threads, . - tp_default_threads

// ----------------------------------------------------------------------------
// uint64 tp_get_nthreads(void)        (test drivers; main thread only)
// ----------------------------------------------------------------------------
        .type tp_get_nthreads, %function
tp_get_nthreads:
        ADDR    x9, tp_ctl
        ldr     x0, [x9, #CTL_N]
        ret
        .size tp_get_nthreads, . - tp_get_nthreads

        .section .rodata
        .balign 4
tp_spin_limit:
        .word   A64_SPIN_LIMIT

        .bss
        .balign 128
tp_ctl:
        .skip   128                     // gen, stop, n, W, x, out, M, K (one line)
tp_waiters:
        .skip   128                     // u32 sleeping-or-about-to-sleep workers (own line)
tp_join:
        .skip   128                     // u32 JOIN_WORD (futex), u32 JOIN_WAIT (own line)
tp_claim:
        .skip   128                     // u64 CLAIM_WORD, u64 CLAIM_DONE (own line)
tp_done_arr:
        .skip   MAX_THREADS * 128       // u32 per worker, 128-byte stride
tp_stacks:
        .skip   MAX_THREADS * 8         // mmap'd worker stack bases (0 = none)
tp_cpuset:
        .skip   CPUSET_BYTES
