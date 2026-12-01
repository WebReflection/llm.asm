// ============================================================================
// threads_pthread.s -- macOS worker pool for the vendored engine.
//
// Same tp_* interface as the Linux pool (macos-arm64/vendor/aarch64/threads.s),
// reimplemented with libSystem pthread mutex/condition variables:
//
//   tp_matmul_q8_0(W, x, out, M, K)
//       quantize_x_q8_0(x, K) once on the caller, then rows [0, M) split by
//       jpr5's static partition: tid t of N -> [ceil(t*M/N), ceil((t+1)*M/N)).
//   tp_gqa_attn(layer_kv_base, pos, packed, n_heads)
//       the same split over heads; packed == 0 is the DeltaNet head job.
//
// The caller is tid 0.  Workers sleep on a job condition, wake on a new
// generation, compute their slice, then bump a completion counter and signal
// the caller.  Rows and heads are independent, so output is identical at every
// thread count.  The mutex provides the acquire/release pair the weak ARM
// memory model needs (x86's TSO was implicit).
//
// Default -t: performance cores ("hw.perflevel0.logicalcpu") minus one,
// capped at 32, as upstream's automatic rule.
// ============================================================================

        .include "constants.inc"

        .text

        .global tp_init
        .global tp_shutdown
        .global tp_matmul_q8_0
        .global tp_gqa_attn
        .global tp_default_threads
        .global tp_usable_cpus
        .global tp_get_nthreads
        .global tp_set_cpus
        .global tp_set_cgroup_root
        .global tp_set_proc_cgroup
        .global tp_get_spin_us
        .global tp_affinity_cpus
        .global tp_cgroup_cpus
        .global tp_spin_limit

// ----------------------------------------------------------------------------
// int64 tp_init(int64 n) -> pool size (1..64)
// ----------------------------------------------------------------------------
        .type tp_init, @function
tp_init:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]

        mov     x19, x0
        cmp     x19, #1
        b.ge    1f
        mov     x19, #1
1:
        cmp     x19, #MAX_THREADS
        b.le    2f
        mov     x19, #MAX_THREADS
2:
        cmp     x19, #1
        b.hi    .Lti_multi

        adrp    x9, tp_n@PAGE
        mov     x10, #1
        str     x10, [x9, tp_n@PAGEOFF]
        mov     x0, #1
        b       .Lti_ret

.Lti_multi:
        // Reset shared state, then create the mutex/condition variables.
        adrp    x9, tp_gen@PAGE
        str     xzr, [x9, tp_gen@PAGEOFF]
        adrp    x9, tp_done@PAGE
        str     xzr, [x9, tp_done@PAGEOFF]
        adrp    x9, tp_stop@PAGE
        str     xzr, [x9, tp_stop@PAGEOFF]

        adrp    x0, tp_mutex@PAGE
        add     x0, x0, tp_mutex@PAGEOFF
        mov     x1, #0
        bl      _pthread_mutex_init
        adrp    x0, tp_cond_job@PAGE
        add     x0, x0, tp_cond_job@PAGEOFF
        mov     x1, #0
        bl      _pthread_cond_init
        adrp    x0, tp_cond_done@PAGE
        add     x0, x0, tp_cond_done@PAGEOFF
        mov     x1, #0
        bl      _pthread_cond_init

        mov     x20, #1                     // first tid to create
.Lti_spawn:
        cmp     x20, x19
        b.hs    .Lti_spawned
        adrp    x0, tp_threads@PAGE
        add     x0, x0, tp_threads@PAGEOFF
        add     x0, x0, x20, lsl #3
        mov     x1, #0                      // default attributes
        adrp    x2, tp_worker@PAGE
        add     x2, x2, tp_worker@PAGEOFF
        mov     x3, x20                     // arg = tid
        bl      _pthread_create
        cbnz    w0, .Lti_spawned            // stop at the first failure
        add     x20, x20, #1
        b       .Lti_spawn

.Lti_spawned:
        adrp    x9, tp_n@PAGE
        str     x20, [x9, tp_n@PAGEOFF]
        mov     x0, x20
        b       .Lti_ret

.Lti_ret:
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// ----------------------------------------------------------------------------
// void tp_shutdown(void)
// ----------------------------------------------------------------------------
        .type tp_shutdown, @function
tp_shutdown:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        adrp    x9, tp_n@PAGE
        ldr     x19, [x9, tp_n@PAGEOFF]
        cmp     x19, #1
        b.ls    .Lts_done

        adrp    x0, tp_mutex@PAGE
        add     x0, x0, tp_mutex@PAGEOFF
        bl      _pthread_mutex_lock
        adrp    x9, tp_stop@PAGE
        mov     x10, #1
        str     x10, [x9, tp_stop@PAGEOFF]
        adrp    x9, tp_gen@PAGE
        ldr     x10, [x9, tp_gen@PAGEOFF]
        add     x10, x10, #1
        str     x10, [x9, tp_gen@PAGEOFF]
        adrp    x0, tp_cond_job@PAGE
        add     x0, x0, tp_cond_job@PAGEOFF
        bl      _pthread_cond_broadcast
        adrp    x0, tp_mutex@PAGE
        add     x0, x0, tp_mutex@PAGEOFF
        bl      _pthread_mutex_unlock

        mov     x20, #1
.Lts_join:
        cmp     x20, x19
        b.hs    .Lts_destroy
        adrp    x0, tp_threads@PAGE
        add     x0, x0, tp_threads@PAGEOFF
        ldr     x0, [x0, x20, lsl #3]
        mov     x1, #0
        bl      _pthread_join
        add     x20, x20, #1
        b       .Lts_join

.Lts_destroy:
        adrp    x0, tp_cond_done@PAGE
        add     x0, x0, tp_cond_done@PAGEOFF
        bl      _pthread_cond_destroy
        adrp    x0, tp_cond_job@PAGE
        add     x0, x0, tp_cond_job@PAGEOFF
        bl      _pthread_cond_destroy
        adrp    x0, tp_mutex@PAGE
        add     x0, x0, tp_mutex@PAGEOFF
        bl      _pthread_mutex_destroy
        adrp    x9, tp_n@PAGE
        mov     x10, #1
        str     x10, [x9, tp_n@PAGEOFF]

.Lts_done:
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ----------------------------------------------------------------------------
// void tp_matmul_q8_0(const void *W, const float *x, float *out, uint64 M,
//                     uint64 K)
// ----------------------------------------------------------------------------
        .type tp_matmul_q8_0, @function
tp_matmul_q8_0:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     x19, x0                     // W
        mov     x20, x1                     // x
        mov     x21, x2                     // out
        mov     x22, x3                     // M
        mov     x23, x4                     // K

        mov     x0, x20
        mov     x1, x23
        bl      quantize_x_q8_0

        adrp    x9, tp_n@PAGE
        ldr     x24, [x9, tp_n@PAGEOFF]
        cmp     x24, #1
        b.hi    .Ltm_pool

        // Single thread: the caller does every row.
        mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        mov     x3, x23
        mov     x4, #0
        mov     x5, x22
        bl      matmul_q8_0_range
        b       .Ltm_ret

.Ltm_pool:
        mov     x0, #1                      // kind = matmul
        mov     x1, x19
        mov     x2, x20
        mov     x3, x21
        mov     x4, x22
        mov     x5, x23
        bl      tp_publish

        // Caller is tid 0: rows [0, ceil(M / N)).
        mov     x25, x24                    // N
        add     x0, x22, x25
        sub     x0, x0, #1
        udiv    x0, x0, x25                 // r1 = ceil(M/N)
        mov     x1, x0                      // r1
        mov     x0, #0                      // r0
        mov     x2, x21
        mov     x3, x23
        mov     x4, x0
        mov     x5, x1
        mov     x0, x19
        mov     x1, x20
        bl      matmul_q8_0_range

        bl      tp_join
        b       .Ltm_ret

.Ltm_ret:
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

// ----------------------------------------------------------------------------
// void tp_gqa_attn(void *layer_kv_base, uint64 pos, uint64 packed,
//                  uint64 n_heads)
// ----------------------------------------------------------------------------
        .type tp_gqa_attn, @function
tp_gqa_attn:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     x19, x0                     // kv base
        mov     x20, x1                     // pos
        mov     x21, x2                     // packed
        mov     x22, x3                     // heads

        adrp    x9, tp_n@PAGE
        ldr     x24, [x9, tp_n@PAGEOFF]
        cmp     x24, #1
        b.hi    .Lta_pool

        mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        mov     x3, #0
        mov     x4, x22
        bl      gqa_attn_range
        b       .Lta_ret

.Lta_pool:
        mov     x0, #2                      // kind = attention
        mov     x1, x19
        mov     x2, x20
        mov     x3, x21
        mov     x4, x22
        mov     x5, #0
        bl      tp_publish

        mov     x25, x24
        add     x0, x22, x25
        sub     x0, x0, #1
        udiv    x0, x0, x25                 // h1 = ceil(H/N)
        mov     x4, x0
        mov     x3, #0
        mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        bl      gqa_attn_range

        bl      tp_join
        b       .Lta_ret

.Lta_ret:
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

// ----------------------------------------------------------------------------
// tp_publish(kind, a, b, c, d, e)
// Sets the job fields, resets the completion counter, bumps the generation and
// wakes every worker.  The mutex release publishes q8_xq/q8_xs and the KV rows
// written by the caller just before this call.
// ----------------------------------------------------------------------------
        .type tp_publish, @function
tp_publish:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x22, x3
        mov     x23, x4
        mov     x24, x5

        adrp    x0, tp_mutex@PAGE
        add     x0, x0, tp_mutex@PAGEOFF
        bl      _pthread_mutex_lock
        adrp    x9, tp_kind@PAGE
        str     x19, [x9, tp_kind@PAGEOFF]
        adrp    x9, tp_a@PAGE
        str     x20, [x9, tp_a@PAGEOFF]
        adrp    x9, tp_b@PAGE
        str     x21, [x9, tp_b@PAGEOFF]
        adrp    x9, tp_c@PAGE
        str     x22, [x9, tp_c@PAGEOFF]
        adrp    x9, tp_d@PAGE
        str     x23, [x9, tp_d@PAGEOFF]
        adrp    x9, tp_e@PAGE
        str     x24, [x9, tp_e@PAGEOFF]
        adrp    x9, tp_done@PAGE
        str     xzr, [x9, tp_done@PAGEOFF]
        adrp    x9, tp_gen@PAGE
        ldr     x10, [x9, tp_gen@PAGEOFF]
        add     x10, x10, #1
        str     x10, [x9, tp_gen@PAGEOFF]
        adrp    x0, tp_cond_job@PAGE
        add     x0, x0, tp_cond_job@PAGEOFF
        bl      _pthread_cond_broadcast
        adrp    x0, tp_mutex@PAGE
        add     x0, x0, tp_mutex@PAGEOFF
        bl      _pthread_mutex_unlock

        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// ----------------------------------------------------------------------------
// tp_join(): caller waits until n-1 workers have completed the job.
// ----------------------------------------------------------------------------
        .type tp_join, @function
tp_join:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        adrp    x9, tp_n@PAGE
        ldr     x19, [x9, tp_n@PAGEOFF]
        sub     x19, x19, #1

        adrp    x0, tp_mutex@PAGE
        add     x0, x0, tp_mutex@PAGEOFF
        bl      _pthread_mutex_lock
.Ltj_wait:
        adrp    x9, tp_done@PAGE
        ldr     x10, [x9, tp_done@PAGEOFF]
        cmp     x10, x19
        b.hs    .Ltj_done
        adrp    x0, tp_cond_done@PAGE
        add     x0, x0, tp_cond_done@PAGEOFF
        adrp    x1, tp_mutex@PAGE
        add     x1, x1, tp_mutex@PAGEOFF
        bl      _pthread_cond_wait
        b       .Ltj_wait
.Ltj_done:
        adrp    x0, tp_mutex@PAGE
        add     x0, x0, tp_mutex@PAGEOFF
        bl      _pthread_mutex_unlock
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ----------------------------------------------------------------------------
// void *tp_worker(void *arg)   arg = tid (1..n-1)
// ----------------------------------------------------------------------------
        .type tp_worker, @function
tp_worker:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     x19, x0                     // tid
        mov     x20, #0                     // my generation

.Ltw_wait:
        adrp    x0, tp_mutex@PAGE
        add     x0, x0, tp_mutex@PAGEOFF
        bl      _pthread_mutex_lock
.Ltw_check:
        adrp    x9, tp_stop@PAGE
        ldr     x10, [x9, tp_stop@PAGEOFF]
        cbnz    x10, .Ltw_stop
        adrp    x9, tp_gen@PAGE
        ldr     x10, [x9, tp_gen@PAGEOFF]
        cmp     x10, x20
        b.ne    .Ltw_job
        adrp    x0, tp_cond_job@PAGE
        add     x0, x0, tp_cond_job@PAGEOFF
        adrp    x1, tp_mutex@PAGE
        add     x1, x1, tp_mutex@PAGEOFF
        bl      _pthread_cond_wait
        b       .Ltw_check

.Ltw_job:
        mov     x20, x10                    // my generation
        adrp    x9, tp_kind@PAGE
        ldr     x25, [x9, tp_kind@PAGEOFF]
        adrp    x0, tp_mutex@PAGE
        add     x0, x0, tp_mutex@PAGEOFF
        bl      _pthread_mutex_unlock

        cmp     x25, #2
        b.eq    .Ltw_attn

        // Matmul slice: rows [ceil(t*M/N), ceil((t+1)*M/N)), last tid ends at M.
        adrp    x9, tp_n@PAGE
        ldr     x21, [x9, tp_n@PAGEOFF]
        adrp    x9, tp_d@PAGE
        ldr     x22, [x9, tp_d@PAGEOFF]     // M
        mul     x0, x19, x22
        add     x0, x0, x21
        sub     x0, x0, #1
        udiv    x23, x0, x21                // r0
        add     x0, x19, #1
        mul     x0, x0, x22
        add     x0, x0, x21
        sub     x0, x0, #1
        udiv    x24, x0, x21                // r1
        add     x9, x19, #1
        cmp     x9, x21
        csel    x24, x22, x24, eq           // last tid: r1 = M

        adrp    x9, tp_a@PAGE
        ldr     x0, [x9, tp_a@PAGEOFF]      // W
        adrp    x9, tp_b@PAGE
        ldr     x1, [x9, tp_b@PAGEOFF]      // x
        adrp    x9, tp_c@PAGE
        ldr     x2, [x9, tp_c@PAGEOFF]      // out
        adrp    x9, tp_e@PAGE
        ldr     x3, [x9, tp_e@PAGEOFF]      // K
        mov     x4, x23
        mov     x5, x24
        bl      matmul_q8_0_range
        b       .Ltw_finish

.Ltw_attn:
        adrp    x9, tp_n@PAGE
        ldr     x21, [x9, tp_n@PAGEOFF]
        adrp    x9, tp_d@PAGE
        ldr     x22, [x9, tp_d@PAGEOFF]     // heads
        mul     x0, x19, x22
        add     x0, x0, x21
        sub     x0, x0, #1
        udiv    x23, x0, x21                // h0
        add     x0, x19, #1
        mul     x0, x0, x22
        add     x0, x0, x21
        sub     x0, x0, #1
        udiv    x24, x0, x21                // h1
        add     x9, x19, #1
        cmp     x9, x21
        csel    x24, x22, x24, eq

        adrp    x9, tp_a@PAGE
        ldr     x0, [x9, tp_a@PAGEOFF]      // kv base
        adrp    x9, tp_b@PAGE
        ldr     x1, [x9, tp_b@PAGEOFF]      // pos
        adrp    x9, tp_c@PAGE
        ldr     x2, [x9, tp_c@PAGEOFF]      // packed
        mov     x3, x23
        mov     x4, x24
        bl      gqa_attn_range

.Ltw_finish:
        adrp    x0, tp_mutex@PAGE
        add     x0, x0, tp_mutex@PAGEOFF
        bl      _pthread_mutex_lock
        adrp    x9, tp_done@PAGE
        ldr     x10, [x9, tp_done@PAGEOFF]
        add     x10, x10, #1
        str     x10, [x9, tp_done@PAGEOFF]
        adrp    x0, tp_cond_done@PAGE
        add     x0, x0, tp_cond_done@PAGEOFF
        bl      _pthread_cond_signal
        adrp    x0, tp_mutex@PAGE
        add     x0, x0, tp_mutex@PAGEOFF
        bl      _pthread_mutex_unlock
        b       .Ltw_wait

.Ltw_stop:
        adrp    x0, tp_mutex@PAGE
        add     x0, x0, tp_mutex@PAGEOFF
        bl      _pthread_mutex_unlock
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        mov     x0, #0
        ret

// ----------------------------------------------------------------------------
// int64 tp_default_threads(void)
// ----------------------------------------------------------------------------
        .type tp_default_threads, @function
tp_default_threads:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        adrp    x9, tp_cpus@PAGE
        ldr     x9, [x9, tp_cpus@PAGEOFF]
        cbnz    x9, .Ltd_clamp

        mov     w10, #4
        str     x10, [sp, #16]
        adrp    x0, .Lcpu_p@PAGE
        add     x0, x0, .Lcpu_p@PAGEOFF
        add     x1, sp, #24
        add     x2, sp, #16
        mov     x3, #0
        mov     x4, #0
        bl      _sysctlbyname
        cbnz    w0, .Ltd_ncpu
        ldr     w9, [sp, #24]
        b       .Ltd_clamp

.Ltd_ncpu:
        mov     w10, #4
        str     x10, [sp, #16]
        adrp    x0, .Lcpu_n@PAGE
        add     x0, x0, .Lcpu_n@PAGEOFF
        add     x1, sp, #24
        add     x2, sp, #16
        mov     x3, #0
        mov     x4, #0
        bl      _sysctlbyname
        cbnz    w0, .Ltd_one
        ldr     w9, [sp, #24]
        b       .Ltd_clamp
.Ltd_one:
        mov     x9, #1

.Ltd_clamp:
        cmp     x9, #1
        b.le    .Ltd_min
        sub     x9, x9, #1
        b       .Ltd_cap
.Ltd_min:
        mov     x9, #1
.Ltd_cap:
        cmp     x9, #32
        mov     x10, #32
        csel    x9, x9, x10, lo
        mov     x0, x9
        ldp     x29, x30, [sp], #32
        ret

// ----------------------------------------------------------------------------
// Small accessors / Linux test hooks
// ----------------------------------------------------------------------------
        .type tp_usable_cpus, @function
tp_usable_cpus:
        mov     x0, #1
        ret

        .type tp_get_nthreads, @function
tp_get_nthreads:
        adrp    x9, tp_n@PAGE
        ldr     x0, [x9, tp_n@PAGEOFF]
        ret

        .type tp_set_cpus, @function
tp_set_cpus:
        adrp    x9, tp_cpus@PAGE
        str     x0, [x9, tp_cpus@PAGEOFF]
        ret

        .type tp_set_cgroup_root, @function
tp_set_cgroup_root:
        ret

        .type tp_set_proc_cgroup, @function
tp_set_proc_cgroup:
        ret

        .type tp_get_spin_us, @function
tp_get_spin_us:
        mov     x0, #0
        ret

        .type tp_affinity_cpus, @function
tp_affinity_cpus:
        mov     x0, #1
        ret

        .type tp_cgroup_cpus, @function
tp_cgroup_cpus:
        mov     x0, #0
        ret

        .type tp_spin_limit, @function
tp_spin_limit:
        mov     x0, #0
        ret

        .section __DATA,__bss
        .balign 64
tp_n:
        .skip   8
tp_gen:
        .skip   8
tp_done:
        .skip   8
tp_stop:
        .skip   8
tp_cpus:
        .skip   8
tp_kind:
        .skip   8
tp_a:
        .skip   8
tp_b:
        .skip   8
tp_c:
        .skip   8
tp_d:
        .skip   8
tp_e:
        .skip   8
tp_threads:
        .skip   64 * 8
        .balign 64
tp_mutex:
        .skip   64
tp_cond_job:
        .skip   64
tp_cond_done:
        .skip   64

        .section __TEXT,__const
.Lcpu_p:
        .asciz  "hw.perflevel0.logicalcpu"
.Lcpu_n:
        .asciz  "hw.ncpu"
