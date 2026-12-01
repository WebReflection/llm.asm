// ============================================================================
// threads_single.s -- single-thread implementation of the vendored pool API.
//
// First macOS milestone: the engine runs on the calling thread.  The public
// tp_* interface is the one documented in macos-arm64/vendor/aarch64/threads.s,
// so a pthread pool can replace this file without touching the transformer:
//
//   tp_matmul_q8_0(W, x, out, M, K)
//       quantize_x_q8_0(x, K), then matmul_q8_0_range(W, x, out, K, 0, M)
//   tp_gqa_attn(layer_kv_base, pos, packed, n_heads)
//       gqa_attn_range(..., 0, n_heads); packed == 0 is the DeltaNet job.
//
// Default thread count: Apple performance cores ("hw.perflevel0.logicalcpu"),
// falling back to hw.ncpu, then 1; min(32, max(1, cores - 1)) like upstream.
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
// int64 tp_init(int64 n) -> pool size (1 in this build)
// ----------------------------------------------------------------------------
        .type tp_init, %function
tp_init:
        mov     x9, x0
        cmp     x9, #1
        b.ge    1f
        mov     x9, #1
1:
        cmp     x9, #MAX_THREADS
        b.le    2f
        mov     x9, #MAX_THREADS
2:
        // One worker = the caller; report 1 regardless of the requested count.
        mov     x9, #1
        adrp    x10, tp_n@PAGE
        str     x9, [x10, tp_n@PAGEOFF]
        mov     x0, x9
        ret

// ----------------------------------------------------------------------------
// void tp_shutdown(void)
// ----------------------------------------------------------------------------
        .type tp_shutdown, %function
tp_shutdown:
        ret

// ----------------------------------------------------------------------------
// void tp_matmul_q8_0(const void *W, const float *x, float *out, uint64 M,
//                     uint64 K)
// ----------------------------------------------------------------------------
        .type tp_matmul_q8_0, %function
tp_matmul_q8_0:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        mov     x19, x0                     // W
        mov     x20, x1                     // x
        mov     x21, x2                     // out
        mov     x22, x3                     // M
        mov     x23, x4                     // K
        mov     x0, x20
        mov     x1, x23
        bl      quantize_x_q8_0
        mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        mov     x3, x23
        mov     x4, #0                      // r0
        mov     x5, x22                     // r1 = M
        bl      matmul_q8_0_range
        ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// ----------------------------------------------------------------------------
// void tp_gqa_attn(void *layer_kv_base, uint64 pos, uint64 packed,
//                  uint64 n_heads)
// ----------------------------------------------------------------------------
        .type tp_gqa_attn, %function
tp_gqa_attn:
        mov     x4, x3                      // h1 = n_heads
        mov     x3, #0                      // h0
        b       gqa_attn_range

// ----------------------------------------------------------------------------
// int64 tp_default_threads(void)
// ----------------------------------------------------------------------------
        .type tp_default_threads, %function
tp_default_threads:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        adrp    x9, tp_cpus@PAGE
        ldr     x9, [x9, tp_cpus@PAGEOFF]
        cbnz    x9, .Ltd_clamp

        mov     w10, #4
        str     x10, [sp, #16]              // size_t len = 4
        adrp    x0, .Lcpu_p@PAGE
        add     x0, x0, .Lcpu_p@PAGEOFF
        add     x1, sp, #24                 // int cores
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
        // min(32, max(1, cores - 1))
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
// int64 tp_usable_cpus(void) -- affinity/quota concept does not exist here.
// ----------------------------------------------------------------------------
        .type tp_usable_cpus, %function
tp_usable_cpus:
        mov     x0, #1
        ret

// ----------------------------------------------------------------------------
// int64 tp_get_nthreads(void)
// ----------------------------------------------------------------------------
        .type tp_get_nthreads, %function
tp_get_nthreads:
        adrp    x9, tp_n@PAGE
        ldr     x0, [x9, tp_n@PAGEOFF]
        ret

// ----------------------------------------------------------------------------
// Linux cgroup / affinity test hooks: accepted for CLI compatibility.
// ----------------------------------------------------------------------------
        .type tp_set_cpus, %function
tp_set_cpus:
        adrp    x9, tp_cpus@PAGE
        str     x0, [x9, tp_cpus@PAGEOFF]
        ret

        .type tp_set_cgroup_root, %function
tp_set_cgroup_root:
        ret

        .type tp_set_proc_cgroup, %function
tp_set_proc_cgroup:
        ret

        .type tp_get_spin_us, %function
tp_get_spin_us:
        mov     x0, #0
        ret

        .type tp_affinity_cpus, %function
tp_affinity_cpus:
        mov     x0, #1
        ret

        .type tp_cgroup_cpus, %function
tp_cgroup_cpus:
        mov     x0, #0
        ret

        .type tp_spin_limit, %function
tp_spin_limit:
        mov     x0, #0
        ret

        .section __DATA,__bss
        .balign 64
tp_n:
        .skip   8
tp_cpus:
        .skip   8

        .section __TEXT,__const
.Lcpu_p:
        .asciz  "hw.perflevel0.logicalcpu"
.Lcpu_n:
        .asciz  "hw.ncpu"
