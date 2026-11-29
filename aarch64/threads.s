// ============================================================================
// threads.s -- AArch64 port of shared/threads.asm: PHASE 3 SINGLE-THREAD STUB.
//
// Exports the same symbols with the same argument contracts as the x86 thread
// pool, but always executes the whole row / head range on the calling thread.
// The real clone()+futex pool (phase 4) replaces this file without touching
// any caller. See DESIGN.md "Phase 3 findings" for the exact contracts.
//
//   tp_init        (x0 = requested n_threads)       -> void
//   tp_shutdown    ()                               -> void
//   tp_matmul_q8_0 (x0 W, x1 x (f32), x2 out (f32), x3 M, x4 K)
//                  quantize_x_q8_0(x, K) ONCE, then out[r] for r in [0, M)
//                  via matmul_q8_0_range(W, x, out, K, r0, r1)
//   tp_gqa_attn    (x0 layer_kv_base, x1 pos, x2 (gqa_ratio << 32) | scale_bits,
//                   x3 n_heads)
//                  heads [0, n_heads) via gqa_attn_range(x0, x1, x2, h0, h1)
//
// All four are AAPCS64 (clobber only x0-x17, v0-v7, v16-v31; never x18).
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "constants.inc"

        .text
        .global tp_init
        .global tp_shutdown
        .global tp_matmul_q8_0
        .global tp_gqa_attn

// ----------------------------------------------------------------------------
// void tp_init(uint64 n_threads)
// x86 clamps the request to [1, MAX_THREADS] (signed) and spawns n-1 workers.
// The stub records the clamped request but never spawns: all work runs on the
// caller. (The CLI prints the user's -t value, not this one, exactly as x86.)
// ----------------------------------------------------------------------------
        .type tp_init, %function
tp_init:
        cmp     x0, #1
        b.ge    1f
        mov     x0, #1
1:
        cmp     x0, #MAX_THREADS
        b.le    2f
        mov     x0, #MAX_THREADS
2:
        adrp    x9, tp_n_req
        str     x0, [x9, :lo12:tp_n_req]
        ret
        .size tp_init, . - tp_init

// ----------------------------------------------------------------------------
// void tp_shutdown(void)            Nothing to stop in the single-thread stub.
// ----------------------------------------------------------------------------
        .type tp_shutdown, %function
tp_shutdown:
        ret
        .size tp_shutdown, . - tp_shutdown

// ----------------------------------------------------------------------------
// void tp_matmul_q8_0(const void *W, const float *x, float *out, uint64 M, uint64 K)
// ----------------------------------------------------------------------------
        .type tp_matmul_q8_0, %function
tp_matmul_q8_0:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x0, x1, [sp, #16]
        stp     x2, x3, [sp, #32]
        str     x4, [sp, #48]
        mov     x0, x1                  // x
        mov     x1, x4                  // K
        bl      quantize_x_q8_0
        ldp     x0, x1, [sp, #16]       // W, x
        ldp     x2, x5, [sp, #32]       // out, r1 = M
        ldr     x3, [sp, #48]           // K
        mov     x4, #0                  // r0 = 0
        ldp     x29, x30, [sp], #64
        b       matmul_q8_0_range       // tail call
        .size tp_matmul_q8_0, . - tp_matmul_q8_0

// ----------------------------------------------------------------------------
// void tp_gqa_attn(uint64 layer_kv_base, uint64 pos, uint64 scale_gqa_packed,
//                  uint64 n_heads)
// ----------------------------------------------------------------------------
        .type tp_gqa_attn, %function
tp_gqa_attn:
        mov     x4, x3                  // h1 = n_heads
        mov     x3, #0                  // h0 = 0
        b       gqa_attn_range          // tail call
        .size tp_gqa_attn, . - tp_gqa_attn

        .bss
        .balign 8
tp_n_req:
        .skip   8
