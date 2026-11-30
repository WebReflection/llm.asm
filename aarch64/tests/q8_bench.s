// ============================================================================
// q8_bench.s -- single-thread microbenchmark of matmul_q8_0_range.
// Static, zero libc, raw syscalls (same style as kt_a64.s / test_math.s).
//
//   q8_bench K M N[s] [v1|v2|q4_0|q4_k [q4r1|q4il]]
//     K   row length (multiple of 32, 32..16384; q4_0: of 64; q4_k: of 256)
//     M   rows
//     N   iterations, or N followed by 's' = run for at least N seconds
//     v1  Q8_0 with fp32 block scales, v2 (default) Q8_0 with fp16 scales,
//     q4_0 / q4_k  4-bit weights (.asmbin v3 row layouts, q4.inc)
//     q4r1 | q4il  the Q4 kernel (run-time selection build only, build/a64/rt/
//                  q8_bench; default q4r1): q4il runs on the interleaved copy
//
// Fills the weights and activations deterministically (xorshift64*, weights
// in [-127, 127], scales ~2^-8 with random sign, x in [-1, 1)), calls
// matmul_set_fp16 + quantize_x_q8_0 once, one untimed warm-up call, then
// matmul_q8_0_range(W, x, out, K, 0, M) repeatedly. Prints one line:
//   q8_bench K=.. M=.. fmt=v2 iters=.. secs=.. rows/s=.. GB/s=.. ns/row=.. checksum=0x..
// (Q4 in the run-time selection build: " kernel=<name>" after fmt=).
// Q4 weights: random nibbles; Q4_0 scales as v2; Q4_K headers: d and dmin
// ~2^-8, random 6-bit scales and mins.
// GB/s counts weight bytes of the file layout (codes + scales) per call. checksum = FNV-1a 64 of
// the output floats of the last call (compare across variants: identical
// within an arithmetic family, see matmul.s).
// Exit codes: 0 ok, 2 usage, 3 mmap failed.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "constants.inc"

.macro  ADDR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm
// str x<reg> into variable sym (clobbers x9)
.macro  STV reg, sym
        adrp    x9, \sym
        str     \reg, [x9, :lo12:\sym]
.endm
.macro  LDV reg, sym
        adrp    x9, \sym
        ldr     \reg, [x9, :lo12:\sym]
.endm
.macro  PUTS sym
        mov     x0, #1
        ADDR    x1, \sym
        bl      write_cstr
.endm
.macro  PUTU reg
        mov     x1, \reg
        mov     x0, #1
        bl      write_u64
.endm

        .text
        .global _start
_start:
        ldr     x19, [sp]                       // argc
        add     x20, sp, #8                     // argv
        cmp     x19, #4
        b.lt    L_usage
        ldr     x0, [x20, #8]
        bl      parse_u64
        mov     x21, x0                         // K
        ldr     x0, [x20, #16]
        bl      parse_u64
        mov     x22, x0                         // M
        ldr     x0, [x20, #24]
        bl      parse_u64
        mov     x23, x0                         // N
        ldr     x0, [x20, #24]
        bl      str_len
        ldr     x1, [x20, #24]
        add     x1, x1, x0
        ldurb   w2, [x1, #-1]
        cmp     w2, #'s'
        cset    x24, eq                         // seconds mode
        mov     x25, #1                         // fp16 (v2) by default
        mov     x26, #0                         // weight type: 0 Q8_0, 1 Q4_0, 2 Q4_K
        cmp     x19, #5
        b.lt    1f
        ldr     x0, [x20, #32]
        ADDR    x1, s_v1
        bl      str_eq
        cbz     x0, 2f
        mov     x25, #0
        b       1f
2:
        ldr     x0, [x20, #32]
        ADDR    x1, s_q40
        bl      str_eq
        cbz     x0, 21f
        mov     x26, #1
        b       1f
21:
        ldr     x0, [x20, #32]
        ADDR    x1, s_q4k
        bl      str_eq
        cbz     x0, 22f
        mov     x26, #2
        b       1f
22:
        ldr     x0, [x20, #32]
        ADDR    x1, s_v2
        bl      str_eq
        cbz     x0, L_usage
1:
        STV     x26, v_wtype
        STV     xzr, v_kname
        cmp     x19, #6                         // Q4 kernel name
        b.lt    23f
        cbz     x26, L_usage
        ldr     x0, [x20, #40]
        bl      q4_kernel_lookup
        cmn     x0, #2
        b.eq    L_nort
        tbnz    x0, #63, L_usage
        bl      q4_kernel_set
        bl      q4_kernel_name
        STV     x0, v_kname
23:
        // validate
        tst     x21, #31
        b.ne    L_usage
        cbz     x21, L_usage
        cmp     x21, #16384
        b.hi    L_usage
        cbz     x22, L_usage
        cbz     x23, L_usage
        cbz     x26, 24f
        tst     x21, #63                        // Q4_0: 64-weight groups
        b.ne    L_usage
        cmp     x26, #2
        b.ne    24f
        tst     x21, #255                       // Q4_K: 256-weight super-blocks
        b.ne    L_usage
24:
        lsr     x10, x21, #4                    // fp16 scales: K/16 bytes
        cbnz    x25, 3f
        lsr     x10, x21, #3                    // fp32 scales: K/8 bytes
3:
        cmp     x26, #0
        lsr     x11, x21, #1                    // Q4: K/2 code bytes
        csel    x11, x21, x11, eq
        add     x26, x10, x11                   // row stride
        STV     x21, v_K
        STV     x22, v_M
        STV     x23, v_N
        STV     x24, v_secs
        STV     x25, v_fp16
        STV     x26, v_stride

        // allocations
        mul     x0, x22, x26
        add     x0, x0, #64
        bl      L_mmap
        mov     x27, x0                         // W
        lsl     x0, x21, #2
        bl      L_mmap
        mov     x28, x0                         // x
        lsl     x0, x22, #2
        bl      L_mmap
        mov     x19, x0                         // out

        // weights: random bytes, -128 -> -127 (smax), 16 B at a time
        movz    x20, #0x9E37
        movk    x20, #0x79B9, lsl #16
        movk    x20, #0x7F4A, lsl #32
        movk    x20, #0x7C15, lsl #48           // PRNG state
        movi    v31.16b, #0x81
        LDV     x12, v_wtype
        cbz     x12, 31f
        movi    v31.16b, #0x80                  // Q4: any byte (two 4-bit codes)
31:
        mul     x10, x22, x26
        add     x10, x10, #15
        lsr     x10, x10, #4                    // 16-byte chunks
        mov     x11, x27
4:
        bl      L_rand
        fmov    d0, x0
        bl      L_rand
        mov     v0.d[1], x0
        smax    v0.16b, v0.16b, v31.16b
        str     q0, [x11], #16
        subs    x10, x10, #1
        b.ne    4b

        // block scales of each row
        lsr     x12, x21, #5                    // nb
        LDV     x15, v_wtype
        cmp     x15, #2
        b.eq    L_q4k_hdr
        mov     x13, #0                         // row
5:
        madd    x11, x13, x26, x27
        cmp     x15, #0
        lsr     x16, x21, #1
        csel    x16, x21, x16, eq
        add     x11, x11, x16                   // scale area of row
        mov     x14, #0
6:
        bl      L_rand
        cbz     x25, 7f
        and     w1, w0, #0x3FF                  // fp16: 2^-8 * (1 + f), random sign
        orr     w1, w1, #0x1C00
        lsr     x2, x0, #32
        and     w2, w2, #0x8000
        orr     w1, w1, w2
        strh    w1, [x11, x14, lsl #1]
        b       8f
7:
        and     w1, w0, #0x7FFFFF               // fp32: same range
        movz    w3, #0x3B80, lsl #16
        orr     w1, w1, w3
        lsr     x2, x0, #32
        and     w2, w2, #0x80000000
        orr     w1, w1, w2
        str     w1, [x11, x14, lsl #2]
8:
        add     x14, x14, #1
        cmp     x14, x12
        b.lo    6b
        add     x13, x13, #1
        cmp     x13, x22
        b.lo    5b
        b       L_scales_done

        // Q4_K: fp16 d and dmin = 2^-8 * (1 + f) at the start of every 16-byte
        // super-block header; its other 12 bytes stay random.
L_q4k_hdr:
        lsr     x12, x21, #8                    // super-blocks per row
        mov     x13, #0
51:
        madd    x11, x13, x26, x27
        add     x11, x11, x21, lsr #1
        mov     x14, #0
52:
        bl      L_rand
        and     w1, w0, #0x3FF
        orr     w1, w1, #0x1C00
        lsr     x2, x0, #32
        and     w2, w2, #0x3FF
        orr     w2, w2, #0x1C00
        add     x3, x11, x14, lsl #4
        strh    w1, [x3]
        strh    w2, [x3, #2]
        add     x14, x14, #1
        cmp     x14, x12
        b.lo    52b
        add     x13, x13, #1
        cmp     x13, x22
        b.lo    51b
L_scales_done:

        // activations in [-1, 1)
        mov     x14, #0
9:
        bl      L_rand
        lsr     x0, x0, #32
        scvtf   s0, w0, #31
        str     s0, [x28, x14, lsl #2]
        add     x14, x14, #1
        cmp     x14, x21
        b.lo    9b

        mov     x0, x25
        bl      matmul_set_fp16
        mov     x0, x28
        mov     x1, x21
        bl      quantize_x_q8_0
        LDV     x0, v_wtype
        bl      matmul_set_wq4
        mov     x0, x27                         // repack builds: interleaved copy
        LDV     x1, v_M                         // (no-op stub otherwise)
        LDV     x2, v_K
        LDV     x3, v_wtype
        bl      q8_register
        bl      L_call                          // warm-up (untimed)

        bl      sys_clock_ns
        mov     x20, x0                         // t0
        mov     x23, #0                         // calls done
        movz    x24, #0xCA00
        movk    x24, #0x3B9A, lsl #16           // 1e9
        LDV     x10, v_N
        LDV     x11, v_secs
        cbz     x11, 10f
        mul     x24, x24, x10                   // seconds mode: ns budget
10:
        bl      L_call
        add     x23, x23, #1
        LDV     x11, v_secs
        cbnz    x11, 11f
        LDV     x10, v_N
        cmp     x23, x10
        b.lo    10b
        bl      sys_clock_ns
        b       12f
11:
        bl      sys_clock_ns
        sub     x1, x0, x20
        cmp     x1, x24
        b.lo    10b
12:
        sub     x20, x0, x20                    // elapsed ns
        cmp     x20, #0
        csinc   x20, x20, xzr, ne               // avoid /0

        // ---- report ----
        PUTS    m_k
        LDV     x10, v_K
        PUTU    x10
        PUTS    m_m
        LDV     x10, v_M
        PUTU    x10
        LDV     x10, v_wtype
        cbz     x10, 131f
        cmp     x10, #2
        b.eq    132f
        PUTS    m_q40
        b       133f
132:
        PUTS    m_q4k
133:
        LDV     x10, v_kname
        cbz     x10, 14f
        PUTS    m_kern
        LDV     x1, v_kname
        mov     x0, #1
        bl      write_cstr
        b       14f
131:
        LDV     x10, v_fp16
        cbz     x10, 13f
        PUTS    m_v2
        b       14f
13:
        PUTS    m_v1
14:
        PUTS    m_it
        PUTU    x23
        PUTS    m_secs
        ucvtf   d0, x20
        ADDR    x9, c_1e9
        ldr     d1, [x9]
        fdiv    d0, d0, d1
        mov     x0, #1
        bl      write_f64_2dp
        // rows = calls * M
        LDV     x10, v_M
        mul     x21, x23, x10
        PUTS    m_rows
        ucvtf   d0, x21
        ADDR    x9, c_1e9
        ldr     d1, [x9]
        fmul    d0, d0, d1
        ucvtf   d1, x20
        fdiv    d0, d0, d1                      // rows/s
        mov     x0, #1
        bl      write_f64_2dp
        PUTS    m_gbs
        LDV     x10, v_stride
        ucvtf   d0, x21
        ucvtf   d1, x10
        fmul    d0, d0, d1                      // bytes
        ucvtf   d1, x20
        fdiv    d0, d0, d1                      // bytes/ns = GB/s
        mov     x0, #1
        bl      write_f64_2dp
        PUTS    m_nsr
        ucvtf   d0, x20
        ucvtf   d1, x21
        fdiv    d0, d0, d1
        mov     x0, #1
        bl      write_f64_2dp
        PUTS    m_ck
        // FNV-1a 64 over the M*4 output bytes
        movz    x0, #0x2325
        movk    x0, #0x8422, lsl #16
        movk    x0, #0x9CE4, lsl #32
        movk    x0, #0xCBF2, lsl #48
        movz    x1, #0x01B3
        movk    x1, #0x0100, lsl #32
        LDV     x10, v_M
        lsl     x10, x10, #2
        mov     x11, x19
15:
        ldrb    w2, [x11], #1
        eor     x0, x0, x2
        mul     x0, x0, x1
        subs    x10, x10, #1
        b.ne    15b
        bl      L_hex64
        PUTS    m_nl
        mov     x0, #0
        bl      sys_exit_group

L_nort:
        mov     x0, #2
        ADDR    x1, m_nort
        bl      write_cstr
        mov     x0, #2
        bl      sys_exit_group

L_usage:
        mov     x0, #2
        ADDR    x1, m_usage
        bl      write_cstr
        mov     x0, #2
        bl      sys_exit_group

// x0 = size -> x0 = zeroed mapping; exit 3 on failure. Clobbers x1-x5, x8.
L_mmap:
        stp     x29, x30, [sp, #-16]!
        bl      sys_mmap_anon
        cmn     x0, #4096
        b.hi    1f
        ldp     x29, x30, [sp], #16
        ret
1:
        mov     x0, #2
        ADDR    x1, m_nomem
        bl      write_cstr
        mov     x0, #3
        bl      sys_exit_group

// xorshift64* step on x20 -> x0. Clobbers x1.
L_rand:
        eor     x20, x20, x20, lsr #12
        eor     x20, x20, x20, lsl #25
        eor     x20, x20, x20, lsr #27
        movz    x1, #0xDD1D
        movk    x1, #0x4F6C, lsl #16
        movk    x1, #0xF491, lsl #32
        movk    x1, #0x2545, lsl #48
        mul     x0, x20, x1
        ret

// matmul_q8_0_range(W, x, out, K, 0, M) with the benchmark's buffers.
L_call:
        stp     x29, x30, [sp, #-16]!
        mov     x0, x27
        mov     x1, x28
        mov     x2, x19
        LDV     x3, v_K
        mov     x4, #0
        LDV     x5, v_M
        bl      matmul_q8_0_range
        ldp     x29, x30, [sp], #16
        ret

// print x0 as 16 hex digits on stdout
L_hex64:
        stp     x29, x30, [sp, #-32]!
        add     x1, sp, #16
        mov     x2, #16
1:
        and     x3, x0, #15
        cmp     x3, #10
        add     x4, x3, #'0'
        add     x5, x3, #('a' - 10)
        csel    x4, x4, x5, lo
        sub     x2, x2, #1
        strb    w4, [x1, x2]
        lsr     x0, x0, #4
        cbnz    x2, 1b
        mov     x0, #1
        mov     x2, #16
        bl      sys_write_all
        ldp     x29, x30, [sp], #32
        ret

        .section .rodata
        .balign 8
c_1e9:  .double 1.0e9
s_v1:   .asciz  "v1"
s_v2:   .asciz  "v2"
s_q40:  .asciz  "q4_0"
s_q4k:  .asciz  "q4_k"
m_q40:  .asciz  " fmt=q4_0"
m_q4k:  .asciz  " fmt=q4_k"
m_kern: .asciz  " kernel="
m_nort: .asciz  "q8_bench: a Q4 kernel name needs the run-time selection build (build/a64/rt/q8_bench)\n"
m_k:    .asciz  "q8_bench K="
m_m:    .asciz  " M="
m_v1:   .asciz  " fmt=v1"
m_v2:   .asciz  " fmt=v2"
m_it:   .asciz  " iters="
m_secs: .asciz  " secs="
m_rows: .asciz  " rows/s="
m_gbs:  .asciz  " GB/s="
m_nsr:  .asciz  " ns/row="
m_ck:   .asciz  " checksum=0x"
m_nl:   .asciz  "\n"
m_nomem: .asciz "q8_bench: mmap failed\n"
m_usage:
        .ascii  "usage: q8_bench K M N[s] [v1|v2|q4_0|q4_k [q4r1|q4il]]\n"
        .ascii  "  K multiple of 32 (32..16384; q4_0: of 64, q4_k: of 256), M rows,\n"
        .ascii  "  N iterations or Ns seconds, v1 = Q8_0 fp32 scales, v2 = Q8_0 fp16\n"
        .ascii  "  scales (default), q4_0 / q4_k = 4-bit weights; q4r1 | q4il = Q4 kernel\n"
        .asciz  "  (run-time selection build only)\n"

        .bss
        .balign 8
v_K:    .skip 8
v_M:    .skip 8
v_N:    .skip 8
v_secs: .skip 8
v_fp16: .skip 8
v_stride: .skip 8
v_wtype: .skip 8
v_kname: .skip 8
