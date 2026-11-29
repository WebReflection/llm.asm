// ============================================================================
// matmul.s -- NEON + dotprod Q8_0 matmul kernels (zero libc), AArch64 port of
// shared/matmul.asm (FAST_Q8=1 path only). Bit-exact with the x86 original.
//
// Weight layout (per-row split Q8_0, block size = 32):
//   v2 (FP16 scales): row_stride = K + (K >> 4); K int8 weights then K/32 fp16
//   v1 (FP32 scales): row_stride = K + (K >> 3); K int8 weights then K/32 fp32
//
// Functions (AAPCS64; clobber only x0-x17 and v0-v7, v16-v31; never x18):
//   matmul_set_fp16   : (x0 is_fp16)                      -> g_fp16_scales
//   quantize_x_q8_0   : (x0 const float *x, x1 K)         -> q8_xq, q8_xs
//   dequant_row_q8_0  : (x0 const void *row, x1 float *out, x2 K)
//   matmul_q8_0_range : (x0 W, x1 x (unused, as x86), x2 float *out,
//                        x3 K, x4 r0, x5 r1)   reads q8_xq / q8_xs
//   dot_f32_avx2      : (x0 a, x1 b, x2 n) -> s0
//   saxpy_f32_avx2    : (x0 dst, x1 src, x2 n, s0 alpha)
//
// Shared state (file-local symbols, as in x86 -- not exported):
//   g_fp16_scales (u32), q8_xq (Q8_MAX_K int8, 64B aligned),
//   q8_xs (Q8_MAX_K/32 f32, 64B aligned).
//
// Bit-exactness notes:
//  * x86 int8 dot = vpabsb(x) / vpsignb(w, x) / vpmaddubsw / vpmaddwd(ones):
//    each int32 lane = sum of 4 products |x_i| * psign(w_i, x_i). Plain
//    sdot(w, x) equals that only when w != -128 (vpsignb(-128, x<0) wraps to
//    -128). To be exact for ANY weight byte we compute b = (x<0) ? neg(w) : w
//    (wrapping neg) and sdot(|x|, b). |x| <= 127 because quantize_x_q8_0 never
//    emits -128. No int16 saturation can occur in the x86 path for these
//    ranges (|pair sum| <= 32512), so sdot is exact.
//  * vcvtps2dq returns 0x80000000 for NaN / out-of-range; fcvtns saturates and
//    returns 0 for NaN. quantize mirrors x86 by selecting 0x80000000 wherever
//    !(f < 2^31) (that covers NaN and +overflow; -overflow already agrees).
//  * vmaxps tree mirrored with fcmgt + bif ((a > b) ? a : b), so NaN inputs
//    produce the same max_abs bits as x86.
//  * FP reductions reproduce vaddps / vhaddps / vextractf128 order exactly.
//  * Default NaN: an invalid operation (inf*0, inf-inf) yields 0xFFC00000 on
//    x86 but 0x7FC00000 on A64. With finite inputs that can only happen in the
//    matmul / dot accumulations (overflow); their final scalar is mapped
//    0x7FC00000 -> 0xFFC00000. With finite inputs no other NaN can reach them.
// ============================================================================

        .arch   armv8.2-a+dotprod

        .equ    Q8_MAX_K, 16384

        .text

        .global matmul_set_fp16
        .global quantize_x_q8_0
        .global dequant_row_q8_0
        .global matmul_q8_0_range
        .global dot_f32_avx2
        .global saxpy_f32_avx2

// ----------------------------------------------------------------------------
// void matmul_set_fp16(uint64 is_fp16)
// x0 = 0 for v1 FP32 scales, non-zero for v2 FP16 scales. Clobbers x9.
// ----------------------------------------------------------------------------
        .type matmul_set_fp16, %function
matmul_set_fp16:
        cmp     x0, #0
        cset    w0, ne
        adrp    x9, g_fp16_scales
        str     w0, [x9, :lo12:g_fp16_scales]
        ret
        .size matmul_set_fp16, . - matmul_set_fp16

// ----------------------------------------------------------------------------
// void dequant_row_q8_0(const void *row_ptr, float *out, uint64 K)
// x0 = row_ptr, x1 = out, x2 = K (multiple of 32)
// ----------------------------------------------------------------------------
        .type dequant_row_q8_0, %function
dequant_row_q8_0:
        add     x9, x0, x2                      // scales_ptr = row + K
        lsr     x10, x2, #5                     // nb
        adrp    x11, g_fp16_scales
        ldr     w11, [x11, :lo12:g_fp16_scales]
        mov     x12, #0                         // b
1:
        cmp     x12, x10
        b.hs    4f
        cbnz    w11, 2f
        ldr     s4, [x9, x12, lsl #2]           // v1 fp32 scale[b]
        b       3f
2:
        ldr     h4, [x9, x12, lsl #1]           // v2 fp16 scale[b]
        fcvt    s4, h4
3:
        add     x13, x0, x12, lsl #5            // q
        add     x14, x1, x12, lsl #7            // out
        ldp     q0, q1, [x13]
        sxtl    v2.8h, v0.8b
        sxtl2   v3.8h, v0.16b
        sxtl    v16.4s, v2.4h
        sxtl2   v17.4s, v2.8h
        sxtl    v18.4s, v3.4h
        sxtl2   v19.4s, v3.8h
        sxtl    v2.8h, v1.8b
        sxtl2   v3.8h, v1.16b
        sxtl    v20.4s, v2.4h
        sxtl2   v21.4s, v2.8h
        sxtl    v22.4s, v3.4h
        sxtl2   v23.4s, v3.8h
        scvtf   v16.4s, v16.4s
        scvtf   v17.4s, v17.4s
        scvtf   v18.4s, v18.4s
        scvtf   v19.4s, v19.4s
        scvtf   v20.4s, v20.4s
        scvtf   v21.4s, v21.4s
        scvtf   v22.4s, v22.4s
        scvtf   v23.4s, v23.4s
        fmul    v16.4s, v16.4s, v4.s[0]
        fmul    v17.4s, v17.4s, v4.s[0]
        fmul    v18.4s, v18.4s, v4.s[0]
        fmul    v19.4s, v19.4s, v4.s[0]
        fmul    v20.4s, v20.4s, v4.s[0]
        fmul    v21.4s, v21.4s, v4.s[0]
        fmul    v22.4s, v22.4s, v4.s[0]
        fmul    v23.4s, v23.4s, v4.s[0]
        stp     q16, q17, [x14]
        stp     q18, q19, [x14, #32]
        stp     q20, q21, [x14, #64]
        stp     q22, q23, [x14, #96]
        add     x12, x12, #1
        b       1b
4:
        ret
        .size dequant_row_q8_0, . - dequant_row_q8_0

// a = (a > b) ? a : b      (x86 vmaxps a, a, b), t = temp
.macro  MAXSEL a, b, t
        fcmgt   \t\().4s, \a\().4s, \b\().4s
        bif     \a\().16b, \b\().16b, \t\().16b
.endm

// i = fcvtns(f) with x86 vcvtps2dq indefinite (0x80000000) where !(f < 2^31).
// f is destroyed. v28 = 2^31 (f32), v29 = 0x80000000.
.macro  CVT_X86 i, f
        fcvtns  \i\().4s, \f\().4s
        fcmgt   \f\().4s, v28.4s, \f\().4s
        bif     \i\().16b, v29.16b, \f\().16b
.endm

// ----------------------------------------------------------------------------
// void quantize_x_q8_0(const float *x, uint64 K)
// x0 = x (f32), x1 = K (multiple of 32, <= Q8_MAX_K)
//   q8_xq[0..K-1]  : int8 in [-127, 127]
//   q8_xs[0..K/32] : float32 scale = max_abs * (1/127)
// ----------------------------------------------------------------------------
        .type quantize_x_q8_0, %function
quantize_x_q8_0:
        lsr     x10, x1, #5                     // nb
        adrp    x11, q8_xq
        add     x11, x11, :lo12:q8_xq
        adrp    x12, q8_xs
        add     x12, x12, :lo12:q8_xs
        adrp    x13, .Lq8c
        add     x13, x13, :lo12:.Lq8c
        ldr     s25, [x13, #0]                  // 1/127
        ldr     s26, [x13, #4]                  // 127.0
        movi    v27.16b, #0x81                  // int8 -127
        movi    v28.4s, #0x4F, lsl #24          // 2^31 = 0x4F000000
        movi    v29.4s, #0x80, lsl #24          // 0x80000000
        mov     x9, #0                          // b
1:
        cmp     x9, x10
        b.hs    4f
        ld1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x0], #64
        ld1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x0], #64

        fabs    v16.4s, v0.4s                   // |x| (bitwise, as vandps)
        fabs    v17.4s, v1.4s
        fabs    v18.4s, v2.4s
        fabs    v19.4s, v3.4s
        fabs    v20.4s, v4.4s
        fabs    v21.4s, v5.4s
        fabs    v22.4s, v6.4s
        fabs    v23.4s, v7.4s
        MAXSEL  v16, v18, v24                   // ymm4 = max(|ymm0|, |ymm1|)
        MAXSEL  v17, v19, v24
        MAXSEL  v20, v22, v24                   // ymm6 = max(|ymm2|, |ymm3|)
        MAXSEL  v21, v23, v24
        MAXSEL  v16, v20, v24                   // ymm4 = max(ymm4, ymm6)
        MAXSEL  v17, v21, v24
        MAXSEL  v16, v17, v24                   // xmm4 = max(lo, hi)
        ext     v17.16b, v16.16b, v16.16b, #8   // [l2, l3, ...] (vshufps 0x0E)
        MAXSEL  v16, v17, v24                   // lanes 0,1 = max(l0,l2), max(l1,l3)
        mov     s17, v16.s[1]                   // vshufps 0x01
        fcmp    s16, s17                        // vmaxss
        fcsel   s16, s16, s17, gt               // max_abs

        fmul    s18, s16, s25                   // scale_x = max_abs * (1/127)
        str     s18, [x12, x9, lsl #2]

        movi    d30, #0                         // inv_scale = 0 if !(max_abs > 0)
        fcmp    s16, #0.0
        b.le    2f                              // x86 jbe (incl. unordered)
        fdiv    s30, s26, s16                   // 127 / max_abs
2:
        fmul    v0.4s, v0.4s, v30.s[0]
        fmul    v1.4s, v1.4s, v30.s[0]
        fmul    v2.4s, v2.4s, v30.s[0]
        fmul    v3.4s, v3.4s, v30.s[0]
        fmul    v4.4s, v4.4s, v30.s[0]
        fmul    v5.4s, v5.4s, v30.s[0]
        fmul    v6.4s, v6.4s, v30.s[0]
        fmul    v7.4s, v7.4s, v30.s[0]
        CVT_X86 v16, v0
        CVT_X86 v17, v1
        CVT_X86 v18, v2
        CVT_X86 v19, v3
        CVT_X86 v20, v4
        CVT_X86 v21, v5
        CVT_X86 v22, v6
        CVT_X86 v23, v7
        // Saturating narrow int32 -> int16 -> int8 (= vpackssdw/vpacksswb;
        // lanes stay linear so no vpermd fix-up is needed).
        sqxtn   v0.4h, v16.4s
        sqxtn2  v0.8h, v17.4s
        sqxtn   v1.4h, v18.4s
        sqxtn2  v1.8h, v19.4s
        sqxtn   v2.4h, v20.4s
        sqxtn2  v2.8h, v21.4s
        sqxtn   v3.4h, v22.4s
        sqxtn2  v3.8h, v23.4s
        sqxtn   v4.8b, v0.8h
        sqxtn2  v4.16b, v1.8h
        sqxtn   v5.8b, v2.8h
        sqxtn2  v5.16b, v3.8h
        smax    v4.16b, v4.16b, v27.16b         // clamp >= -127
        smax    v5.16b, v5.16b, v27.16b
        add     x14, x11, x9, lsl #5
        stp     q4, q5, [x14]
        add     x9, x9, #1
        b       1b
4:
        ret
        .size quantize_x_q8_0, . - quantize_x_q8_0

// One 32-byte block: acc_lo/acc_hi += float(int8dot) * v24.s[lane]
// x13 = xq ptr, x12 = w ptr, off = byte offset. Temps v0-v7.
.macro  Q8BLK off, acc_lo, acc_hi, lane
        ldp     q0, q1, [x13, #\off]            // x (int8, never -128)
        ldp     q2, q3, [x12, #\off]            // w (int8)
        abs     v4.16b, v0.16b                  // |x|           (vpabsb)
        abs     v5.16b, v1.16b
        cmlt    v6.16b, v0.16b, #0
        cmlt    v7.16b, v1.16b, #0
        neg     v0.16b, v2.16b                  // -w, wrapping
        neg     v1.16b, v3.16b
        bit     v2.16b, v0.16b, v6.16b          // psign(w, x)   (vpsignb)
        bit     v3.16b, v1.16b, v7.16b
        movi    v6.4s, #0
        movi    v7.4s, #0
        sdot    v6.4s, v4.16b, v2.16b           // vpmaddubsw + vpmaddwd(ones)
        sdot    v7.4s, v5.16b, v3.16b
        scvtf   v6.4s, v6.4s
        scvtf   v7.4s, v7.4s
        fmla    \acc_lo\().4s, v6.4s, v24.s[\lane]
        fmla    \acc_hi\().4s, v7.4s, v24.s[\lane]
.endm

// ----------------------------------------------------------------------------
// void matmul_q8_0_range(const void *W, const float *x, float *out,
//                        uint64 K, uint64 r0, uint64 r1)
// x0 = W, x1 = x (unused: activations come from q8_xq/q8_xs), x2 = out,
// x3 = K (multiple of 32, <= Q8_MAX_K), x4 = r0, x5 = r1.
// out[r] for r in [r0, r1); nothing if (int64)(r1 - r0) <= 0.
// acc0..acc3 (x86 ymm0..ymm3) = (v16,v17) (v18,v19) (v20,v21) (v22,v23).
// Per row: 4-block (128 B) groups, then 1-block tail into acc0, then
// ((acc0+acc1)+(acc2+acc3)), hadd x2 within each half, lo + hi.
// ----------------------------------------------------------------------------
        .type matmul_q8_0_range, %function
matmul_q8_0_range:
        subs    x6, x5, x4                      // rows_left
        b.le    9f
        add     x2, x2, x4, lsl #2              // out_ptr = out + r0*4
        adrp    x7, q8_xq
        add     x7, x7, :lo12:q8_xq
        adrp    x8, q8_xs
        add     x8, x8, :lo12:q8_xs
        and     x9, x3, #~127                   // K_128
        movz    w16, #0x7FC0, lsl #16           // A64 default NaN
        movz    w17, #0xFFC0, lsl #16           // x86 default NaN
        adrp    x10, g_fp16_scales
        ldr     w10, [x10, :lo12:g_fp16_scales]
        cbnz    w10, 5f

        // ===================== v1 FP32 scales ==========================
        add     x10, x3, x3, lsr #3             // row_stride
        madd    x11, x4, x10, x0                // w_cur = W + r0*row_stride
1:
        add     x15, x11, x3                    // s_cur
        movi    v16.2d, #0
        movi    v17.2d, #0
        movi    v18.2d, #0
        movi    v19.2d, #0
        movi    v20.2d, #0
        movi    v21.2d, #0
        movi    v22.2d, #0
        movi    v23.2d, #0
        mov     x14, #0                         // b_q (bytes)
        mov     x4, #0                          // b_s (fp32 scale byte offset)
        cbz     x9, 3f
2:
        add     x12, x15, x14                   // prefetch [s_cur + b_q], +64
        prfm    pldl1keep, [x12]
        prfm    pldl1keep, [x12, #64]
        ldr     q24, [x15, x4]                  // 4x scale_w
        ldr     q25, [x8, x4]                   // 4x scale_x
        fmul    v24.4s, v24.4s, v25.4s
        add     x12, x11, x14
        add     x13, x7, x14
        Q8BLK   0,  v16, v17, 0
        Q8BLK   32, v18, v19, 1
        Q8BLK   64, v20, v21, 2
        Q8BLK   96, v22, v23, 3
        add     x14, x14, #128
        add     x4, x4, #16
        cmp     x14, x9
        b.lo    2b
3:
        cmp     x14, x3
        b.hs    4f
        ldr     s24, [x15, x4]
        ldr     s25, [x8, x4]
        fmul    s24, s24, s25
        add     x12, x11, x14
        add     x13, x7, x14
        Q8BLK   0, v16, v17, 0
        add     x14, x14, #32
        add     x4, x4, #4
        b       3b
4:
        fadd    v16.4s, v16.4s, v18.4s
        fadd    v17.4s, v17.4s, v19.4s
        fadd    v20.4s, v20.4s, v22.4s
        fadd    v21.4s, v21.4s, v23.4s
        fadd    v16.4s, v16.4s, v20.4s
        fadd    v17.4s, v17.4s, v21.4s
        faddp   v16.4s, v16.4s, v16.4s
        faddp   v17.4s, v17.4s, v17.4s
        faddp   s16, v16.2s
        faddp   s17, v17.2s
        fadd    s16, s16, s17
        fmov    w12, s16
        cmp     w12, w16
        csel    w12, w17, w12, eq
        str     w12, [x2], #4
        add     x11, x11, x10
        subs    x6, x6, #1
        b.ne    1b
        b       9f

        // ===================== v2 FP16 scales ==========================
5:
        add     x10, x3, x3, lsr #4             // row_stride
        madd    x11, x4, x10, x0
6:
        add     x15, x11, x3                    // s_cur (fp16)
        movi    v16.2d, #0
        movi    v17.2d, #0
        movi    v18.2d, #0
        movi    v19.2d, #0
        movi    v20.2d, #0
        movi    v21.2d, #0
        movi    v22.2d, #0
        movi    v23.2d, #0
        mov     x14, #0                         // b_q
        mov     x4, #0                          // b_s (fp16 byte offset; xs = 2*b_s)
        cbz     x9, 8f
7:
        add     x12, x15, x14
        prfm    pldl1keep, [x12]
        prfm    pldl1keep, [x12, #64]
        ldr     d24, [x15, x4]                  // 4x fp16 scale_w
        fcvtl   v24.4s, v24.4h
        add     x12, x8, x4, lsl #1
        ldr     q25, [x12]                      // 4x scale_x
        fmul    v24.4s, v24.4s, v25.4s
        add     x12, x11, x14
        add     x13, x7, x14
        Q8BLK   0,  v16, v17, 0
        Q8BLK   32, v18, v19, 1
        Q8BLK   64, v20, v21, 2
        Q8BLK   96, v22, v23, 3
        add     x14, x14, #128
        add     x4, x4, #8
        cmp     x14, x9
        b.lo    7b
8:
        cmp     x14, x3
        b.hs    10f
        ldr     h24, [x15, x4]
        fcvt    s24, h24
        add     x12, x8, x4, lsl #1
        ldr     s25, [x12]
        fmul    s24, s24, s25
        add     x12, x11, x14
        add     x13, x7, x14
        Q8BLK   0, v16, v17, 0
        add     x14, x14, #32
        add     x4, x4, #2
        b       8b
10:
        fadd    v16.4s, v16.4s, v18.4s
        fadd    v17.4s, v17.4s, v19.4s
        fadd    v20.4s, v20.4s, v22.4s
        fadd    v21.4s, v21.4s, v23.4s
        fadd    v16.4s, v16.4s, v20.4s
        fadd    v17.4s, v17.4s, v21.4s
        faddp   v16.4s, v16.4s, v16.4s
        faddp   v17.4s, v17.4s, v17.4s
        faddp   s16, v16.2s
        faddp   s17, v17.2s
        fadd    s16, s16, s17
        fmov    w12, s16
        cmp     w12, w16
        csel    w12, w17, w12, eq
        str     w12, [x2], #4
        add     x11, x11, x10
        subs    x6, x6, #1
        b.ne    6b
9:
        ret
        .size matmul_q8_0_range, . - matmul_q8_0_range

// ----------------------------------------------------------------------------
// float dot_f32_avx2(const float *a, const float *b, uint64 n) -> s0
// x0 = a, x1 = b, x2 = n (multiple of 32). Only s0 is defined on return.
// ----------------------------------------------------------------------------
        .type dot_f32_avx2, %function
dot_f32_avx2:
        movi    v16.2d, #0
        movi    v17.2d, #0
        movi    v18.2d, #0
        movi    v19.2d, #0
        movi    v20.2d, #0
        movi    v21.2d, #0
        movi    v22.2d, #0
        movi    v23.2d, #0
        lsl     x2, x2, #2
        mov     x9, #0
1:
        cmp     x9, x2
        b.hs    2f
        add     x10, x0, x9
        add     x11, x1, x9
        ldp     q0, q1, [x10]
        ldp     q2, q3, [x10, #32]
        ldp     q4, q5, [x10, #64]
        ldp     q6, q7, [x10, #96]
        ldp     q24, q25, [x11]
        ldp     q26, q27, [x11, #32]
        ldp     q28, q29, [x11, #64]
        ldp     q30, q31, [x11, #96]
        fmla    v16.4s, v0.4s, v24.4s
        fmla    v17.4s, v1.4s, v25.4s
        fmla    v18.4s, v2.4s, v26.4s
        fmla    v19.4s, v3.4s, v27.4s
        fmla    v20.4s, v4.4s, v28.4s
        fmla    v21.4s, v5.4s, v29.4s
        fmla    v22.4s, v6.4s, v30.4s
        fmla    v23.4s, v7.4s, v31.4s
        add     x9, x9, #128
        b       1b
2:
        fadd    v16.4s, v16.4s, v18.4s          // ymm0 = acc0 + acc1
        fadd    v17.4s, v17.4s, v19.4s
        fadd    v20.4s, v20.4s, v22.4s          // ymm2 = acc2 + acc3
        fadd    v21.4s, v21.4s, v23.4s
        fadd    v16.4s, v16.4s, v20.4s
        fadd    v17.4s, v17.4s, v21.4s
        fadd    v16.4s, v16.4s, v17.4s          // xmm0 = lo + hi
        faddp   v16.4s, v16.4s, v16.4s          // vhaddps
        faddp   s0, v16.2s                      // vhaddps -> lane 0
        fmov    w9, s0
        movz    w10, #0x7FC0, lsl #16
        movz    w11, #0xFFC0, lsl #16
        cmp     w9, w10
        csel    w9, w11, w9, eq                 // default NaN -> x86 default NaN
        fmov    s0, w9
        ret
        .size dot_f32_avx2, . - dot_f32_avx2

// ----------------------------------------------------------------------------
// void saxpy_f32_avx2(float *dst, const float *src, uint64 n, float alpha)
// x0 = dst, x1 = src, x2 = n (multiple of 32), s0 = alpha
// dst[i] += alpha * src[i]   (fused, as vfmadd231ps)
// ----------------------------------------------------------------------------
        .type saxpy_f32_avx2, %function
saxpy_f32_avx2:
        lsl     x2, x2, #2
        mov     x9, #0
1:
        cmp     x9, x2
        b.hs    2f
        add     x10, x0, x9
        add     x11, x1, x9
        ldp     q1, q2, [x10]
        ldp     q3, q4, [x10, #32]
        ldp     q5, q6, [x10, #64]
        ldp     q7, q16, [x10, #96]
        ldp     q24, q25, [x11]
        ldp     q26, q27, [x11, #32]
        ldp     q28, q29, [x11, #64]
        ldp     q30, q31, [x11, #96]
        fmla    v1.4s, v24.4s, v0.s[0]
        fmla    v2.4s, v25.4s, v0.s[0]
        fmla    v3.4s, v26.4s, v0.s[0]
        fmla    v4.4s, v27.4s, v0.s[0]
        fmla    v5.4s, v28.4s, v0.s[0]
        fmla    v6.4s, v29.4s, v0.s[0]
        fmla    v7.4s, v30.4s, v0.s[0]
        fmla    v16.4s, v31.4s, v0.s[0]
        stp     q1, q2, [x10]
        stp     q3, q4, [x10, #32]
        stp     q5, q6, [x10, #64]
        stp     q7, q16, [x10, #96]
        add     x9, x9, #128
        b       1b
2:
        ret
        .size saxpy_f32_avx2, . - saxpy_f32_avx2

// ============================================================================
        .section .rodata
        .balign 16
.Lq8c:
        .word   0x3C010204              // +0 q8_inv_127 = 1/127
        .word   0x42FE0000              // +4 q8_f127 = 127.0

        .bss
        .balign 64
g_fp16_scales:
        .skip   4
        .balign 64
q8_xq:
        .skip   Q8_MAX_K
        .balign 64
q8_xs:
        .skip   (Q8_MAX_K / 32) * 4
