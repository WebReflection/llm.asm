// ============================================================================
// q8il.inc -- row-interleaved Q8_0 copy and its kernels (included by matmul.s
// in the tunable fast build with Q8T_REPACK=1, and in the run-time selection
// build, Q8_RTSEL=1, for il16sdot / il8mmla; see DESIGN.md "Interleaved").
//
// Layout of one group of 4 rows (4g .. 4g+3) of a matrix with K columns:
// K/32 blocks of 128 + 4*ss bytes (ss = 2 for fp16 scales, 4 for fp32). Block
// b holds its 128 weight bytes, chunk c (Q8_IL bytes) of row r at
// (c*4 + r) * Q8_IL, then the 4 rows' scales as in the file, row r at
// 128 + r*ss. Scales sit next to their weights, so the kernel reads one
// stream; with the scales after all weights of the group it stalled on the
// scale loads (Neoverse V1, long rows).
// Group stride = 4 * row_stride, i.e. the copy has the same size as the
// original plus zero rows padding M up to a multiple of 4 (outputs of pad rows
// are computed and discarded).
//
// Arithmetic = A5 (V19): per block one exact int total per row, one scvtf, one
// fmla per block into F[b % 4] (tail blocks into t), row result
// ((F0+F1)+(F2+F3)) + t. Here the 4 rows sit in the 4 lanes, so the per-lane
// operation sequence is the same as V19's per row: identical bytes.
// ============================================================================

        .include "constants.inc"
        .if     Q8_MMLA || Q8_RTSEL
        .arch_extension i8mm                    // Q8_RTSEL: smmla only runs with HWCAP2_I8MM
        .endif

        .equ    Q8_TAB_MAX, 1024
        .equ    Q8_MADV_HUGEPAGE, 14            // include/uapi/asm-generic/mman-common.h
        .equ    Q8_SYS_MADVISE, 233             // include/uapi/asm-generic/unistd.h
        .equ    Q8_MADV_DONTNEED, 4
        .equ    Q8_EINVAL, 22

        .global q8_prepare_model
        .global q8_register
        .global q8_set_keep_source

// U (v26) = per-row int totals of one block: x in v0/v1, the block's 128
// weight bytes in v2-v7, v24, v25 (16-byte pieces 0..7).
.macro  QIU
        .if     Q8_IL == 8
        movi    v26.4s, #0                      // rows 0,1
        movi    v27.4s, #0                      // rows 2,3
        .irp    c, 0, 1, 2, 3
        .if     \c == 0
        dup     v28.2d, v0.d[0]
        .elseif \c == 1
        dup     v28.2d, v0.d[1]
        .elseif \c == 2
        dup     v28.2d, v1.d[0]
        .else
        dup     v28.2d, v1.d[1]
        .endif
        .if     \c == 0
        QIDOT   26, 2
        QIDOT   27, 3
        .elseif \c == 1
        QIDOT   26, 4
        QIDOT   27, 5
        .elseif \c == 2
        QIDOT   26, 6
        QIDOT   27, 7
        .else
        QIDOT   26, 24
        QIDOT   27, 25
        .endif
        .endr
        .if     Q8_MMLA
        uzp1    v26.4s, v26.4s, v27.4s          // [r0 r0 r1 r1],[r2 r2 r3 r3] -> [r0 r1 r2 r3]
        .else
        addp    v26.4s, v26.4s, v27.4s
        .endif
        .else
        movi    v26.4s, #0
        movi    v27.4s, #0
        movi    v28.4s, #0
        movi    v29.4s, #0
        .if     Q8_IL == 16                     // piece (c*4 + r)
        sdot    v26.4s, v2.16b, v0.16b
        sdot    v26.4s, v6.16b, v1.16b
        sdot    v27.4s, v3.16b, v0.16b
        sdot    v27.4s, v7.16b, v1.16b
        sdot    v28.4s, v4.16b, v0.16b
        sdot    v28.4s, v24.16b, v1.16b
        sdot    v29.4s, v5.16b, v0.16b
        sdot    v29.4s, v25.16b, v1.16b
        .else                                   // IL 32: piece (r*2 + c)
        sdot    v26.4s, v2.16b, v0.16b
        sdot    v26.4s, v3.16b, v1.16b
        sdot    v27.4s, v4.16b, v0.16b
        sdot    v27.4s, v5.16b, v1.16b
        sdot    v28.4s, v6.16b, v0.16b
        sdot    v28.4s, v7.16b, v1.16b
        sdot    v29.4s, v24.16b, v0.16b
        sdot    v29.4s, v25.16b, v1.16b
        .endif
        addp    v26.4s, v26.4s, v27.4s
        addp    v28.4s, v28.4s, v29.4s
        addp    v26.4s, v26.4s, v28.4s
        .endif
.endm

.macro  QIDOT acc, w
        .if     Q8_MMLA
        smmla   v\acc\().4s, v\w\().16b, v28.16b
        .else
        sdot    v\acc\().4s, v\w\().16b, v28.16b
        .endif
.endm

// One block: G (v<g>) += float(U) * (ws[4 rows] * xs.s[lane])
.macro  QIBLK fp16, g, lane
        ldp     q0, q1, [x13], #32
        ldp     q2, q3, [x15]
        ldp     q4, q5, [x15, #32]
        ldp     q6, q7, [x15, #64]
        ldp     q24, q25, [x15, #96]
        .if     \fp16
        ldr     d21, [x15, #128]
        add     x15, x15, #136
        .else
        ldr     q21, [x15, #128]
        add     x15, x15, #144
        .endif
        QIU
        scvtf   v26.4s, v26.4s
        .if     \fp16
        fcvtl   v21.4s, v21.4h
        .endif
        fmul    v23.4s, v21.4s, v22.s[\lane]
        fmla    v\g\().4s, v26.4s, v23.4s
.endm

// ----------------------------------------------------------------------------
// q8i_range: x0 = interleaved base (group 0), x2 out, x3 K, x4 r0, x5 r1
// (r0 < r1). Leaf; clobbers x0-x17, v0-v7, v16-v31.
// ----------------------------------------------------------------------------
.macro  QIRANGE fp16
        .if     \fp16
        add     x10, x3, x3, lsr #4
        .else
        add     x10, x3, x3, lsr #3
        .endif
        lsl     x10, x10, #2                    // group stride
        lsr     x1, x4, #2                      // g
        add     x6, x5, #3
        lsr     x6, x6, #2                      // g_end
        madd    x12, x1, x10, x0                // group ptr
1:
        mov     x13, x7
        mov     x14, x8
        mov     x15, x12
        movi    v16.2d, #0
        movi    v17.2d, #0
        movi    v18.2d, #0
        movi    v19.2d, #0
        movi    v20.2d, #0
        mov     x17, x9
        cbz     x17, 3f
2:
        ldr     q22, [x14], #16
        QIBLK   \fp16, 16, 0
        QIBLK   \fp16, 17, 1
        QIBLK   \fp16, 18, 2
        QIBLK   \fp16, 19, 3
        subs    x17, x17, #128
        b.ne    2b
3:
        sub     x17, x3, x9
        cbz     x17, 5f
4:
        ldr     s22, [x14], #4
        QIBLK   \fp16, 20, 0
        subs    x17, x17, #32
        b.ne    4b
5:
        fadd    v16.4s, v16.4s, v17.4s
        fadd    v18.4s, v18.4s, v19.4s
        fadd    v16.4s, v16.4s, v18.4s
        fadd    v16.4s, v16.4s, v20.4s
        cmeq    v29.4s, v16.4s, v30.4s          // A64 default NaN -> x86's
        bit     v16.16b, v31.16b, v29.16b
        lsl     x13, x1, #2                     // first row of the group
        add     x14, x2, x13, lsl #2
        cmp     x13, x4
        b.lo    6f
        add     x15, x13, #4
        cmp     x15, x5
        b.hi    6f
        str     q16, [x14]
        b       7f
6:
        QILANE  0
        QILANE  1
        QILANE  2
        QILANE  3
7:
        add     x12, x12, x10
        add     x1, x1, #1
        cmp     x1, x6
        b.lo    1b
.endm

// store lane l of v16 if r0 <= first_row + l < r1 (x13 first row, x14 out)
.macro  QILANE l
        add     x15, x13, #\l
        cmp     x15, x4
        b.lo    8f
        cmp     x15, x5
        b.hs    8f
        add     x17, x14, #(4 * \l)
        st1     {v16.s}[\l], [x17]
8:
.endm

// Q8IL_FUNCS sfx: q8i_range<sfx> and q8_repack_rows<sfx> for the current
// Q8_IL / Q8_MMLA (expanded once per interleave in the Q8_RTSEL build).
.macro  Q8IL_FUNCS sfx
        .type q8i_range\sfx, %function
q8i_range\sfx:
        adrp    x7, q8_xq
        add     x7, x7, :lo12:q8_xq
        adrp    x8, q8_xs
        add     x8, x8, :lo12:q8_xs
        and     x9, x3, #~127
        movz    w10, #0x7FC0, lsl #16
        dup     v30.4s, w10
        movz    w10, #0xFFC0, lsl #16
        dup     v31.4s, w10
        adrp    x10, g_fp16_scales
        ldr     w10, [x10, :lo12:g_fp16_scales]
        cbnz    w10, 20f
        QIRANGE 0
        ret
20:
        QIRANGE 1
        ret
        .size q8i_range\sfx, . - q8i_range\sfx

// ----------------------------------------------------------------------------
// q8_repack_rows(x0 W, x1 row_lo, x2 row_hi, x3 K, x4 dst, x5 g0): writes rows
// [row_lo, row_hi) of the plain matrix W into the interleaved buffer dst whose
// first group is g0. Other rows of dst are left as they are (zero). Leaf.
// ----------------------------------------------------------------------------
        .type q8_repack_rows\sfx, %function
q8_repack_rows\sfx:
        adrp    x6, g_fp16_scales
        ldr     w6, [x6, :lo12:g_fp16_scales]
        cmp     w6, #0
        mov     x7, #4
        mov     x8, #2
        csel    x7, x8, x7, ne                  // ss
        lsr     x8, x3, #3
        lsr     x9, x3, #4
        csel    x8, x9, x8, ne
        add     x8, x8, x3                      // row stride
        lsl     x9, x8, #2                      // group stride
        lsr     x10, x3, #5                     // nb
1:
        cmp     x1, x2
        b.hs    9f
        madd    x11, x1, x8, x0                 // src row
        lsr     x12, x1, #2
        sub     x12, x12, x5
        madd    x12, x12, x9, x4                // group base
        and     x13, x1, #3                     // r
        // weights
        mov     x14, x11
        mov     x15, #Q8_IL
        madd    x15, x13, x15, x12              // dst + r*IL
        mov     x16, x10
2:
        .if     Q8_IL == 8
        ldp     x6, x17, [x14]
        str     x6, [x15]
        str     x17, [x15, #32]
        ldp     x6, x17, [x14, #16]
        str     x6, [x15, #64]
        str     x17, [x15, #96]
        .elseif Q8_IL == 16
        ldp     q0, q1, [x14]
        str     q0, [x15]
        str     q1, [x15, #64]
        .else
        ldp     q0, q1, [x14]
        stp     q0, q1, [x15]
        .endif
        add     x14, x14, #32
        add     x15, x15, #128
        add     x15, x15, x7, lsl #2            // block stride 128 + 4*ss
        subs    x16, x16, #1
        b.ne    2b
        // scales
        add     x14, x11, x3                    // src scales
        add     x15, x12, #128
        madd    x15, x13, x7, x15               // dst + 128 + r*ss
        mov     x16, x10
        cmp     x7, #2
        b.ne    4f
3:
        ldrh    w6, [x14], #2
        strh    w6, [x15]
        add     x15, x15, #136
        subs    x16, x16, #1
        b.ne    3b
        b       5f
4:
        ldr     w6, [x14], #4
        str     w6, [x15]
        add     x15, x15, #144
        subs    x16, x16, #1
        b.ne    4b
5:
        add     x1, x1, #1
        b       1b
9:
        ret
        .size q8_repack_rows\sfx, . - q8_repack_rows\sfx

// ----------------------------------------------------------------------------
// q8_unpack_row(x0 interleaved base, x1 row, x2 K, x3 dst): the reverse of
// q8_repack_rows for one row: its K weights and scales as in the file
// (token lookups in an interleaved embedding). Leaf; clobbers x6-x17, v0, v1.
// ----------------------------------------------------------------------------
        .type q8_unpack_row\sfx, %function
q8_unpack_row\sfx:
        adrp    x6, g_fp16_scales
        ldr     w6, [x6, :lo12:g_fp16_scales]
        cmp     w6, #0
        mov     x7, #4
        mov     x8, #2
        csel    x7, x8, x7, ne                  // ss
        lsr     x8, x2, #3
        lsr     x9, x2, #4
        csel    x8, x9, x8, ne
        add     x8, x8, x2                      // row stride
        lsl     x9, x8, #2                      // group stride
        lsr     x10, x2, #5                     // nb
        lsr     x12, x1, #2
        madd    x12, x12, x9, x0                // group base
        and     x13, x1, #3                     // r
        mov     x14, x3
        mov     x15, #Q8_IL
        madd    x15, x13, x15, x12              // src + r*IL
        mov     x16, x10
1:
        .if     Q8_IL == 8
        ldr     x6, [x15]
        ldr     x17, [x15, #32]
        stp     x6, x17, [x14]
        ldr     x6, [x15, #64]
        ldr     x17, [x15, #96]
        stp     x6, x17, [x14, #16]
        .elseif Q8_IL == 16
        ldr     q0, [x15]
        ldr     q1, [x15, #64]
        stp     q0, q1, [x14]
        .else
        ldp     q0, q1, [x15]
        stp     q0, q1, [x14]
        .endif
        add     x14, x14, #32
        add     x15, x15, #128
        add     x15, x15, x7, lsl #2            // block stride 128 + 4*ss
        subs    x16, x16, #1
        b.ne    1b
        add     x14, x3, x2                     // dst scales
        add     x15, x12, #128
        madd    x15, x13, x7, x15               // src + 128 + r*ss
        mov     x16, x10
        cmp     x7, #2
        b.ne    3f
2:
        ldrh    w6, [x15]
        strh    w6, [x14], #2
        add     x15, x15, #136
        subs    x16, x16, #1
        b.ne    2b
        ret
3:
        ldr     w6, [x15]
        str     w6, [x14], #4
        add     x15, x15, #144
        subs    x16, x16, #1
        b.ne    3b
        ret
        .size q8_unpack_row\sfx, . - q8_unpack_row\sfx

.endm

        .if     Q8_RTSEL
        .set    Q8_IL, 16
        .set    Q8_MMLA, 0
        Q8IL_FUNCS _il16
        .set    Q8_IL, 8
        .set    Q8_MMLA, 1
        Q8IL_FUNCS _il8m
        .else
        Q8IL_FUNCS _t
        .endif

// ----------------------------------------------------------------------------
// q8_row_stride(x0 K, x1 wtype) -> x0: bytes per row in the file. wtype 0:
// Q8_0 (K + K/8 or K + K/16 by g_fp16_scales); 1 / 2: Q4_0 / Q4_K
// (K/2 + K/16). Leaf; clobbers x9.
// q8_group_stride(x0 K, x1 wtype) -> x0: bytes per 4-row group of the
// interleaved copy: 4 * row stride, Q4_K: K/256 * 592 (q4il.inc).
// ----------------------------------------------------------------------------
        .type q8_row_stride, %function
q8_row_stride:
        cbnz    x1, 2f
        adrp    x9, g_fp16_scales
        ldr     w9, [x9, :lo12:g_fp16_scales]
        cbnz    w9, 1f
        add     x0, x0, x0, lsr #3
        ret
1:
        add     x0, x0, x0, lsr #4
        ret
2:
        lsr     x9, x0, #1
        add     x0, x9, x0, lsr #4
        ret
        .size q8_row_stride, . - q8_row_stride

        .type q8_group_stride, %function
q8_group_stride:
        cmp     x1, #2
        b.eq    1f
        mov     x10, x30
        bl      q8_row_stride
        lsl     x0, x0, #2
        ret     x10
1:
        add     x9, x0, x0, lsl #2
        add     x9, x9, x0, lsl #5
        lsr     x0, x9, #4                      // K * 37 / 16
        ret
        .size q8_group_stride, . - q8_group_stride

// ----------------------------------------------------------------------------
// void *q8_register(x0 W, x1 M, x2 K, x3 wtype): interleaved copy of W
// (anonymous mmap, MADV_HUGEPAGE when Q8T_THP=1 and always in the Q8_RTSEL
// build), entered in the lookup table. wtype: 0 Q8_0, 1 Q4_0, 2 Q4_K (the
// tunable repack build knows Q8_0 only). In the Q8_RTSEL build, when the
// kernel selected for that weight type has no repack function (a plain
// kernel: the NUMA copy) it is a plain byte copy of the matrix instead,
// without madvise. Returns the copy or 0 (no memory / table full: matmul
// then uses W directly, same bytes). The table is kept sorted by W.
// Must run before any thread calls matmul_q8_0_range (single-threaded).
// ----------------------------------------------------------------------------
        .type q8_register, %function
q8_register:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     x19, x0                         // W
        mov     x20, x1                         // M
        mov     x21, x2                         // K
        mov     x25, x3                         // wtype
        adrp    x9, q8_tab_n
        ldr     x9, [x9, :lo12:q8_tab_n]
        cmp     x9, #Q8_TAB_MAX
        b.hs    8f
        .if     Q8_RTSEL
        adrp    x9, q8_rp_fn
        add     x9, x9, :lo12:q8_rp_fn
        ldr     x24, [x9, x25, lsl #3]          // 0: plain copy
        cbnz    x24, 30f
        mov     x0, x21
        mov     x1, x25
        bl      q8_row_stride
        mul     x22, x0, x20                    // size
        b       31f
30:
        .else
        cbnz    x25, 8f                         // Q8_0 only
        .endif
        mov     x0, x21
        mov     x1, x25
        bl      q8_group_stride
        add     x1, x20, #3
        lsr     x1, x1, #2
        mul     x22, x0, x1                     // size
31:
        mov     x0, x22
        bl      sys_mmap_anon
        tbnz    x0, #63, 8f
        mov     x23, x0                         // copy
        .if     Q8_THP
        .if     Q8_RTSEL
        cbz     x24, 32f
        .endif
        mov     x1, x22
        mov     x2, #Q8_MADV_HUGEPAGE
        mov     x8, #Q8_SYS_MADVISE
        svc     #0                              // advisory: result ignored
32:
        .endif
        mov     x0, x19
        mov     x1, #0
        mov     x2, x20
        mov     x3, x21
        mov     x4, x23
        mov     x5, #0
        .if     Q8_RTSEL
        cbz     x24, 33f
        blr     x24                             // the selected kernel's layout
        b       34f
33:
        mov     x1, x22
        bl      q8_copy_plain
34:
        .else
        bl      q8_repack_rows_t
        .endif
        adrp    x9, q8_tab_n                    // insert {W, copy}, sorted by W
        ldr     x10, [x9, :lo12:q8_tab_n]
        adrp    x11, q8_tab
        add     x11, x11, :lo12:q8_tab
        add     x15, x10, #1
35:
        cbz     x10, 36f
        sub     x12, x10, #1
        add     x13, x11, x12, lsl #4
        ldp     x14, x16, [x13]
        cmp     x14, x19
        b.ls    36f
        stp     x14, x16, [x13, #16]
        mov     x10, x12
        b       35b
36:
        add     x13, x11, x10, lsl #4
        stp     x19, x23, [x13]
        str     x15, [x9, :lo12:q8_tab_n]
        mov     x0, x23
        b       9f
8:
        mov     x0, #0
9:
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .size q8_register, . - q8_register

// ----------------------------------------------------------------------------
// What loader.s needs to put a matrix straight into its kernel's layout.
//
// q8_layout(x0 M, x1 K, x2 wtype) -> x0 = repack function of the kernel
//   selected for that weight type (rows [lo, hi) of a plain matrix into the
//   interleaved one, as q8_repack_rows), or 0: the kernel reads the file
//   layout. With a function: x1 = bytes of the interleaved matrix, x2 = 1 if
//   huge pages are wanted for it. Clobbers x9-x13.
// q8_layout_id() -> x0: names the layouts q8_layout hands out (the selected
//   kernels), so a model loaded earlier is not run with other kernels.
// q8_tab_add(x0 W, x1 copy) -> 0, or -1 (table full): matmul on W uses copy.
// q8_emb_row(x0 W, x1 row, x2 K, x3 wtype, x4 file row stride) -> x0 = that
//   row in the file layout: in place, or, when W is an interleaved matrix
//   (W is in the table and its kernel has a repack function), unpacked into
//   q8_row_tmp. One caller at a time (transformer_forward, token lookup).
// ----------------------------------------------------------------------------
        .global q8_layout
        .global q8_layout_id
        .global q8_tab_add
        .global q8_emb_row
        .type q8_layout, %function
q8_layout:
        .if     Q8_RTSEL
        adrp    x9, q8_rp_fn
        add     x9, x9, :lo12:q8_rp_fn
        ldr     x13, [x9, x2, lsl #3]
        cbz     x13, 8f
        .else
        cbnz    x2, 8f                          // tunable repack build: Q8_0 only
        adrp    x13, q8_repack_rows_t
        add     x13, x13, :lo12:q8_repack_rows_t
        .endif
        mov     x11, x30
        add     x12, x0, #3
        lsr     x12, x12, #2                    // groups
        mov     x0, x1
        mov     x1, x2
        bl      q8_group_stride
        mul     x1, x0, x12
        mov     x0, x13
        mov     x2, #Q8_THP
        ret     x11
8:
        mov     x0, #0
        ret
        .size q8_layout, . - q8_layout

        .type q8_layout_id, %function
q8_layout_id:
        .if     Q8_RTSEL
        adrp    x9, q8_sel_id
        ldr     x0, [x9, :lo12:q8_sel_id]
        adrp    x9, q4_sel_id
        ldr     x9, [x9, :lo12:q4_sel_id]
        orr     x0, x0, x9, lsl #8
        orr     x0, x0, #0x10000
        .else
        mov     x0, #0x20000
        .endif
        ret
        .size q8_layout_id, . - q8_layout_id

        .type q8_tab_add, %function
q8_tab_add:
        adrp    x9, q8_tab_n                    // insert {W, copy}, sorted by W
        ldr     x10, [x9, :lo12:q8_tab_n]
        cmp     x10, #Q8_TAB_MAX
        b.hs    8f
        adrp    x11, q8_tab
        add     x11, x11, :lo12:q8_tab
        add     x15, x10, #1
1:
        cbz     x10, 2f
        sub     x12, x10, #1
        add     x13, x11, x12, lsl #4
        ldp     x14, x16, [x13]
        cmp     x14, x0
        b.ls    2f
        stp     x14, x16, [x13, #16]
        mov     x10, x12
        b       1b
2:
        add     x13, x11, x10, lsl #4
        stp     x0, x1, [x13]
        str     x15, [x9, :lo12:q8_tab_n]
        mov     x0, #0
        ret
8:
        mov     x0, #-1
        ret
        .size q8_tab_add, . - q8_tab_add

        .type q8_emb_row, %function
q8_emb_row:
        adrp    x9, q8_tab_n
        ldr     x9, [x9, :lo12:q8_tab_n]
        adrp    x10, q8_tab
        add     x10, x10, :lo12:q8_tab
1:
        cbz     x9, 8f
        ldp     x11, x12, [x10], #16
        cmp     x11, x0
        b.eq    2f
        sub     x9, x9, #1
        b       1b
2:
        mov     x0, x12                         // the copy
        .if     Q8_RTSEL
        adrp    x9, q8_rp_fn
        add     x9, x9, :lo12:q8_rp_fn
        ldr     x9, [x9, x3, lsl #3]
        adrp    x11, q8_unpack_row_il16
        add     x11, x11, :lo12:q8_unpack_row_il16
        adrp    x10, q8_repack_rows_il16
        add     x10, x10, :lo12:q8_repack_rows_il16
        cmp     x9, x10
        b.eq    3f
        adrp    x11, q8_unpack_row_il8m
        add     x11, x11, :lo12:q8_unpack_row_il8m
        adrp    x10, q8_repack_rows_il8m
        add     x10, x10, :lo12:q8_repack_rows_il8m
        cmp     x9, x10
        b.eq    3f
        adrp    x11, q4_unpack_row_0
        add     x11, x11, :lo12:q4_unpack_row_0
        adrp    x10, q4_repack_rows_0
        add     x10, x10, :lo12:q4_repack_rows_0
        cmp     x9, x10
        b.ne    8f                              // a plain copy: the file layout
        .else
        adrp    x11, q8_unpack_row_t
        add     x11, x11, :lo12:q8_unpack_row_t
        .endif
3:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        adrp    x3, q8_row_tmp
        add     x3, x3, :lo12:q8_row_tmp
        blr     x11
        adrp    x0, q8_row_tmp
        add     x0, x0, :lo12:q8_row_tmp
        ldp     x29, x30, [sp], #16
        ret
8:
        madd    x0, x1, x4, x0
        ret
        .size q8_emb_row, . - q8_emb_row

        .if     Q8_RTSEL
// ----------------------------------------------------------------------------
// q8_copy_plain(x0 W, x1 bytes, x4 dst): copy the matrix as it is (same
// layout, same row stride). Leaf; clobbers x0, x4, x10, x11, v0-v3.
// ----------------------------------------------------------------------------
        .type q8_copy_plain, %function
q8_copy_plain:
        mov     x10, x1                         // bytes
1:
        cmp     x10, #64
        b.lo    2f
        ldp     q0, q1, [x0]
        ldp     q2, q3, [x0, #32]
        add     x0, x0, #64
        stp     q0, q1, [x4]
        stp     q2, q3, [x4, #32]
        add     x4, x4, #64
        sub     x10, x10, #64
        b       1b
2:
        cbz     x10, 3f
        ldrb    w11, [x0], #1
        strb    w11, [x4], #1
        sub     x10, x10, #1
        b       2b
3:
        ret
        .size q8_copy_plain, . - q8_copy_plain
        .endif

// ----------------------------------------------------------------------------
// q8_release_src(x0 W, x1 M, x2 K, x3 wtype): after W was copied, drop the file-mapping
// pages that lie wholly inside W's M rows (madvise MADV_DONTNEED on the
// page-aligned interior), so the original and the copy are not both
// resident. Pages shared with anything else (norm weights next to the
// matrix, a neighbouring matrix) are kept. The mapping is private and never
// written: a later read would fault the same file bytes back in. The page
// size is not known here: 4 KiB alignment first, then 16 and 64 KiB while
// madvise says EINVAL. Nothing happens after q8_set_keep_source(1).
// Clobbers x0-x5, x8-x12.
// ----------------------------------------------------------------------------
        .type q8_release_src, %function
q8_release_src:
        adrp    x9, q8_keep_src
        ldr     x9, [x9, :lo12:q8_keep_src]
        cbnz    x9, 9f
        mov     x5, x0                          // start
        mov     x11, x1
        mov     x12, x30
        mov     x0, x2
        mov     x1, x3
        bl      q8_row_stride
        mov     x30, x12
        mul     x10, x0, x11
        add     x4, x5, x10                     // end of the matrix
        mov     x3, #4096                       // page size guess
1:
        sub     x9, x3, #1
        add     x0, x5, x9
        bic     x0, x0, x9                      // first whole page
        bic     x1, x4, x9                      // end of the last whole page
        subs    x1, x1, x0
        b.ls    9f
        mov     x2, #Q8_MADV_DONTNEED
        mov     x8, #Q8_SYS_MADVISE
        svc     #0
        cmn     x0, #Q8_EINVAL
        b.ne    9f
        cmp     x3, #65536
        b.hs    9f
        lsl     x3, x3, #2
        b       1b
9:
        ret
        .size q8_release_src, . - q8_release_src

// void q8_set_keep_source(x0 keep): keep != 0 -> q8_prepare_model leaves the
// copied matrices' file pages alone (test hook --keep-mapped-weights). Leaf.
        .type q8_set_keep_source, %function
q8_set_keep_source:
        adrp    x9, q8_keep_src
        str     x0, [x9, :lo12:q8_keep_src]
        ret
        .size q8_set_keep_source, . - q8_set_keep_source

// ----------------------------------------------------------------------------
// void q8_prepare_model(x0 ctx): q8_register every matrix the transformer
// passes to tp_matmul_q8_0 (the layer table of model_init): per layer the
// fused projection (attention: Q/K/V and the output gate rows; DeltaNet:
// qkv and z), the output projection, fused gate/up, down_proj; then the tied
// embedding (LM head; dequant_row_q8_0 keeps reading the file mapping).
// Every layer matrix that got a copy has its file pages released right away
// (q8_release_src), so peak RSS is about one copy of the weights; the
// embedding's are kept (token lookups read them).
// ----------------------------------------------------------------------------
// x3 = weight type of projection group bit (a Q4C_* bit; 0 = the tied
// embedding). x19 = ctx, w28 = CTX_Q4_LAYERS.
.macro  QTYPE3 bit
        .if     \bit
        ldr     w3, [x19, #CTX_Q4_TYPE]
        tst     w28, #\bit
        csel    w3, w3, wzr, ne
        .else
        ldr     w3, [x19, #CTX_Q4_EMBED]
        .endif
.endm

// q8_register the matrix if a copy is wanted for its weight type (the NUMA
// copy, or a kernel with a repack function); x0 = the copy or 0.
.macro  QREG wreg, mreg, kreg, bit
        QTYPE3  \bit
        mov     x0, #0
        .if     Q8_RTSEL
        adrp    x9, q8_numa_on
        ldr     x9, [x9, :lo12:q8_numa_on]
        cbnz    x9, .Lqg\@
        adrp    x9, q8_rp_fn
        add     x9, x9, :lo12:q8_rp_fn
        ldr     x9, [x9, x3, lsl #3]
        cbz     x9, .Lqs\@
        .else
        cbnz    x3, .Lqs\@                      // tunable repack build: Q8_0 only
        .endif
.Lqg\@:
        mov     x0, \wreg
        mov     x1, \mreg
        mov     x2, \kreg
        bl      q8_register
.Lqs\@:
.endm

// QREG, then release W's file pages if the copy was made
.macro  QREGR wreg, mreg, kreg, bit
        QREG    \wreg, \mreg, \kreg, \bit
        cbz     x0, .Lqr\@
        QTYPE3  \bit
        mov     x0, \wreg
        mov     x1, \mreg
        mov     x2, \kreg
        bl      q8_release_src
.Lqr\@:
.endm

        .type q8_prepare_model, %function
q8_prepare_model:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x19, x0
        .if     Q8_RTSEL
        adrp    x9, q8_numa_on                  // NUMA: copies under an interleave
        ldr     x0, [x9, :lo12:q8_numa_on]      // policy, for every kernel
        cbz     x0, 4f
        bl      q8_mempolicy
        b       5f
4:
        adrp    x9, q8_rp_fn                    // otherwise copies only for the
        add     x9, x9, :lo12:q8_rp_fn          // interleaved kernels
        ldp     x10, x11, [x9]
        ldr     x9, [x9, #16]
        orr     x10, x10, x11
        orr     x10, x10, x9
        cbz     x10, 3f
5:
        .endif
        mov     x20, #0                         // layer
        ldr     x21, [x19, #CTX_DIM]
        ldr     x22, [x19, #CTX_LAYER_TAB]      // entry (transformer.s model_layer_table)
        ldr     x24, [x19, #CTX_HIDDEN_DIM]
        ldr     w28, [x19, #CTX_Q4_LAYERS]
1:
        ldr     x9, [x19, #CTX_N_LAYERS]
        cmp     x20, x9
        b.hs    2f
        ldr     x23, [x22, #LT_SLOT + 2*8]      // W_proj: [q | k | v | gate] or [qkv | z]
        ldr     x26, [x22, #LT_PROJ_M]
        QREGR   x23, x26, x21, Q4C_QKV
        ldr     x23, [x22, #LT_SLOT + 3*8]      // W_out [dim, q_dim or DeltaNet value width]
        ldr     x26, [x22, #LT_OUT_K]
        QREGR   x23, x21, x26, Q4C_O
        ldr     x23, [x22, #LT_SLOT + 4*8]      // gate_proj rows, then up_proj rows
        lsl     x26, x24, #1
        QREGR   x23, x26, x21, Q4C_GU
        ldr     x23, [x22, #LT_SLOT + 5*8]      // down_proj [dim, hidden]
        QREGR   x23, x21, x24, Q4C_DOWN
        add     x22, x22, #LT_STRIDE
        add     x20, x20, #1
        b       1b
2:
        ldr     x23, [x19, #CTX_EMB_PTR]
        ldr     x26, [x19, #CTX_VOCAB_SIZE]
        QREG    x23, x26, x21, 0
        .if     Q8_RTSEL
        mov     x0, #0                          // back to the default policy
        adrp    x9, q8_numa_on
        ldr     x9, [x9, :lo12:q8_numa_on]
        cbz     x9, 3f
        bl      q8_mempolicy
        .endif
3:
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret
        .size q8_prepare_model, . - q8_prepare_model

        .if     Q8_REPACK_TEST || Q8_RTSEL
// ----------------------------------------------------------------------------
// q8i_scratch (test builds, and kernel-test drivers of the Q8_RTSEL build after
// q8_kernel_test; single-threaded drivers only): matmul on an
// unregistered W by repacking rows [r0, r1) into a temporary interleaved
// buffer (other rows of the touched groups zero), then the interleaved kernel
// of the current weight type (q8_wtype) on it.
// Same arguments as matmul_q8_0_range, r0 < r1.
// ----------------------------------------------------------------------------
        .type q8i_scratch, %function
q8i_scratch:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x19, x0                         // W
        mov     x20, x2                         // out
        mov     x21, x3                         // K
        mov     x22, x4                         // r0
        mov     x23, x5                         // r1
        mov     x27, #0                         // weight type
        .if     Q8_RTSEL
        adrp    x9, q8_wtype
        ldr     w27, [x9, :lo12:q8_wtype]
        .endif
        mov     x0, x21
        mov     x1, x27
        bl      q8_group_stride
        mov     x24, x0                         // group stride
        lsr     x25, x22, #2                    // g0
        add     x9, x23, #3
        lsr     x9, x9, #2
        sub     x9, x9, x25
        mul     x26, x9, x24                    // size
        mov     x0, x26
        bl      sys_mmap_anon
        tbnz    x0, #63, 9f
        mov     x4, x0
        str     x0, [sp, #-16]!
        mov     x0, x19
        mov     x1, x22
        mov     x2, x23
        mov     x3, x21
        mov     x5, x25
        .if     Q8_RTSEL
        adrp    x9, q8_rp_fn
        add     x9, x9, :lo12:q8_rp_fn
        ldr     x9, [x9, x27, lsl #3]
        blr     x9
        .else
        bl      q8_repack_rows_t
        .endif
        ldr     x0, [sp]
        msub    x0, x25, x24, x0                // base of group 0
        mov     x2, x20
        mov     x3, x21
        mov     x4, x22
        mov     x5, x23
        .if     Q8_RTSEL
        adrp    x9, q8_hit_fn
        add     x9, x9, :lo12:q8_hit_fn
        ldr     x9, [x9, x27, lsl #3]
        blr     x9
        .else
        bl      q8i_range_t
        .endif
        ldr     x0, [sp], #16
        mov     x1, x26
        bl      sys_munmap
9:
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret
        .size q8i_scratch, . - q8i_scratch
        .endif

        .bss
        .balign 16
q8_tab_n:
        .skip   8
q8_keep_src:
        .skip   8
q8_tab:
        .skip   (Q8_TAB_MAX * 16)
        .balign 64
q8_row_tmp:                                     // one row in the file layout (q8_emb_row)
        .skip   (MODEL_MAX_K + MODEL_MAX_K / 8 + 64)
        .text
