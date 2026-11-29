// ============================================================================
// transformer.s -- AArch64 port of shared/transformer.asm (FAST_Q8=1 path).
// Full Qwen3 transformer forward pass and .asmbin model loader.
//
//   - Q8_0 tied embeddings + LM head
//   - per layer: RMSNorm -> fused Q/K/V matmul -> per-head QK-Norm ->
//     split-half NeoX RoPE -> head-major KV-cache -> GQA attention ->
//     O-proj + residual -> RMSNorm -> fused gate/up -> SwiGLU -> down + residual
//   - final RMSNorm -> tied LM head logits
//
// Exports (AAPCS64, same names as x86):
//   g_ctx                (CTX_SIZE bytes, .bss, layout in constants.inc)
//   model_init           (x0 path, x1 max_seq_override) -> x0 = 0 / -1 / -2 / -3 / -4
//   model_free           ()
//   transformer_forward  (x0 token_id, x1 pos, x2 compute_logits)
//   gqa_attn_range       (x0 layer_kv_base, x1 pos,
//                         x2 (gqa_ratio << 32) | att_scale_bits, x3 h0, x4 h1)
//                        Thread-safe: reads g_ctx / buf_q / KV cache, writes only
//                        the per-head slices of buf_att_scr and buf_att_out.
// Never touches x18; sp stays 16-byte aligned.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "constants.inc"

        .text
        .global g_ctx
        .global g_model_err
        .global model_init
        .global model_free
        .global transformer_forward
        .global gqa_attn_range

.macro  ADDR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm

// align reg up to 64 bytes
.macro  ALIGN64 reg
        add     \reg, \reg, #63
        and     \reg, \reg, #~63
.endm

// ----------------------------------------------------------------------------
// int64 model_init(const char *path, uint64 max_seq_override)
// Returns 0 on success, negative error code on failure (same codes as x86).
// Frame: x29/x30, x19..x28 saved at [sp, 0..96), struct stat at [sp, 96).
// x19 = g_ctx, x20 = max_seq_override, x21 = fd, x22 = file size,
// x23 = mmap base, x24 = running arena offset.
// ----------------------------------------------------------------------------
        .equ    MI_STAT, 96
        .equ    MI_FRAME, 96 + STAT_SIZE

.macro  ALLOC_BUF off, sizereg
        ALIGN64 x24
        str     x24, [x19, #\off]
        add     x24, x24, \sizereg
.endm

        .type model_init, %function
model_init:
        stp     x29, x30, [sp, #-MI_FRAME]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]

        ADDR    x19, g_ctx
        mov     x20, x1                         // max_seq_override

        // Open .asmbin read-only
        bl      sys_openat_ro
        tbnz    x0, #63, .Lmi_err
        mov     x21, x0                         // fd

        // fstat to get file size
        add     x1, sp, #MI_STAT
        bl      sys_fstat
        tbnz    x0, #63, .Lmi_err_close
        ldr     x22, [sp, #MI_STAT + STAT_ST_SIZE]

        // mmap entire .asmbin read-only
        mov     x0, x22
        mov     x1, x21
        bl      sys_mmap_file
        mov     x23, x0                         // mmap_base

        // Close fd (mmap keeps mapping alive)
        mov     x0, x21
        bl      sys_close

        tbnz    x23, #63, .Lmi_err_mmap

        // Verify header magic and version (v1 fp32 scales or v2 fp16 scales)
        ldr     w9, [x23, #HDR_MAGIC]
        movz    w10, #(ASMBIN_MAGIC & 0xFFFF)
        movk    w10, #(ASMBIN_MAGIC >> 16), lsl #16
        cmp     w9, w10
        b.ne    .Lmi_err_bad_hdr
        ldr     w9, [x23, #HDR_VERSION]
        cmp     w9, #ASMBIN_VERSION
        b.eq    1f
        cmp     w9, #ASMBIN_VERSION_V2
        b.ne    .Lmi_err_bad_hdr
1:
        // Shape / layout checks (same order and messages as shared/transformer.asm)
        mov     x0, x23
        mov     x1, x22
        bl      model_check
        cbnz    x0, .Lmi_err_shape
        ldr     w9, [x23, #HDR_VERSION]
        ldr     w10, [x23, #HDR_FLAGS]
        tst     w10, #HDR_FLAG_FP16_SCALES
        cset    w0, ne
        cmp     w9, #ASMBIN_VERSION_V2
        b.lo    2f
        mov     w0, #1
2:
        str     w0, [x19, #CTX_FP16_SCALES]
        add     w10, w0, #3                     // 3 for fp32 (K>>3), 4 for fp16 (K>>4)
        str     w10, [x19, #CTX_SCALE_SHIFT]
        bl      matmul_set_fp16

        str     x23, [x19, #CTX_MMAP_BASE]
        str     x22, [x19, #CTX_MMAP_SIZE]

        // Load scalar dimensions from header (u32 -> u64)
        ldr     w9, [x23, #HDR_DIM]
        str     x9, [x19, #CTX_DIM]
        ldr     w9, [x23, #HDR_HIDDEN_DIM]
        str     x9, [x19, #CTX_HIDDEN_DIM]
        ldr     w9, [x23, #HDR_N_LAYERS]
        str     x9, [x19, #CTX_N_LAYERS]
        ldr     w9, [x23, #HDR_N_HEADS]
        str     x9, [x19, #CTX_N_HEADS]
        ldr     w10, [x23, #HDR_N_KV_HEADS]
        str     x10, [x19, #CTX_N_KV_HEADS]
        ldr     w11, [x23, #HDR_HEAD_DIM]
        str     x11, [x19, #CTX_HEAD_DIM]

        // q_dim = n_heads * head_dim; kv_dim = n_kv_heads * head_dim
        mul     x12, x9, x11
        str     x12, [x19, #CTX_Q_DIM]
        mul     x12, x10, x11
        str     x12, [x19, #CTX_KV_DIM]

        ldr     w9, [x23, #HDR_VOCAB_SIZE]
        str     x9, [x19, #CTX_VOCAB_SIZE]
        ldr     w9, [x23, #HDR_MAX_SEQ_LEN]
        cbz     x20, 3f
        cmp     x20, x9
        b.hi    3f
        mov     x9, x20
3:
        str     x9, [x19, #CTX_MAX_SEQ]

        ldr     x9, [x23, #HDR_LAYER_STRIDE]
        str     x9, [x19, #CTX_LAYER_STRIDE]
        ldr     w9, [x23, #HDR_HT_MASK]
        str     x9, [x19, #CTX_HT_MASK]
        ldr     w9, [x23, #HDR_EOS_1]
        str     x9, [x19, #CTX_EOS_1]
        ldr     w9, [x23, #HDR_EOS_2]
        str     x9, [x19, #CTX_EOS_2]
        ldr     w9, [x23, #HDR_RMS_EPS]
        str     w9, [x19, #CTX_RMS_EPS]
        ldr     w9, [x23, #HDR_ROPE_THETA]
        str     w9, [x19, #CTX_ROPE_THETA]

        // Resolve pointers into mmap'd .asmbin
        ldr     x9, [x23, #HDR_OFF_TOKENIZER]
        add     x9, x9, x23                     // tok_base
        ldr     x10, [x9, #TOKH_OFF_B2T]
        add     x10, x10, x9
        str     x10, [x19, #CTX_B2T_PTR]
        ldr     x10, [x9, #TOKH_OFF_OFFSETS]
        add     x10, x10, x9
        str     x10, [x19, #CTX_TOK_OFFS_PTR]
        ldr     x10, [x9, #TOKH_OFF_BYTES]
        add     x10, x10, x9
        str     x10, [x19, #CTX_TOK_BYTES_PTR]
        ldr     x10, [x9, #TOKH_OFF_HT]
        add     x10, x10, x9
        str     x10, [x19, #CTX_HT_PTR]

        ldr     x9, [x23, #HDR_OFF_EMBED]
        add     x9, x9, x23
        str     x9, [x19, #CTX_EMB_PTR]
        ldr     x9, [x23, #HDR_OFF_LAYERS]
        add     x9, x9, x23
        str     x9, [x19, #CTX_LAYERS_PTR]
        ldr     x9, [x23, #HDR_OFF_FINAL_NORM]
        add     x9, x9, x23
        str     x9, [x19, #CTX_FINAL_NORM_PTR]

        // Arena layout: exact 64-byte aligned relative offsets, relocated below
        mov     x24, #0

        ldr     x9, [x19, #CTX_DIM]
        lsl     x9, x9, #2                      // dim * 4
        ALLOC_BUF CTX_BUF_X, x9
        ALLOC_BUF CTX_BUF_XB, x9

        // buf_q, buf_k, buf_v contiguous (fused Q+K+V matmul)
        ldr     x9, [x19, #CTX_Q_DIM]
        lsl     x9, x9, #2
        ALLOC_BUF CTX_BUF_Q, x9
        ldr     x10, [x19, #CTX_KV_DIM]
        lsl     x10, x10, #2
        ALLOC_BUF CTX_BUF_K, x10
        ALLOC_BUF CTX_BUF_V, x10
        ALLOC_BUF CTX_BUF_ATT_OUT, x9

        ldr     x9, [x19, #CTX_N_HEADS]
        ldr     x10, [x19, #CTX_MAX_SEQ]
        mul     x9, x9, x10
        lsl     x9, x9, #2                      // n_heads * max_seq * 4
        ALLOC_BUF CTX_BUF_ATT_SCR, x9

        // buf_gate and buf_up contiguous (fused gate+up matmul)
        ldr     x9, [x19, #CTX_HIDDEN_DIM]
        lsl     x9, x9, #2
        ALLOC_BUF CTX_BUF_GATE, x9
        ALLOC_BUF CTX_BUF_UP, x9

        ldr     x9, [x19, #CTX_VOCAB_SIZE]
        lsl     x9, x9, #2
        ALLOC_BUF CTX_BUF_LOGITS, x9
        ALLOC_BUF CTX_BUF_PROBS, x9

        // Activation Q8_0 buffers (max K = max(hidden_dim, q_dim))
        ldr     x9, [x19, #CTX_HIDDEN_DIM]
        ldr     x10, [x19, #CTX_Q_DIM]
        cmp     x9, x10
        csel    x9, x9, x10, hs
        ALLOC_BUF CTX_BUF_XQ, x9
        lsr     x9, x9, #3
        ALLOC_BUF CTX_BUF_XS, x9

        // RoPE: inv_freq (head_dim/2 * 8), cos and sin (head_dim/2 * 4 each)
        ldr     x9, [x19, #CTX_HEAD_DIM]
        lsl     x9, x9, #2
        ALLOC_BUF CTX_BUF_INV_FREQ, x9
        lsr     x9, x9, #1
        ALLOC_BUF CTX_BUF_COS, x9
        ALLOC_BUF CTX_BUF_SIN, x9

        // Prompt & gen token buffers
        mov     x9, #(MAX_PROMPT_TOKENS * 4)
        ALLOC_BUF CTX_BUF_PROMPT, x9
        mov     x9, #(MAX_GEN_TOKENS * 4)
        ALLOC_BUF CTX_BUF_GEN, x9

        // KV-cache: n_layers * max_seq * kv_dim * 4 bytes each
        ldr     x9, [x19, #CTX_N_LAYERS]
        ldr     x10, [x19, #CTX_MAX_SEQ]
        mul     x9, x9, x10
        ldr     x10, [x19, #CTX_KV_DIM]
        mul     x9, x9, x10
        lsl     x9, x9, #2
        ALLOC_BUF CTX_BUF_K_CACHE, x9
        ALLOC_BUF CTX_BUF_V_CACHE, x9

        ALIGN64 x24
        str     x24, [x19, #CTX_ARENA_SIZE]

        // Allocate arena via anonymous mmap
        mov     x0, x24
        bl      sys_mmap_anon
        tbnz    x0, #63, .Lmi_err_arena
        str     x0, [x19, #CTX_ARENA_BASE]

        // Relocate all 20 CTX_BUF_* offsets -> absolute pointers
        add     x9, x19, #CTX_BUF_X
        mov     w10, #20
4:
        ldr     x11, [x9]
        add     x11, x11, x0
        str     x11, [x9], #8
        subs    w10, w10, #1
        b.ne    4b

        // Precompute exact FP64 RoPE inverse frequencies
        ldr     x0, [x19, #CTX_BUF_INV_FREQ]
        ldr     x1, [x19, #CTX_HEAD_DIM]
        ldr     s0, [x19, #CTX_ROPE_THETA]
        bl      init_rope_freqs

        // fast tunable repack build: interleaved copies of the matmul weights
        // (a no-op stub in every other build; see matmul.s / q8il.inc)
        mov     x0, x19
        bl      q8_prepare_model

        mov     x0, #0                          // success
        b       .Lmi_ret

.Lmi_err_arena:
        mov     x0, x23
        mov     x1, x22
        bl      sys_munmap
        mov     x0, #-4
        b       .Lmi_ret
.Lmi_err_shape:
        adrp    x9, g_model_err
        str     x0, [x9, :lo12:g_model_err]
        mov     x0, x23
        mov     x1, x22
        bl      sys_munmap
        mov     x0, #-5
        b       .Lmi_ret
.Lmi_err_bad_hdr:
        mov     x0, x23
        mov     x1, x22
        bl      sys_munmap
        mov     x0, #-3
        b       .Lmi_ret
.Lmi_err_mmap:
        mov     x0, #-2
        b       .Lmi_ret
.Lmi_err_close:
        mov     x0, x21
        bl      sys_close
.Lmi_err:
        mov     x0, #-1
.Lmi_ret:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #MI_FRAME
        ret
        .size model_init, . - model_init

// ----------------------------------------------------------------------------
// const char *model_check(x0 base, x1 size): 0 if the header's shape is
// supported and every tensor lies inside the file, else a NUL-terminated
// "error: ...\n" line (model_init returns -5, main prints it). Same checks,
// order and text as shared/transformer.asm model_check. 64-bit arithmetic.
// Leaf; clobbers x0-x17.
// ----------------------------------------------------------------------------
.macro  MC_FAIL cond, msg
        adr     x0, \msg
        b.\cond .Lmc_ret
.endm

// fail unless off <= size && len <= size - off (x14 = size)
.macro  MC_IN_FILE off, len
        cmp     \off, x14
        b.hi    .Lmc_range
        sub     x17, x14, \off
        cmp     \len, x17
        b.hi    .Lmc_range
.endm

        .type model_check, %function
model_check:
        mov     x15, x0                         // base
        mov     x14, x1                         // file size
        ldr     x9, [x15, #HDR_FILE_SIZE]
        cmp     x9, x14
        MC_FAIL hi, me_trunc
        ldr     w16, [x15, #HDR_FLAGS]
        tst     w16, #HDR_FLAG_TIED_EMB
        MC_FAIL eq, me_untied
        tst     w16, #HDR_FLAG_QK_NORM
        MC_FAIL eq, me_qknorm
        ldr     w9, [x15, #HDR_HT_MASK]
        movz    w10, #(MODEL_HT_MASK & 0xFFFF)
        movk    w10, #(MODEL_HT_MASK >> 16), lsl #16
        cmp     w9, w10
        MC_FAIL ne, me_ht
        // dim, hidden_dim, n_layers, n_heads, n_kv_heads, head_dim, vocab, max_seq
        add     x10, x15, #HDR_DIM
        mov     x11, #8
1:
        ldr     w9, [x10], #4
        cmp     w9, #0
        MC_FAIL eq, me_zero
        subs    x11, x11, #1
        b.ne    1b

        ldr     w9, [x15, #HDR_DIM]
        ldr     w10, [x15, #HDR_HIDDEN_DIM]
        ldr     w11, [x15, #HDR_HEAD_DIM]
        ldr     w12, [x15, #HDR_N_LAYERS]
        cmp     x12, #MODEL_MAX_LAYERS
        MC_FAIL hi, me_layers
        orr     w13, w9, w10
        tst     w13, #31
        MC_FAIL ne, me_mul32
        tst     w11, #31
        MC_FAIL ne, me_hd
        ldr     w13, [x15, #HDR_N_HEADS]
        ldr     w16, [x15, #HDR_N_KV_HEADS]
        udiv    w17, w13, w16
        msub    w17, w17, w16, w13
        cmp     w17, #0
        MC_FAIL ne, me_gqa
        mul     x13, x13, x11                   // q_dim (64-bit)
        mul     x16, x16, x11                   // kv_dim
        mov     x17, #MODEL_MAX_K
        cmp     x9, x17
        MC_FAIL hi, me_maxk
        cmp     x10, x17
        MC_FAIL hi, me_maxk
        cmp     x13, x17
        MC_FAIL hi, me_maxk
        ldr     w17, [x15, #HDR_VOCAB_SIZE]
        movz    w8, #(TOK_THINK_END & 0xFFFF)
        movk    w8, #(TOK_THINK_END >> 16), lsl #16
        cmp     w17, w8
        MC_FAIL ls, me_vocab
        ldr     w8, [x15, #HDR_EOS_1]
        cmp     w8, w17
        MC_FAIL hs, me_vocab
        ldr     w8, [x15, #HDR_EOS_2]
        cmp     w8, w17
        MC_FAIL hs, me_vocab

        // scale shift: v2 or the fp16 flag -> 4, else 3 (as model_init)
        ldr     w8, [x15, #HDR_VERSION]
        ldr     w7, [x15, #HDR_FLAGS]
        mov     x6, #3
        cmp     w8, #ASMBIN_VERSION_V2
        b.eq    2f
        tst     w7, #HDR_FLAG_FP16_SCALES
        b.eq    3f
2:
        mov     x6, #4
3:
        // one layer, same pointer walk as transformer_forward
        lsr     x8, x9, x6
        add     x8, x8, x9                      // x8 = row_stride(dim)
        add     x0, x9, x11
        lsl     x0, x0, #3                      // 4 norms: (2*dim + 2*head_dim) * 4
        ALIGN64 x0
        madd    x0, x13, x8, x0                 // q_proj
        ALIGN64 x0
        mul     x7, x16, x8
        add     x0, x0, x7                      // k_proj
        ALIGN64 x0
        add     x0, x0, x7                      // v_proj
        ALIGN64 x0
        lsr     x7, x13, x6
        add     x7, x7, x13
        madd    x0, x7, x9, x0                  // o_proj [dim, q_dim]
        ALIGN64 x0
        mul     x7, x10, x8
        add     x0, x0, x7                      // gate_proj
        ALIGN64 x0
        add     x0, x0, x7                      // up_proj
        ALIGN64 x0
        lsr     x7, x10, x6
        add     x7, x7, x10
        madd    x0, x7, x9, x0                  // down_proj [dim, hidden_dim]
        ldr     x1, [x15, #HDR_LAYER_STRIDE]
        cmp     x0, x1
        MC_FAIL hi, me_stride

        // every section inside the file
        cmp     x1, x14
        b.hi    .Lmc_range
        mul     x1, x1, x12                     // n_layers * layer_stride (<= 255 * size)
        ldr     x0, [x15, #HDR_OFF_LAYERS]
        MC_IN_FILE x0, x1
        ldr     w1, [x15, #HDR_VOCAB_SIZE]
        mul     x1, x1, x8                      // vocab * row_stride(dim)
        ldr     x0, [x15, #HDR_OFF_EMBED]
        MC_IN_FILE x0, x1
        lsl     x1, x9, #2
        ldr     x0, [x15, #HDR_OFF_FINAL_NORM]
        MC_IN_FILE x0, x1
        mov     x1, #TOK_HEADER_BYTES
        ldr     x0, [x15, #HDR_OFF_TOKENIZER]
        MC_IN_FILE x0, x1
        mov     x0, #0
        ret
.Lmc_range:
        adr     x0, me_range
.Lmc_ret:
        ret
        .size model_check, . - model_check

// model_check messages (byte-identical in shared/transformer.asm)
me_trunc:  .asciz "error: model file is shorter than its header says (truncated or incomplete copy)\n"
me_untied: .asciz "error: model has an untied lm_head (tie_word_embeddings false), which is not supported\n"
me_qknorm: .asciz "error: model header lacks the QK-norm flag: not a Qwen3 .asmbin\n"
me_ht:     .asciz "error: tokenizer merge table is not 2^19 slots\n"
me_zero:   .asciz "error: model header has a zero dimension\n"
me_layers: .asciz "error: model has more than 255 layers\n"
me_mul32:  .asciz "error: dim and hidden_dim must be multiples of 32\n"
me_hd:     .asciz "error: head_dim must be a multiple of 32\n"
me_gqa:    .asciz "error: n_heads must be a multiple of n_kv_heads\n"
me_maxk:   .asciz "error: dim, hidden_dim and n_heads*head_dim must be at most 16384\n"
me_vocab:  .asciz "error: vocab_size is too small for the Qwen3 special tokens\n"
me_stride: .asciz "error: layer_stride is smaller than one layer's tensors\n"
me_range:  .asciz "error: a tensor in the model header lies outside the file\n"
        .balign 4

// ----------------------------------------------------------------------------
// void model_free(void)            Unmaps arena and .asmbin file.
// ----------------------------------------------------------------------------
        .type model_free, %function
model_free:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        ADDR    x19, g_ctx
        ldr     x0, [x19, #CTX_ARENA_BASE]
        cbz     x0, 1f
        ldr     x1, [x19, #CTX_ARENA_SIZE]
        bl      sys_munmap
1:
        ldr     x0, [x19, #CTX_MMAP_BASE]
        cbz     x0, 2f
        ldr     x1, [x19, #CTX_MMAP_SIZE]
        bl      sys_munmap
2:
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size model_free, . - model_free

// ----------------------------------------------------------------------------
// void transformer_forward(uint32 token_id, uint64 pos, int compute_logits)
// x0 = token_id (used as a full 64-bit index, as x86 `imul rdi, rdx`),
// x1 = pos, x2 = compute_logits (0 during non-final prefill)
// ----------------------------------------------------------------------------
        .equ    TF_POS,    96           // pos
        .equ    TF_CL,     104          // compute_logits
        .equ    TF_L,      112          // layer index l
        .equ    TF_INN,    120          // p_in_norm
        .equ    TF_QN,     128          // p_q_norm
        .equ    TF_KN,     136          // p_k_norm
        .equ    TF_PN,     144          // p_post_norm
        .equ    TF_QP,     152          // p_q_proj
        .equ    TF_KP,     160          // p_k_proj
        .equ    TF_VP,     168          // p_v_proj
        .equ    TF_OP,     176          // p_o_proj
        .equ    TF_GP,     184          // p_gate_proj
        .equ    TF_UP,     192          // p_up_proj
        .equ    TF_DP,     200          // p_down_proj
        .equ    TF_SCALE,  208          // att_scale (f32)
        .equ    TF_GQA,    212          // gqa_ratio (u32)
        .equ    TF_KVB,    216          // layer_kv_base_bytes
        .equ    TF_FRAME,  224

        .type transformer_forward, %function
transformer_forward:
        stp     x29, x30, [sp, #-TF_FRAME]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]

        str     x1, [sp, #TF_POS]
        str     x2, [sp, #TF_CL]
        mov     x20, x0                         // token_id
        ADDR    x19, g_ctx

        // att_scale = 1.0f / sqrtf((float)head_dim); gqa_ratio = n_heads / n_kv_heads
        ldr     x9, [x19, #CTX_HEAD_DIM]
        scvtf   s0, x9
        fsqrt   s0, s0
        fmov    s1, #1.0
        fdiv    s1, s1, s0
        str     s1, [sp, #TF_SCALE]

        ldr     x9, [x19, #CTX_N_HEADS]
        ldr     x10, [x19, #CTX_N_KV_HEADS]
        udiv    x9, x9, x10
        str     w9, [sp, #TF_GQA]

        // 1. Embedding lookup: dequantize row token_id of embed_tokens into buf_x
        ldr     x9, [x19, #CTX_DIM]
        ldr     w10, [x19, #CTX_SCALE_SHIFT]
        lsr     x11, x9, x10
        add     x11, x11, x9                    // emb_row_stride = dim + (dim >> shift)
        ldr     x12, [x19, #CTX_EMB_PTR]
        madd    x0, x20, x11, x12
        ldr     x1, [x19, #CTX_BUF_X]
        mov     x2, x9
        bl      dequant_row_q8_0

        // 2. RoPE cos/sin tables once for this position
        ldr     x0, [x19, #CTX_BUF_COS]
        ldr     x1, [x19, #CTX_BUF_SIN]
        ldr     x2, [x19, #CTX_BUF_INV_FREQ]
        ldr     x3, [x19, #CTX_HEAD_DIM]
        lsr     x3, x3, #1                      // half_dim
        ldr     x4, [sp, #TF_POS]
        bl      compute_rope_cs

        // 3. Layer loop
        str     xzr, [sp, #TF_L]
.Ltf_layer:
        ldr     x9, [sp, #TF_L]
        ldr     x10, [x19, #CTX_N_LAYERS]
        cmp     x9, x10
        b.hs    .Ltf_layers_done

        // 11 tensor pointers for layer l (export_weights.py layout)
        ldr     x10, [x19, #CTX_LAYER_STRIDE]
        ldr     x11, [x19, #CTX_LAYERS_PTR]
        madd    x9, x9, x10, x11
        str     x9, [sp, #TF_INN]
        ldr     x10, [x19, #CTX_DIM]
        add     x9, x9, x10, lsl #2
        str     x9, [sp, #TF_QN]
        ldr     x10, [x19, #CTX_HEAD_DIM]
        lsl     x10, x10, #2
        add     x9, x9, x10
        str     x9, [sp, #TF_KN]
        add     x9, x9, x10
        str     x9, [sp, #TF_PN]
        ldr     x10, [x19, #CTX_DIM]
        add     x9, x9, x10, lsl #2

        // row_stride(K) = K + (K >> scale_shift)
        ldr     w11, [x19, #CTX_SCALE_SHIFT]
        ldr     x12, [x19, #CTX_DIM]
        lsr     x13, x12, x11
        add     x12, x12, x13                   // x12 = dim_stride

        ALIGN64 x9
        str     x9, [sp, #TF_QP]                // q_proj [q_dim, dim]
        ldr     x10, [x19, #CTX_Q_DIM]
        madd    x9, x10, x12, x9

        ALIGN64 x9
        str     x9, [sp, #TF_KP]                // k_proj [kv_dim, dim]
        ldr     x10, [x19, #CTX_KV_DIM]
        mul     x10, x10, x12
        add     x9, x9, x10

        ALIGN64 x9
        str     x9, [sp, #TF_VP]                // v_proj [kv_dim, dim]
        add     x9, x9, x10

        ALIGN64 x9
        str     x9, [sp, #TF_OP]                // o_proj [dim, q_dim]
        ldr     x13, [x19, #CTX_Q_DIM]
        lsr     x14, x13, x11
        add     x13, x13, x14                   // q_dim_stride
        ldr     x14, [x19, #CTX_DIM]
        madd    x9, x13, x14, x9

        ALIGN64 x9
        str     x9, [sp, #TF_GP]                // gate_proj [hidden_dim, dim]
        ldr     x10, [x19, #CTX_HIDDEN_DIM]
        mul     x10, x10, x12
        add     x9, x9, x10

        ALIGN64 x9
        str     x9, [sp, #TF_UP]                // up_proj [hidden_dim, dim]
        add     x9, x9, x10

        ALIGN64 x9
        str     x9, [sp, #TF_DP]                // down_proj [dim, hidden_dim]

        // 3a. Input RMSNorm: buf_xb = rmsnorm(buf_x, in_norm)
        ldr     x0, [x19, #CTX_BUF_XB]
        ldr     x1, [x19, #CTX_BUF_X]
        ldr     x2, [sp, #TF_INN]
        ldr     x3, [x19, #CTX_DIM]
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2

        // 3b. Fused Q + K + V projection
        ldr     x0, [sp, #TF_QP]
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_BUF_Q]
        ldr     x3, [x19, #CTX_Q_DIM]
        ldr     x9, [x19, #CTX_KV_DIM]
        add     x3, x3, x9
        add     x3, x3, x9                      // M = q_dim + 2*kv_dim
        ldr     x4, [x19, #CTX_DIM]             // K = dim
        bl      tp_matmul_q8_0

        // 3c. QK-Norm (RMSNorm per head over head_dim, in place).
        // do-while like x86 (dec / jnz).
        ldr     x21, [x19, #CTX_BUF_Q]
        ldr     x22, [x19, #CTX_N_HEADS]
        ldr     x23, [x19, #CTX_HEAD_DIM]
        lsl     x23, x23, #2                    // head_bytes
1:
        mov     x0, x21
        mov     x1, x21
        ldr     x2, [sp, #TF_QN]
        ldr     x3, [x19, #CTX_HEAD_DIM]
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        add     x21, x21, x23
        subs    x22, x22, #1
        b.ne    1b

        ldr     x21, [x19, #CTX_BUF_K]
        ldr     x22, [x19, #CTX_N_KV_HEADS]
2:
        mov     x0, x21
        mov     x1, x21
        ldr     x2, [sp, #TF_KN]
        ldr     x3, [x19, #CTX_HEAD_DIM]
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2
        add     x21, x21, x23
        subs    x22, x22, #1
        b.ne    2b

        // 3d. Split-half RoPE on Q and K
        ldr     x0, [x19, #CTX_BUF_Q]
        ldr     x1, [x19, #CTX_BUF_COS]
        ldr     x2, [x19, #CTX_BUF_SIN]
        ldr     x3, [x19, #CTX_N_HEADS]
        ldr     x4, [x19, #CTX_HEAD_DIM]
        bl      rope_apply_avx2

        ldr     x0, [x19, #CTX_BUF_K]
        ldr     x1, [x19, #CTX_BUF_COS]
        ldr     x2, [x19, #CTX_BUF_SIN]
        ldr     x3, [x19, #CTX_N_KV_HEADS]
        ldr     x4, [x19, #CTX_HEAD_DIM]
        bl      rope_apply_avx2

        // 3e. Store K, V at head-major cache[l, kv_h, pos, head_dim]
        ldr     x9, [sp, #TF_L]
        ldr     x10, [x19, #CTX_MAX_SEQ]
        mul     x9, x9, x10
        ldr     x10, [x19, #CTX_KV_DIM]
        mul     x9, x9, x10
        lsl     x9, x9, #2                      // layer_kv_base_bytes
        str     x9, [sp, #TF_KVB]

        ldr     x12, [x19, #CTX_HEAD_DIM]
        lsl     x12, x12, #2                    // head_bytes
        ldr     x13, [x19, #CTX_MAX_SEQ]
        mul     x13, x13, x12                   // kv_head_stride
        ldr     x10, [sp, #TF_POS]
        madd    x9, x10, x12, x9                // layer_kv_base + pos * head_bytes

        ldr     x0, [x19, #CTX_BUF_K_CACHE]
        add     x0, x0, x9
        ldr     x2, [x19, #CTX_BUF_V_CACHE]
        add     x2, x2, x9
        ldr     x1, [x19, #CTX_BUF_K]
        ldr     x3, [x19, #CTX_BUF_V]
        ldr     x14, [x19, #CTX_N_KV_HEADS]
3:
        mov     x9, #0
4:
        cmp     x9, x12                         // 32-byte chunks, as x86 ymm copies
        b.hs    5f
        add     x10, x1, x9
        ldp     q0, q1, [x10]
        add     x10, x3, x9
        ldp     q2, q3, [x10]
        add     x10, x0, x9
        stp     q0, q1, [x10]
        add     x10, x2, x9
        stp     q2, q3, [x10]
        add     x9, x9, #32
        b       4b
5:
        add     x1, x1, x12
        add     x3, x3, x12
        add     x0, x0, x13
        add     x2, x2, x13
        subs    x14, x14, #1
        b.ne    3b

        // 3f. GQA attention over heads 0 .. n_heads - 1
        ldr     x0, [sp, #TF_KVB]
        ldr     x1, [sp, #TF_POS]
        ldr     w2, [sp, #TF_GQA]
        lsl     x2, x2, #32
        ldr     w9, [sp, #TF_SCALE]
        orr     x2, x2, x9
        ldr     x3, [x19, #CTX_N_HEADS]
        bl      tp_gqa_attn

        // 3g. Output projection + residual: buf_x += o_proj @ buf_att_out
        ldr     x0, [sp, #TF_OP]
        ldr     x1, [x19, #CTX_BUF_ATT_OUT]
        ldr     x2, [x19, #CTX_BUF_XB]
        ldr     x3, [x19, #CTX_DIM]
        ldr     x4, [x19, #CTX_Q_DIM]
        bl      tp_matmul_q8_0

        ldr     x0, [x19, #CTX_BUF_X]
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_DIM]
        bl      vec_add_avx2

        // 3h. Post-attention RMSNorm + SwiGLU MLP + residual
        ldr     x0, [x19, #CTX_BUF_XB]
        ldr     x1, [x19, #CTX_BUF_X]
        ldr     x2, [sp, #TF_PN]
        ldr     x3, [x19, #CTX_DIM]
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2

        ldr     x0, [sp, #TF_GP]                // gate_proj (contiguous with up_proj)
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_BUF_GATE]        // buf_gate (contiguous with buf_up)
        ldr     x3, [x19, #CTX_HIDDEN_DIM]
        add     x3, x3, x3                      // M = 2 * hidden_dim
        ldr     x4, [x19, #CTX_DIM]
        bl      tp_matmul_q8_0

        ldr     x0, [x19, #CTX_BUF_GATE]
        ldr     x1, [x19, #CTX_BUF_UP]
        ldr     x2, [x19, #CTX_HIDDEN_DIM]
        bl      silu_mul_avx2

        ldr     x0, [sp, #TF_DP]
        ldr     x1, [x19, #CTX_BUF_GATE]
        ldr     x2, [x19, #CTX_BUF_XB]
        ldr     x3, [x19, #CTX_DIM]
        ldr     x4, [x19, #CTX_HIDDEN_DIM]
        bl      tp_matmul_q8_0

        ldr     x0, [x19, #CTX_BUF_X]
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_DIM]
        bl      vec_add_avx2

        ldr     x9, [sp, #TF_L]
        add     x9, x9, #1
        str     x9, [sp, #TF_L]
        b       .Ltf_layer

.Ltf_layers_done:
        ldr     x9, [sp, #TF_CL]
        cbz     x9, .Ltf_done

        // 4. Final RMSNorm + tied LM-head projection -> buf_logits
        ldr     x0, [x19, #CTX_BUF_X]
        ldr     x1, [x19, #CTX_BUF_X]
        ldr     x2, [x19, #CTX_FINAL_NORM_PTR]
        ldr     x3, [x19, #CTX_DIM]
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm_avx2

        ldr     x0, [x19, #CTX_EMB_PTR]
        ldr     x1, [x19, #CTX_BUF_X]
        ldr     x2, [x19, #CTX_BUF_LOGITS]
        ldr     x3, [x19, #CTX_VOCAB_SIZE]
        ldr     x4, [x19, #CTX_DIM]
        bl      tp_matmul_q8_0

.Ltf_done:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #TF_FRAME
        ret
        .size transformer_forward, . - transformer_forward

// ----------------------------------------------------------------------------
// void gqa_attn_range(uint64 layer_kv_base, uint64 pos, uint64 scale_gqa_packed,
//                     uint64 h0, uint64 h1)
// x0 = layer_kv_base, x1 = pos, x2 = (gqa_ratio << 32) | att_scale_bits,
// x3 = h0, x4 = h1. Heads [h0, h1) over contiguous cache[l, kv_h, pos, hd].
// x19 = g_ctx, x20 = head_bytes, x21 = h, x22 = kv base of head,
// x23 = q_head / att_head, x24 = k / v pointer, x25 = scr_h, x26 = t
// ----------------------------------------------------------------------------
        .equ    GA_BASE,   80
        .equ    GA_POS,    88
        .equ    GA_SCALE,  96           // f32
        .equ    GA_GQA,    100          // u32
        .equ    GA_H1,     104
        .equ    GA_STRIDE, 112          // kv_head_stride = max_seq * head_bytes
        .equ    GA_FRAME,  128

        .type gqa_attn_range, %function
gqa_attn_range:
        stp     x29, x30, [sp, #-GA_FRAME]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]

        str     x0, [sp, #GA_BASE]
        str     x1, [sp, #GA_POS]
        str     w2, [sp, #GA_SCALE]
        lsr     x2, x2, #32
        str     w2, [sp, #GA_GQA]
        str     x4, [sp, #GA_H1]

        ADDR    x19, g_ctx
        ldr     x20, [x19, #CTX_HEAD_DIM]
        lsl     x20, x20, #2                    // head_bytes
        ldr     x9, [x19, #CTX_MAX_SEQ]
        mul     x9, x9, x20
        str     x9, [sp, #GA_STRIDE]

        mov     x21, x3                         // h = h0
.Lga_h:
        ldr     x9, [sp, #GA_H1]
        cmp     x21, x9
        b.hs    .Lga_done

        // kv_h = h / gqa_ratio (32-bit, as x86 `div dword`)
        ldr     w9, [sp, #GA_GQA]
        udiv    w9, w21, w9
        ldr     x10, [sp, #GA_STRIDE]
        ldr     x11, [sp, #GA_BASE]
        madd    x22, x9, x10, x11               // layer_kv_base + kv_h * kv_head_stride

        ldr     x9, [x19, #CTX_BUF_Q]
        madd    x23, x21, x20, x9               // q_head

        ldr     x9, [x19, #CTX_MAX_SEQ]
        mul     x25, x21, x9
        ldr     x10, [x19, #CTX_BUF_ATT_SCR]
        add     x25, x10, x25, lsl #2           // scr_h = buf_att_scr + h * max_seq * 4

        // Scores[0..pos] = dot(q_head, k_cache[l, kv_h, t]) * att_scale
        ldr     x24, [x19, #CTX_BUF_K_CACHE]
        add     x24, x24, x22
        mov     x26, #0
1:
        ldr     x9, [sp, #GA_POS]
        cmp     x26, x9
        b.hi    2f
        mov     x0, x23
        mov     x1, x24
        ldr     x2, [x19, #CTX_HEAD_DIM]
        bl      dot_f32_avx2
        ldr     s1, [sp, #GA_SCALE]
        fmul    s0, s0, s1
        str     s0, [x25, x26, lsl #2]
        add     x24, x24, x20
        add     x26, x26, #1
        b       1b
2:
        mov     x0, x25
        ldr     x1, [sp, #GA_POS]
        add     x1, x1, #1
        bl      softmax_avx2

        // Zero att_head = buf_att_out + h * head_bytes (32-byte chunks as x86)
        ldr     x9, [x19, #CTX_BUF_ATT_OUT]
        madd    x23, x21, x20, x9
        movi    v0.2d, #0
        mov     x9, #0
3:
        cmp     x9, x20
        b.hs    4f
        add     x10, x23, x9
        stp     q0, q0, [x10]
        add     x9, x9, #32
        b       3b
4:
        // att_head += probs[t] * v_cache[l, kv_h, t]
        ldr     x24, [x19, #CTX_BUF_V_CACHE]
        add     x24, x24, x22
        mov     x26, #0
5:
        ldr     x9, [sp, #GA_POS]
        cmp     x26, x9
        b.hi    6f
        ldr     s0, [x25, x26, lsl #2]
        mov     x0, x23
        mov     x1, x24
        ldr     x2, [x19, #CTX_HEAD_DIM]
        bl      saxpy_f32_avx2
        add     x24, x24, x20
        add     x26, x26, #1
        b       5b
6:
        add     x21, x21, #1
        b       .Lga_h

.Lga_done:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x29, x30, [sp], #GA_FRAME
        ret
        .size gqa_attn_range, . - gqa_attn_range

        .bss
        .balign 64
g_ctx:
        .skip   CTX_SIZE
g_model_err:                                    // message of the last model_init -5
        .skip   8
