// ============================================================================
// gguf.s -- GGUF container (version 3) for the streaming loader (loader.s).
//
// A stock Qwen3 GGUF file is read without an intermediate file:
//
//   gg_parse      header (any version but 3 is "not a model file", result 1),
//                 metadata key / value table, tensor table. The
//                 dimensions come from the qwen3.* keys. The copy of the
//                 file header is then rewritten as the .asmbin v2 header of
//                 the same model, so loader.s runs its usual checks.
//   gg_plan       every tensor the engine needs, by name, with its type and
//                 shape checked: the matmul matrices (the fused q|k|v and
//                 gate|up matrices are runs of rows from several tensors)
//                 and the F32 norm vectors (read as they are).
//   gg_tokenizer  the tokenizer tables of an .asmbin, built from
//                 tokenizer.ggml.tokens / token_type / merges the way
//                 scripts/export_weights.py builds them from tokenizer.json.
//   gg_q8_rows    rows of GGUF Q8_0 blocks (fp16 scale + 32 int8, 34 bytes)
//                 into .asmbin rows (K int8, then K/32 fp16 scales): the
//                 same values moved, no arithmetic.
//
// Tensor types: Q8_0 matrices and F32 vectors. Anything else is refused with
// one line naming the tensor and its type. The chat template is not
// interpreted: the engine has the Qwen template built in, and a file whose
// tokenizer.chat_template is not a known Qwen one (by its FNV-1a hash) is
// refused. scripts/gguf_to_asmbin.py is the reference: the engine must print
// the same bytes for the GGUF as for the .asmbin that script writes.
//
// Every length and offset read from the file is checked against the file
// size, the read window or the destination before it is used. A failure
// anywhere unwinds to the entry point (gg_fail) with one "error: ...\n" line.
// No system calls (the bare-metal image runs this before ExitBootServices).
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "constants.inc"

        .text
        .global gg_parse, gg_plan, gg_tokenizer, gg_q8_rows, gg_item

.macro  ADDR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm

        .equ    GG_WIN,         0x400000        // read window: first half of the scratch buffer
        .equ    GG_MAX_STR,     0x100000        // longest string taken from the file
        .equ    GG_TYPE_F32,    0
        .equ    GG_TYPE_Q8_0,   8
        .equ    GG_TYPE_Q4_K,   12
        .equ    GG_TYPE_Q6_K,   14
        // locals of gg_plan: the runs of the matrix being put together
        .equ    PL_RUNS,        0               // 4 x {file offset, rows}
        .equ    PL_FMT,         64              // MF_* of the runs, bytes of a row in the file
        .equ    PL_SRS,         72
        .equ    PL_V,           80              // a v_proj of another type: offset, format, row bytes
        .equ    PL_GRP,         104             // ME_GRP, ME_GMASK of the matrix
        .equ    PL_GMASK,       112
        .equ    PL_SIZE,        128
        // gg_item kinds (ld_add_citem)
        .equ    GI_CONV,        1               // F32 [channel][tap] -> [tap][channel]; parameter: taps
        .equ    GI_Q8F32,       2               // Q8_0 blocks -> F32
        .equ    HASH_BITS,      21              // token string -> id (working memory)
        .equ    TOK_NORMAL,     1
        .equ    TOK_UNUSED,     5

        // g_gg
        .equ    GG_POS,         0               // file offset of the cursor
        .equ    GG_WBASE,       8               // file offset and length of the window
        .equ    GG_WLEN,        16
        .equ    GG_DATA,        24              // file offset of the tensor data
        .equ    GG_ALIGN,       32
        .equ    GG_SP,          40              // stack pointer to unwind to
        .equ    GG_HAVE,        48              // bit i: key i of gg_keys was seen
        .equ    GG_U32,         56              // values of keys 1..7 at GG_U32 + 8 * i
        .equ    GG_BLOCKS,      GG_U32 + 8
        .equ    GG_CTX_LEN,     GG_U32 + 16
        .equ    GG_EMB,         GG_U32 + 24
        .equ    GG_FF,          GG_U32 + 32
        .equ    GG_HEADS,       GG_U32 + 40
        .equ    GG_HEADS_KV,    GG_U32 + 48
        .equ    GG_KEY_LEN,     GG_U32 + 56
        .equ    GG_EPS,         GG_U32 + 64     // key 8, float bits
        .equ    GG_THETA,       GG_U32 + 72     // key 9
        .equ    GG_TOK_OFF,     136             // tokens: file offset of the first string, count,
        .equ    GG_TOK_N,       144             //   end of the array, bytes of all strings
        .equ    GG_TOK_END,     152
        .equ    GG_TOK_STRB,    160
        .equ    GG_TT_OFF,      168             // token types
        .equ    GG_TT_N,        176
        .equ    GG_MG_OFF,      184             // merges
        .equ    GG_MG_N,        192
        .equ    GG_NT,          200             // tensors
        .equ    GG_NKV,         208
        .equ    GG_Q35,         256             // values of keys 16..22 (qwen35 only)
        .equ    GG_CONV_K,      GG_Q35
        .equ    GG_STATE,       GG_Q35 + 8
        .equ    GG_GROUPS,      GG_Q35 + 16
        .equ    GG_RANK,        GG_Q35 + 24
        .equ    GG_INNER,       GG_Q35 + 32
        .equ    GG_INTERVAL,    GG_Q35 + 40
        .equ    GG_ROT,         GG_Q35 + 48
        .equ    GG_SPEC,        312             // 1 + id of the first token with each text of gg_spec_texts
        .equ    GG_LIMIT,       384             // 1 + id of the last token that is not an UNUSED entry
        .equ    GG_ARCH,        392             // 1 qwen3, 2 qwen35
        .equ    GG_PFX,         400             // bit 0: a qwen3.* key was read, bit 1: a qwen35.* key
        .equ    GG_TPLH,        408             // FNV-1a of the chat template
        .equ    GG_KIDX,        416             // index in gg_keys of the key being read
        .equ    GG_SIZE,        448
        // tensor record (gg_tens): layer * TN_PER_LAYER + kind; then the embedding, the final norm
        .equ    TN_OFF,         0               // offset in the data section
        .equ    TN_TYPE,        8
        .equ    TN_D0,          16
        .equ    TN_D1,          24
        .equ    TN_SEEN,        32              // 1 + number of dimensions
        .equ    TN_SIZE,        40
        .equ    TN_PER_LAYER,   21
        .equ    TN_EMB,         MODEL_MAX_LAYERS * TN_PER_LAYER
        .equ    TN_ONORM,       TN_EMB + 1
        .equ    TN_COUNT,       TN_ONORM + 1
        .equ    KEY_REQUIRED,   0x7FFF          // keys 0..14
        .equ    KEY_Q35_FIRST,  16              // keys 16..22: qwen35 only
        .equ    KEY_ALIAS,      22              // key 22 + i is key i (1..9) under the qwen35 prefix

// ----------------------------------------------------------------------------
// Unwinding. Each entry point saves x19-x28 in a 96-byte frame, notes sp in
// GG_SP and returns 0. gg_fail(x0 message) from any depth returns the
// message from that entry point instead.
// ----------------------------------------------------------------------------
.macro  GG_ENTER
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADDR    x20, g_gg
        mov     x9, sp
        str     x9, [x20, #GG_SP]
        ADDR    x19, g_ctx
        ADDR    x21, g_ld
.endm
.macro  FAIL msg
        ADDR    x0, \msg
        b       gg_fail
.endm

gg_fail:
        ADDR    x9, g_gg
        ldr     x9, [x9, #GG_SP]
        mov     sp, x9
        b       gg_leave
gg_ok:
        mov     x0, #0
gg_leave:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #96
        ret

// ----------------------------------------------------------------------------
// The cursor. gg_need(x0 n) -> x0 = address of the n bytes at the cursor (the
// window is refilled if they are not all in it). gg_adv(x0 n): move on.
// gg_u32 / gg_u64 -> x0; gg_str -> x0 = bytes, x1 = length (valid until the
// next gg_need). All fail with gg_e_meta when the file ends first.
// ----------------------------------------------------------------------------
gg_need:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        ADDR    x19, g_gg
        mov     x20, x0
        ADDR    x13, g_ld
        ldp     x9, x10, [x19, #GG_POS]         // cursor, window base
        ldr     x11, [x19, #GG_WLEN]
        subs    x12, x9, x10
        b.lo    1f
        adds    x14, x12, x20
        b.cs    8f
        cmp     x14, x11
        b.hi    1f
        ldr     x0, [x13, #LD_SCR]
        add     x0, x0, x12
        b       9f
1:
        mov     x12, #GG_WIN
        cmp     x20, x12
        b.hi    8f
        ldr     x14, [x13, #LD_SIZE]
        cmp     x9, x14
        b.hi    8f
        sub     x14, x14, x9
        cmp     x20, x14
        b.hi    8f
        cmp     x14, x12
        csel    x1, x14, x12, lo
        str     x9, [x19, #GG_WBASE]
        str     x1, [x19, #GG_WLEN]
        mov     x0, x9
        ldr     x2, [x13, #LD_SCR]
        bl      ld_read
        cbnz    x0, 7f
        ADDR    x13, g_ld
        ldr     x0, [x13, #LD_SCR]
9:
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
7:
        str     xzr, [x19, #GG_WLEN]
        FAIL    gg_e_read
8:
        FAIL    gg_e_meta

gg_adv:
        ADDR    x9, g_gg
        ldr     x10, [x9, #GG_POS]
        adds    x10, x10, x0
        b.cs    1f
        ADDR    x11, g_ld
        ldr     x11, [x11, #LD_SIZE]
        cmp     x10, x11
        b.hi    1f
        str     x10, [x9, #GG_POS]
        ret
1:
        FAIL    gg_e_meta

gg_u32:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        mov     x0, #4
        bl      gg_need
        ldr     w0, [x0]
        str     x0, [sp, #16]
        mov     x0, #4
        bl      gg_adv
        ldr     x0, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

gg_u64:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        mov     x0, #8
        bl      gg_need
        ldr     x0, [x0]
        str     x0, [sp, #16]
        mov     x0, #8
        bl      gg_adv
        ldr     x0, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

gg_str:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        bl      gg_u64
        cmp     x0, #GG_MAX_STR
        b.hi    1f
        str     x0, [sp, #16]
        bl      gg_need
        str     x0, [sp, #24]
        ldr     x0, [sp, #16]
        bl      gg_adv
        ldp     x1, x0, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
1:
        FAIL    gg_e_meta

// gg_skip_strings(x0 count) -> x0 = bytes of the strings: walk an array of strings
gg_skip_strings:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, #0
1:
        cbz     x19, 2f
        bl      gg_u64
        cmp     x0, #GG_MAX_STR
        b.hi    3f
        add     x20, x20, x0
        bl      gg_adv
        sub     x19, x19, #1
        b       1b
2:
        mov     x0, x20
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
3:
        FAIL    gg_e_meta

// gg_walk_tokens(x0 count) -> x0 = bytes of the strings: gg_skip_strings for
// the tokens array, noting in GG_SPEC the first token with each text of
// gg_spec_texts (1 + its id).
gg_walk_tokens:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        mov     x20, #0
        mov     x21, #0                         // id
1:
        cmp     x21, x19
        b.hs    9f
        bl      gg_u64
        cmp     x0, #GG_MAX_STR
        b.hi    8f
        mov     x22, x0
        add     x20, x20, x0
        sub     x9, x0, #1                      // the texts are 1 to 13 bytes long
        cmp     x9, #12
        b.hi    5f
        bl      gg_need
        mov     x23, x0
        ADDR    x24, gg_spec_texts
        mov     x12, #0
2:
        ldrb    w13, [x24]
        cmp     x13, x22
        b.ne    4f
        mov     x14, #0
3:
        add     x15, x24, x14
        ldrb    w16, [x15, #1]
        ldrb    w17, [x23, x14]
        cmp     w16, w17
        b.ne    4f
        add     x14, x14, #1
        cmp     x14, x22
        b.lo    3b
        ADDR    x9, g_gg
        add     x9, x9, x12, lsl #3
        ldr     x10, [x9, #GG_SPEC]
        cbnz    x10, 4f
        add     x10, x21, #1
        str     x10, [x9, #GG_SPEC]
4:
        add     x24, x24, #16
        add     x12, x12, #1
        cmp     x12, #9
        b.lo    2b
5:
        mov     x0, x22
        bl      gg_adv
        add     x21, x21, #1
        b       1b
9:
        mov     x0, x20
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret
8:
        FAIL    gg_e_meta

// gg_skip_value(x0 type): move the cursor over a value of that type
gg_skip_value:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        cmp     x0, #8
        b.eq    2f
        cmp     x0, #9
        b.eq    3f
        cmp     x0, #12
        b.hi    8f
        ADDR    x9, gg_scalar_size
        ldrb    w0, [x9, x0]
1:
        bl      gg_adv
        b       9f
2:
        bl      gg_str
        b       9f
3:
        bl      gg_u32                          // element type
        mov     x19, x0
        bl      gg_u64                          // count
        cmp     x19, #8
        b.eq    4f
        cmp     x19, #9
        b.hs    5f
        b       6f
5:
        cmp     x19, #12
        b.hi    8f
        b.ls    6f
4:
        bl      gg_skip_strings
        b       9f
6:
        cmp     x19, #9                         // an array of arrays: not in any file we read
        b.eq    8f
        ADDR    x9, gg_scalar_size
        ldrb    w9, [x9, x19]
        umulh   x10, x0, x9
        cbnz    x10, 8f
        mul     x0, x0, x9
        b       1b
9:
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
8:
        FAIL    gg_e_meta

// gg_eq(x0 a, x1 length of a, x2 b, x3 length of b) -> x0 = 1 if the bytes
// are equal. Leaf; clobbers x9, x10.
gg_eq:
        cmp     x1, x3
        b.ne    2f
1:
        cbz     x1, 3f
        ldrb    w9, [x0], #1
        ldrb    w10, [x2], #1
        sub     x1, x1, #1
        cmp     w9, w10
        b.eq    1b
2:
        mov     x0, #0
        ret
3:
        mov     x0, #1
        ret

// gg_strlen(x0 NUL-terminated) -> x0. Leaf; clobbers x9, x10.
gg_strlen:
        mov     x9, x0
1:
        ldrb    w10, [x9], #1
        cbnz    w10, 1b
        sub     x0, x9, x0
        sub     x0, x0, #1
        ret

// gg_fnv(x0 bytes, x1 length, x2 hash so far) -> x0 = FNV-1a (64 bit). Leaf.
gg_fnv:
        movz    x9, #0x01b3
        movk    x9, #0x0100, lsl #32
1:
        cbz     x1, 2f
        ldrb    w10, [x0], #1
        eor     x2, x2, x10
        mul     x2, x2, x9
        sub     x1, x1, #1
        b       1b
2:
        mov     x0, x2
        ret

// gg_msg(x0 text before, x1 name, x2 its length, x3 text after) -> x0 =
// ld_msg holding the three, cut to the buffer. Leaf.
gg_msg:
        ADDR    x9, ld_msg
        mov     x10, x9
        add     x11, x9, #250
1:
        ldrb    w12, [x0], #1
        cbz     w12, 2f
        cmp     x10, x11
        b.hs    2f
        strb    w12, [x10], #1
        b       1b
2:
        cbz     x2, 3f
        cmp     x10, x11
        b.hs    3f
        ldrb    w12, [x1], #1
        strb    w12, [x10], #1
        sub     x2, x2, #1
        b       2b
3:
        ldrb    w12, [x3], #1
        cbz     w12, 4f
        cmp     x10, x11
        b.hs    4f
        strb    w12, [x10], #1
        b       3b
4:
        mov     w12, #'\n'
        strb    w12, [x10], #1
        strb    wzr, [x10]
        mov     x0, x9
        ret

// ----------------------------------------------------------------------------
// int64 gg_parse(void) -> 0, the error line, or 1: not GGUF version 3.
// ----------------------------------------------------------------------------
        .type gg_parse, %function
gg_parse:
        GG_ENTER
        mov     x9, #0
1:
        str     xzr, [x20, x9]                  // (GG_SP is set again below)
        add     x9, x9, #8
        cmp     x9, #GG_SIZE
        b.lo    1b
        mov     x9, sp
        str     x9, [x20, #GG_SP]
        ADDR    x9, gg_tens
        ADDR    x10, gg_tens_end
2:
        str     xzr, [x9], #8
        cmp     x9, x10
        b.lo    2b
        mov     x9, #32
        str     x9, [x20, #GG_ALIGN]
        bl      ld_scratch
        cbnz    x0, 3f
        FAIL    gg_e_mem
3:
        bl      gg_u32                          // magic (checked by the caller)
        bl      gg_u32
        cmp     x0, #3
        b.eq    4f
        mov     x0, #1                          // not a container this reads: the caller's
        b       gg_fail                         // "bad header" (as any file with a wrong magic)
4:
        bl      gg_u64
        str     x0, [x20, #GG_NT]
        bl      gg_u64
        str     x0, [x20, #GG_NKV]
        mov     x22, x0                         // keys left

        // ---- key / value table ----
.Lkv:
        cbz     x22, .Lkv_done
        sub     x22, x22, #1
        bl      gg_str                          // key
        mov     x24, x0
        mov     x25, x1
        ADDR    x26, gg_keys
        mov     x27, #0                         // key index
5:
        ldr     x2, [x26, x27, lsl #3]
        cbz     x2, 6f
        mov     x0, x2
        bl      gg_strlen
        mov     x3, x0
        ldr     x2, [x26, x27, lsl #3]
        mov     x0, x24
        mov     x1, x25
        bl      gg_eq
        cbnz    x0, 7f
        add     x27, x27, #1
        b       5b
6:
        bl      gg_u32                          // not a key the engine reads
        bl      gg_skip_value
        b       .Lkv
7:
        str     x27, [x20, #GG_KIDX]
        mov     x9, #0                          // which prefix the key has
        sub     x10, x27, #1
        cmp     x10, #9
        b.hs    71f
        mov     x9, #1
        b       72f
71:
        cmp     x27, #KEY_Q35_FIRST
        b.lo    72f
        mov     x9, #2
        cmp     x27, #KEY_ALIAS
        b.ls    72f
        sub     x27, x27, #KEY_ALIAS
72:
        ldr     x10, [x20, #GG_PFX]
        orr     x10, x10, x9
        str     x10, [x20, #GG_PFX]
        bl      gg_u32                          // value type
        mov     x28, x0
        ldr     x9, [x20, #GG_HAVE]
        mov     x10, #1
        lsl     x10, x10, x27
        orr     x9, x9, x10
        str     x9, [x20, #GG_HAVE]
        cmp     x27, #15
        b.hs    .Lkv_u32
        cmp     x27, #14
        b.eq    .Lkv_template
        cmp     x27, #11
        b.hs    .Lkv_array
        cmp     x27, #10
        b.eq    .Lkv_string
        cbz     x27, .Lkv_string
        cmp     x27, #8
        b.hs    .Lkv_f32
.Lkv_u32:
        cmp     x28, #4                         // UINT32
        b.ne    .Lkv_type
        bl      gg_u32
        cmp     x27, #15
        b.ne    8f
        sub     x9, x0, #1                      // general.alignment: a power of two
        tst     x0, x9
        ccmp    x0, #0, #4, eq
        b.eq    .Lkv_type
        str     x0, [x20, #GG_ALIGN]
        b       .Lkv
8:
        add     x9, x20, x27, lsl #3
        cmp     x27, #KEY_Q35_FIRST
        b.lo    81f
        str     x0, [x9, #GG_Q35 - 8 * KEY_Q35_FIRST]
        b       .Lkv
81:
        str     x0, [x9, #GG_U32]
        b       .Lkv
.Lkv_f32:
        cmp     x28, #6                         // FLOAT32
        b.ne    .Lkv_type
        bl      gg_u32
        add     x9, x20, x27, lsl #3
        str     x0, [x9, #GG_U32]
        b       .Lkv
.Lkv_string:                                    // general.architecture, tokenizer.ggml.model
        cmp     x28, #8
        b.ne    .Lkv_type
        bl      gg_str
        cbz     x27, 91f
        ADDR    x2, gg_s_gpt2
        mov     x3, #4
        bl      gg_eq
        cbnz    x0, .Lkv
        FAIL    gg_e_tokmodel
91:
        mov     x24, x0
        mov     x25, x1
        ADDR    x2, gg_s_qwen35                 // "qwen3": its first five characters
        mov     x3, #5
        bl      gg_eq
        mov     x9, #1
        cbnz    x0, 92f
        mov     x0, x24
        mov     x1, x25
        ADDR    x2, gg_s_qwen35
        mov     x3, #6
        bl      gg_eq
        mov     x9, #2
        cbnz    x0, 92f
        FAIL    gg_e_arch
92:
        str     x9, [x20, #GG_ARCH]
        b       .Lkv
.Lkv_template:
        cmp     x28, #8
        b.ne    .Lkv_type
        bl      gg_str
        movz    x2, #0x2325
        movk    x2, #0x8422, lsl #16
        movk    x2, #0x9ce4, lsl #32
        movk    x2, #0xcbf2, lsl #48
        bl      gg_fnv
        str     x0, [x20, #GG_TPLH]             // (checked when the architecture is known)
        b       .Lkv
.Lkv_array:                                     // tokens, token types, merges
        cmp     x28, #9
        b.ne    .Lkv_type
        bl      gg_u32                          // element type
        mov     x28, x0
        bl      gg_u64                          // count
        mov     x24, x0
        lsr     x9, x0, #24                     // at most 2^24 entries
        cbnz    x9, .Lkv_type
        ldr     x25, [x20, #GG_POS]
        cmp     x27, #12
        b.eq    12f
        cmp     x28, #8                         // strings
        b.ne    .Lkv_type
        mov     x0, x24
        cmp     x27, #13
        b.eq    121f
        bl      gg_walk_tokens
        b       122f
121:
        bl      gg_skip_strings
122:
        cmp     x27, #13
        b.eq    13f
        stp     x25, x24, [x20, #GG_TOK_OFF]
        ldr     x9, [x20, #GG_POS]
        stp     x9, x0, [x20, #GG_TOK_END]
        b       .Lkv
13:
        stp     x25, x24, [x20, #GG_MG_OFF]
        b       .Lkv
12:
        cmp     x28, #5                         // INT32
        b.ne    .Lkv_type
        stp     x25, x24, [x20, #GG_TT_OFF]
        mov     x25, #0                         // id
        mov     x26, #0                         // 1 + the last id that is not an UNUSED entry
123:
        cmp     x25, x24
        b.hs    125f
        sub     x9, x24, x25
        mov     x28, #0x10000
        cmp     x9, x28
        csel    x28, x9, x28, lo
        lsl     x0, x28, #2
        bl      gg_need
        mov     x9, #0
124:
        ldr     w10, [x0, x9, lsl #2]
        add     x11, x25, x9
        add     x11, x11, #1
        cmp     w10, #TOK_UNUSED
        csel    x26, x26, x11, eq
        add     x9, x9, #1
        cmp     x9, x28
        b.lo    124b
        add     x25, x25, x28
        lsl     x0, x28, #2
        bl      gg_adv
        b       123b
125:
        str     x26, [x20, #GG_LIMIT]
        b       .Lkv
.Lkv_type:
        ldr     x0, [x20, #GG_KIDX]
        b       gg_fail_key
.Lkv_done:
        ldr     x9, [x20, #GG_HAVE]
        ldr     x11, [x20, #GG_ARCH]
        mov     x12, #KEY_REQUIRED
        cmp     x11, #2
        b.ne    14f
        movk    x12, #0x7F, lsl #16             // and keys 16..22
14:
        bics    x10, x12, x9
        b.eq    16f
        rbit    x10, x10                        // the first one missing
        clz     x0, x10
        cmp     x11, #2
        b.ne    15f
        sub     x9, x0, #1
        cmp     x9, #9
        b.hs    15f
        add     x0, x0, #KEY_ALIAS
15:
        b       gg_fail_key
16:
        ldr     x10, [x20, #GG_PFX]             // no key under the other architecture's prefix
        mov     x12, #2
        mov     x13, #1
        cmp     x11, #2
        csel    x12, x13, x12, eq
        tst     x10, x12
        b.ne    .Ltn_bad
        ADDR    x9, gg_templates                // the built-in template stands for the file's
        ADDR    x10, gg_templates35
        cmp     x11, #2
        csel    x9, x10, x9, eq
        ldr     x0, [x20, #GG_TPLH]
141:
        ldr     x10, [x9], #8
        cbz     x10, 142f
        cmp     x10, x0
        b.ne    141b
        b       143f
142:
        FAIL    gg_e_template
143:
        // ---- tensor table ----
        ldr     x22, [x20, #GG_NT]
.Ltn:
        cbz     x22, .Ltn_done
        sub     x22, x22, #1
        bl      gg_str
        bl      gg_classify                     // -> x0 = record index, or -1: not ours
        mov     x24, x0
        bl      gg_u32                          // dimensions
        cmp     x0, #4
        b.hi    .Ltn_bad
        mov     x25, x0
        mov     x26, #0
        mov     x27, #0
        mov     x28, #0
17:
        cmp     x28, x25
        b.hs    18f
        bl      gg_u64
        cmp     x28, #0
        csel    x26, x0, x26, eq
        cmp     x28, #1
        csel    x27, x0, x27, eq
        add     x28, x28, #1
        b       17b
18:
        bl      gg_u32                          // type
        mov     x28, x0
        bl      gg_u64                          // offset in the data section
        tbnz    x24, #63, .Ltn
        mov     x9, #TN_SIZE
        ADDR    x10, gg_tens
        madd    x10, x24, x9, x10
        ldr     x9, [x10, #TN_SEEN]
        cbnz    x9, .Ltn_bad                    // named twice
        stp     x0, x28, [x10, #TN_OFF]
        stp     x26, x27, [x10, #TN_D0]
        add     x9, x25, #1
        str     x9, [x10, #TN_SEEN]
        b       .Ltn
.Ltn_bad:
        FAIL    gg_e_meta
.Ltn_done:
        ldr     x9, [x20, #GG_POS]              // tensor data: the next multiple of the alignment
        ldr     x10, [x20, #GG_ALIGN]
        sub     x10, x10, #1
        adds    x9, x9, x10
        b.cs    .Ltn_bad
        bic     x9, x9, x10
        str     x9, [x20, #GG_DATA]

        // ---- the .asmbin v2 header of this model, in the header copy ----
        ADDR    x23, g_ld
        add     x23, x23, #LD_HDR
        mov     x9, #0
19:
        str     xzr, [x23, x9]
        add     x9, x9, #8
        cmp     x9, #ASMBIN_V3_HEADER
        b.lo    19b
        movz    w9, #(ASMBIN_MAGIC & 0xFFFF)
        movk    w9, #(ASMBIN_MAGIC >> 16), lsl #16
        str     w9, [x23, #HDR_MAGIC]
        mov     w9, #ASMBIN_VERSION_V2
        str     w9, [x23, #HDR_VERSION]
        add     x10, x23, #HDR_DIM
        ADDR    x11, gg_hdr_fields              // dim, hidden, layers, heads, kv heads, head dim
        mov     x12, #6
20:
        ldrb    w13, [x11], #1
        ldr     x13, [x20, x13]
        lsr     x14, x13, #31
        cbnz    x14, .Ltn_bad
        str     w13, [x10], #4
        subs    x12, x12, #1
        b.ne    20b
        ldr     x9, [x20, #GG_TOK_N]
        str     w9, [x23, #HDR_VOCAB_SIZE]
        ldr     x9, [x20, #GG_CTX_LEN]          // the exporter's default context, or less
        mov     x10, #4096
        cmp     x9, x10
        csel    x9, x9, x10, lo
        str     w9, [x23, #HDR_MAX_SEQ_LEN]
        ldr     x9, [x20, #GG_EPS]
        str     w9, [x23, #HDR_RMS_EPS]
        ldr     x9, [x20, #GG_THETA]
        str     w9, [x23, #HDR_ROPE_THETA]
        movz    w9, #(TOK_IM_END & 0xFFFF)
        movk    w9, #(TOK_IM_END >> 16), lsl #16
        str     w9, [x23, #HDR_EOS_1]
        movz    w9, #(TOK_ENDOFTEXT & 0xFFFF)
        movk    w9, #(TOK_ENDOFTEXT >> 16), lsl #16
        str     w9, [x23, #HDR_EOS_2]
        movz    w9, #(MODEL_HT_MASK & 0xFFFF)
        movk    w9, #(MODEL_HT_MASK >> 16), lsl #16
        str     w9, [x23, #HDR_HT_MASK]
        mov     w9, #(HDR_FLAG_TIED_EMB | HDR_FLAG_QK_NORM | HDR_FLAG_FP16_SCALES)
        str     w9, [x23, #HDR_FLAGS]
        mov     x9, #ASMBIN_V3_HEADER           // section offsets: placeholders the checks accept
        str     x9, [x23, #HDR_OFF_TOKENIZER]
        mov     x9, #(1 << 40)
        str     x9, [x23, #HDR_LAYER_STRIDE]
        ldr     x9, [x20, #GG_ARCH]
        cmp     x9, #2
        b.ne    gg_ok

        // ---- Qwen3.5: the .asmbin v3 header with a layer table (scripts/ASMBIN_V3.md) ----
        mov     w9, #ASMBIN_VERSION_V3
        str     w9, [x23, #HDR_VERSION]
        str     xzr, [x23, #HDR_LAYER_STRIDE]
        mov     x9, #ASMBIN_V3_HEADER
        str     x9, [x23, #HDR_OFF_LAYER_TABLE]
        add     x10, x20, #GG_SPEC              // template ids: where the file has the texts
        add     x12, x23, #HDR_TOK_ENDOFTEXT
        mov     x13, #9
21:
        ldr     x9, [x10], #8
        cbz     x9, 25f
        sub     x9, x9, #1
        str     w9, [x12], #4
        subs    x13, x13, #1
        b.ne    21b
        ldr     x9, [x20, #GG_LIMIT]            // ids from the first trailing UNUSED entry on are never picked
        str     w9, [x23, #HDR_ARGMAX_LIMIT]
        ldr     w9, [x23, #HDR_TOK_IM_END]
        str     w9, [x23, #HDR_EOS_1]
        ldr     w9, [x23, #HDR_TOK_ENDOFTEXT]
        str     w9, [x23, #HDR_EOS_2]
        ldr     x9, [x20, #GG_RANK]             // Gated DeltaNet: key heads, value heads, their dims
        str     w9, [x23, #HDR_N_LIN_K_HEADS]
        ldr     x10, [x20, #GG_GROUPS]
        str     w10, [x23, #HDR_N_LIN_V_HEADS]
        ldr     x9, [x20, #GG_STATE]
        str     w9, [x23, #HDR_LIN_K_DIM]
        ldr     x12, [x20, #GG_INNER]
        cbz     x10, 26f
        udiv    x13, x12, x10
        msub    x14, x13, x10, x12
        cbnz    x14, 26f
        str     w13, [x23, #HDR_LIN_V_DIM]
        ldr     x9, [x20, #GG_CONV_K]
        str     w9, [x23, #HDR_CONV_K]
        ldr     x9, [x20, #GG_ROT]
        str     w9, [x23, #HDR_ROT_DIM]
        mov     w9, #(HDR_FLAG2_ATTN_OUT_GATE | HDR_FLAG2_NORMS_1PW_BAKED)
        str     w9, [x23, #HDR_FLAGS2]
        // layer l is full attention when l + 1 is a multiple of the interval, else Gated DeltaNet
        ldr     x9, [x20, #GG_INTERVAL]
        cbz     x9, 26f
        ldr     x10, [x20, #GG_BLOCKS]
        cmp     x10, #MODEL_MAX_LAYERS          // (too many: the header check says so)
        b.hi    gg_ok
        ADDR    x11, ld_desc
        mov     x12, #0
22:
        cmp     x12, x10
        b.hs    gg_ok
        add     x12, x12, #1
        udiv    x14, x12, x9
        msub    x14, x14, x9, x12
        cmp     x14, #0
        cset    x14, ne
        str     x14, [x11, #DESC_TYPE]
        mov     x15, #0
        mov     x17, #ASMBIN_V3_HEADER          // slots: a place the checks accept
23:
        add     x16, x11, x15, lsl #3
        str     x17, [x16, #DESC_OFFS]
        add     x15, x15, #1
        cmp     x15, #16
        b.lo    23b
        add     x11, x11, #DESC_STRIDE
        b       22b
25:
        FAIL    gg_e_specials35
26:
        FAIL    me_lin
        .size gg_parse, . - gg_parse

// gg_fail_key(x0 key index): "error: GGUF metadata key NAME is missing or has an unexpected type"
gg_fail_key:
        ADDR    x9, gg_keys
        ldr     x19, [x9, x0, lsl #3]
        mov     x0, x19
        bl      gg_strlen
        mov     x2, x0
        mov     x1, x19
        ADDR    x0, gg_m_key1
        ADDR    x3, gg_m_key2
        bl      gg_msg
        b       gg_fail

// ----------------------------------------------------------------------------
// gg_classify(x0 name, x1 length) -> x0 = index of the tensor's record, or -1
// for a tensor the engine does not read. "output.weight" (an untied LM head)
// fails. Clobbers x9-x17.
// ----------------------------------------------------------------------------
gg_classify:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        ADDR    x2, gg_n_emb
        mov     x3, #17
        bl      gg_eq
        mov     x9, #TN_EMB
        cbnz    x0, 8f
        mov     x0, x19
        mov     x1, x20
        ADDR    x2, gg_n_onorm
        mov     x3, #18
        bl      gg_eq
        mov     x9, #TN_ONORM
        cbnz    x0, 8f
        mov     x0, x19
        mov     x1, x20
        ADDR    x2, gg_n_output
        mov     x3, #13
        bl      gg_eq
        cbz     x0, 1f
        FAIL    gg_e_untied
1:
        cmp     x20, #6                         // "blk.N.x"
        b.lo    7f
        ldr     w9, [x19]
        movz    w10, #0x6c62
        movk    w10, #0x2e6b, lsl #16           // "blk."
        cmp     w9, w10
        b.ne    7f
        add     x11, x19, #4                    // digits
        add     x12, x19, x20                   // end
        mov     x21, #0                         // layer
        mov     x13, #0                         // digits seen
2:
        cmp     x11, x12
        b.hs    7f
        ldrb    w9, [x11]
        sub     w10, w9, #'0'
        cmp     w10, #9
        b.hi    3f
        mov     x14, #10
        madd    x21, x21, x14, x10
        add     x13, x13, #1
        add     x11, x11, #1
        cmp     x21, #MODEL_MAX_LAYERS
        b.hs    7f
        b       2b
3:
        cbz     x13, 7f
        cmp     w9, #'.'
        b.ne    7f
        add     x19, x11, #1                    // suffix
        sub     x20, x12, x19
        ADDR    x22, gg_suffixes
        mov     x21, x21                        // (layer)
        str     x21, [sp, #-16]!
        mov     x21, #0                         // kind
4:
        ldr     x2, [x22, x21, lsl #3]
        cbz     x2, 6f
        mov     x0, x2
        bl      gg_strlen
        mov     x3, x0
        ldr     x2, [x22, x21, lsl #3]
        mov     x0, x19
        mov     x1, x20
        bl      gg_eq
        cbnz    x0, 5f
        add     x21, x21, #1
        b       4b
5:
        ldr     x9, [sp], #16
        mov     x10, #TN_PER_LAYER
        madd    x9, x9, x10, x21
        b       8f
6:
        add     sp, sp, #16
7:
        mov     x9, #-1
8:
        mov     x0, x9
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// ----------------------------------------------------------------------------
// gg_tensor(x0 record index, x1 type wanted, x2 first dimension wanted, x3
// second (0: a vector), x4 bytes) -> x0 = file offset of the tensor's data.
// x1 = -1 asks for a matrix of x3 rows of x2 weights in any type the loader
// turns into engine rows; then x1 = its MF_* format and x2 = bytes of a row
// in the file come back (x4 is not used).
// Fails with a line naming the tensor if it is missing, of another type or
// shape, or not inside the file.
// ----------------------------------------------------------------------------
gg_tensor:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        mov     x19, x0
        mov     x9, #TN_SIZE
        ADDR    x20, gg_tens
        madd    x20, x19, x9, x20
        ldr     x9, [x20, #TN_SEEN]
        ADDR    x21, gg_m_missing
        cbz     x9, 8f
        ldr     x10, [x20, #TN_TYPE]
        mov     x22, #0
        mov     x23, #0
        cmn     x1, #1
        b.eq    11f
        cmp     x10, x1
        b.ne    7f
        b       12f
11:
        // a matrix: Q8_0, or Q4_K / Q6_K when the rows are whole super-blocks
        mov     x22, #MF_GG_Q8_0
        add     x23, x2, x2, lsr #4             // 34 bytes per 32 weights
        cmp     x10, #GG_TYPE_Q8_0
        b.eq    13f
        tst     x2, #255
        b.ne    7f
        lsr     x12, x2, #8
        mov     x22, #MF_GG_Q4_K
        mov     x13, #144
        mul     x23, x12, x13
        cmp     x10, #GG_TYPE_Q4_K
        b.eq    13f
        mov     x22, #MF_GG_Q6_K
        mov     x13, #210
        mul     x23, x12, x13
        cmp     x10, #GG_TYPE_Q6_K
        b.ne    7f
13:
        mul     x4, x23, x3
12:
        ADDR    x21, gg_m_shape
        ldp     x10, x11, [x20, #TN_D0]
        cmp     x10, x2
        b.ne    8f
        cmp     x3, #0
        mov     x12, #2
        cinc    x12, x12, ne                    // 1 + dimensions
        cmp     x9, x12
        b.ne    8f
        cbz     x3, 1f
        cmp     x11, x3
        b.ne    8f
1:
        ADDR    x9, g_gg
        ldr     x9, [x9, #GG_DATA]
        ldr     x0, [x20, #TN_OFF]
        adds    x0, x0, x9
        b.cs    6f
        ADDR    x9, g_ld
        ldr     x9, [x9, #LD_SIZE]
        cmp     x0, x9
        b.hi    6f
        sub     x9, x9, x0
        cmp     x4, x9
        b.hi    6f
        mov     x1, x22
        mov     x2, x23
        ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
6:
        FAIL    me_range
7:
        // "error: tensor NAME has type T, which is not supported"
        mov     x22, x10
        bl      gg_tname                        // x19 -> x1 name, x2 length
        ADDR    x0, gg_m_tensor
        ADDR    x3, gg_m_type
        bl      gg_msg
        mov     x9, x0
1:
        ldrb    w10, [x9], #1                   // to the newline, then the type's name
        cmp     w10, #'\n'
        b.ne    1b
        sub     x9, x9, #1
        ADDR    x10, gg_type_names
2:
        ldrb    w11, [x10]                      // {type, name\0} ...
        cmp     w11, #0xFF
        b.eq    4f
        cmp     x11, x22
        b.eq    3f
21:
        ldrb    w11, [x10, #1]!
        cbnz    w11, 21b
        add     x10, x10, #1
        b       2b
3:
        ldrb    w11, [x10, #1]!
        cbz     w11, 5f
        strb    w11, [x9], #1
        b       3b
4:
        mov     x11, #100                       // a type without a name here: its number
        udiv    x12, x22, x11
        msub    x13, x12, x11, x22
        mov     x11, #10
        udiv    x14, x13, x11
        msub    x13, x14, x11, x13
        cbz     x12, 41f
        add     w12, w12, #'0'
        strb    w12, [x9], #1
        b       42f
41:
        cbz     x14, 43f
42:
        add     w14, w14, #'0'
        strb    w14, [x9], #1
43:
        add     w13, w13, #'0'
        strb    w13, [x9], #1
5:
        ADDR    x10, gg_m_type2
51:
        ldrb    w11, [x10], #1
        strb    w11, [x9], #1
        cbnz    w11, 51b
        ADDR    x0, ld_msg
        b       gg_fail
8:
        bl      gg_tname
        ADDR    x0, gg_m_tensor
        mov     x3, x21
        bl      gg_msg
        b       gg_fail

// gg_tname(x19 record index) -> x1 = the tensor's name, x2 = its length (in gg_name)
gg_tname:
        ADDR    x1, gg_n_emb
        mov     x2, #17
        mov     x9, #TN_EMB
        cmp     x19, x9
        b.eq    9f
        ADDR    x1, gg_n_onorm
        mov     x2, #18
        mov     x9, #TN_ONORM
        cmp     x19, x9
        b.eq    9f
        mov     x9, #TN_PER_LAYER
        udiv    x10, x19, x9                    // layer
        msub    x11, x10, x9, x19               // kind
        ADDR    x12, gg_name
        mov     w13, #0x6c62
        movk    w13, #0x2e6b, lsl #16
        str     w13, [x12], #4
        mov     x13, #100
        udiv    x14, x10, x13
        msub    x10, x14, x13, x10
        mov     x13, #10
        udiv    x15, x10, x13
        msub    x10, x15, x13, x10
        cbz     x14, 1f
        add     w14, w14, #'0'
        strb    w14, [x12], #1
        b       2f
1:
        cbz     x15, 3f
2:
        add     w15, w15, #'0'
        strb    w15, [x12], #1
3:
        add     w10, w10, #'0'
        strb    w10, [x12], #1
        mov     w13, #'.'
        strb    w13, [x12], #1
        ADDR    x13, gg_suffixes
        ldr     x13, [x13, x11, lsl #3]
4:
        ldrb    w14, [x13], #1
        strb    w14, [x12], #1
        cbnz    w14, 4b
        ADDR    x1, gg_name
        sub     x2, x12, x1
        sub     x2, x2, #1
9:
        ret

// ----------------------------------------------------------------------------
// int64 gg_plan(void) -> 0, or the error line. After loader.s filled g_ctx
// from the header: the layer table, the matrices (ld_mats, GGUF rows, runs of
// rows for the fused ones) and the norm vectors (items).
// x22 = layer, x23 = its first record, x24 = layer table entry, x25 = dim,
// x26 = hidden, x27 = q_dim, x28 = kv_dim.
// ----------------------------------------------------------------------------
// one F32 vector of \n floats (register) for layer slot \slot
.macro  PLAN_VEC kind, nreg, slot
        add     x0, x23, #\kind
        mov     x1, #GG_TYPE_F32
        mov     x2, \nreg
        mov     x3, #0
        lsl     x4, \nreg, #2
        bl      gg_tensor
        lsl     x1, \nreg, #2
        add     x2, x24, #LT_SLOT + \slot * 8
        bl      ld_add_item
        cbnz    x0, .Lgp_range
.endm
// run \seg of the matrix being put together at sp: tensor kind \kind, \mreg
// rows of \kreg. The runs of one matrix have one type.
.macro  PLAN_SEG seg, kind, mreg, kreg
        add     x0, x23, #\kind
        mov     x1, #-1
        mov     x2, \kreg
        mov     x3, \mreg
        bl      gg_tensor
        stp     x0, \mreg, [sp, #PL_RUNS + \seg * 16]
        .if     \seg == 0
        stp     x1, x2, [sp, #PL_FMT]
        .else
        ldr     x9, [sp, #PL_FMT]
        cmp     x9, x1
        b.ne    .Lgp_mixed
        .endif
.endm

// an F32 matrix of x21 rows of x25 floats for layer slot \slot, kept as
// floats: F32 as it is, Q8_0 by gg_item (scale * value, exact)
.macro  PLAN_FMAT kind, slot
        add     x0, x23, #\kind
        mov     x9, #TN_SIZE
        ADDR    x10, gg_tens
        madd    x10, x0, x9, x10
        ldr     x9, [x10, #TN_TYPE]
        cmp     x9, #GG_TYPE_F32
        b.ne    101f
        mov     x1, #GG_TYPE_F32
        mov     x2, x25
        mov     x3, x21
        mul     x4, x25, x21
        lsl     x4, x4, #2
        bl      gg_tensor
        mul     x1, x25, x21
        lsl     x1, x1, #2
        add     x2, x24, #LT_SLOT + \slot * 8
        bl      ld_add_item
        cbnz    x0, .Lgp_range
        b       102f
101:
        mov     x1, #-1
        mov     x2, x25
        mov     x3, x21
        bl      gg_tensor
        cmp     x1, #MF_GG_Q8_0
        b.ne    .Lgp_fmat
        mul     x4, x2, x21
        mul     x1, x25, x21
        lsl     x1, x1, #2
        add     x2, x24, #LT_SLOT + \slot * 8
        mov     x3, #GI_Q8F32
        mov     x5, x25
        bl      ld_add_citem
        cbnz    x0, .Lgp_range
102:
.endm
// gate | up and down_proj of the layer (both architectures)
.macro  PLAN_FFN
        PLAN_SEG 0, 8, x26, x25                 // gate | up
        PLAN_SEG 1, 9, x26, x25
        lsl     x0, x26, #1
        mov     x1, x25
        add     x2, x24, #LT_SLOT + 4 * 8
        mov     x3, #2
        bl      gg_add_mat
        strb    w0, [x24, #LT_WT_GU]
        PLAN_SEG 0, 10, x25, x26                // ffn_down [dim, hidden]
        mov     x0, x25
        mov     x1, x26
        add     x2, x24, #LT_SLOT + 5 * 8
        mov     x3, #1
        bl      gg_add_mat
        strb    w0, [x24, #LT_WT_DOWN]
.endm

        .type gg_plan, %function
gg_plan:
        GG_ENTER
        sub     sp, sp, #PL_SIZE
        stp     xzr, xzr, [sp, #PL_GRP]
        ldr     x25, [x19, #CTX_DIM]
        ldr     x26, [x19, #CTX_HIDDEN_DIM]
        ldr     x27, [x19, #CTX_Q_DIM]
        ldr     x28, [x19, #CTX_KV_DIM]
        ADDR    x9, ld_layer_tab
        str     x9, [x19, #CTX_LAYER_TAB]
        mov     x24, x9
        mov     x22, #0
        mov     x23, #0
        ldr     x9, [x19, #CTX_VERSION]
        cmp     x9, #ASMBIN_VERSION_V3
        b.eq    .Lgp35
1:
        str     xzr, [x24, #LT_TYPE]
        add     x9, x27, x28, lsl #1
        str     x9, [x24, #LT_PROJ_M]
        str     x27, [x24, #LT_OUT_K]
        ldr     x21, [x19, #CTX_HEAD_DIM]
        PLAN_VEC 0, x25, 0                      // attn_norm
        PLAN_VEC 1, x21, 6                      // attn_q_norm
        PLAN_VEC 2, x21, 7                      // attn_k_norm
        PLAN_VEC 3, x25, 1                      // ffn_norm
        PLAN_SEG 0, 4, x27, x25                 // q | k | v: one matrix if v has their type
        PLAN_SEG 1, 5, x28, x25
        add     x0, x23, #6
        mov     x1, #-1
        mov     x2, x25
        mov     x3, x28
        bl      gg_tensor
        ldr     x9, [sp, #PL_FMT]
        cmp     x9, x1
        b.ne    2f
        stp     x0, x28, [sp, #PL_RUNS + 32]
        add     x0, x27, x28, lsl #1
        mov     x1, x25
        add     x2, x24, #LT_SLOT + 2 * 8
        mov     x3, #3
        bl      gg_add_mat
        strb    w0, [x24, #LT_WT_PROJ]
        mov     w9, #LT_WT_FUSED
        strb    w9, [x24, #LT_WT_V]
        b       3f
2:
        str     x0, [sp, #PL_V]                 // else q | k, and v by itself
        stp     x1, x2, [sp, #PL_V + 8]
        add     x0, x27, x28
        str     x0, [x24, #LT_PROJ_M]
        mov     x1, x25
        add     x2, x24, #LT_SLOT + 2 * 8
        mov     x3, #2
        bl      gg_add_mat
        strb    w0, [x24, #LT_WT_PROJ]
        ldr     x0, [sp, #PL_V]
        stp     x0, x28, [sp, #PL_RUNS]
        ldp     x1, x2, [sp, #PL_V + 8]
        stp     x1, x2, [sp, #PL_FMT]
        mov     x0, x28
        mov     x1, x25
        add     x2, x24, #LT_SLOT + LT_V_SLOT * 8
        mov     x3, #1
        bl      gg_add_mat
        strb    w0, [x24, #LT_WT_V]
3:
        PLAN_SEG 0, 7, x25, x27                 // attn_output [dim, q_dim]
        mov     x0, x25
        mov     x1, x27
        add     x2, x24, #LT_SLOT + 3 * 8
        mov     x3, #1
        bl      gg_add_mat
        strb    w0, [x24, #LT_WT_OUT]
        PLAN_FFN
        add     x24, x24, #LT_STRIDE
        add     x23, x23, #TN_PER_LAYER
        add     x22, x22, #1
        ldr     x9, [x19, #CTX_N_LAYERS]
        cmp     x22, x9
        b.lo    1b

.Lgp_emb:
        ldr     x21, [x19, #CTX_VOCAB_SIZE]     // tied embedding / LM head
        mov     x23, #TN_EMB
        PLAN_SEG 0, 0, x21, x25
        ldr     x9, [sp, #PL_FMT]               // the embedding has no Q4_K kernel
        cmp     x9, #MF_GG_Q4_K
        b.eq    .Lgp_embq4
        mov     x0, x21
        mov     x1, x25
        add     x2, x19, #CTX_EMB_PTR
        mov     x3, #1
        bl      gg_add_mat
        str     x21, [x19, #CTX_EMB_ROWS]
        mov     x0, #TN_ONORM                   // final norm
        mov     x1, #GG_TYPE_F32
        mov     x2, x25
        mov     x3, #0
        lsl     x4, x25, #2
        bl      gg_tensor
        lsl     x1, x25, #2
        add     x2, x19, #CTX_FINAL_NORM_PTR
        bl      ld_add_item
        cbnz    x0, .Lgp_range
        add     sp, sp, #PL_SIZE
        b       gg_ok

        // ---- Qwen3.5: a layer is full attention with an output gate, or Gated DeltaNet ----
.Lgp35:
        mov     x9, #DESC_STRIDE
        ADDR    x10, ld_desc
        madd    x10, x22, x9, x10
        ldr     w9, [x10, #DESC_TYPE]
        str     x9, [x24, #LT_TYPE]
        mov     w9, #LT_WT_FUSED
        strb    w9, [x24, #LT_WT_V]
        PLAN_VEC 0, x25, 0                      // attn_norm
        PLAN_VEC 11, x25, 1                     // post_attention_norm
        ldr     x9, [x24, #LT_TYPE]
        cbnz    x9, .Lgp35_lin
        ldr     x21, [x19, #CTX_HEAD_DIM]
        PLAN_VEC 1, x21, 6                      // attn_q_norm
        PLAN_VEC 2, x21, 7                      // attn_k_norm
        // W_proj = q | k | v | gate. attn_q has, per head, head_dim rows of q
        // and then head_dim rows of the output gate: two runs of every other block.
        ldr     x9, [x19, #CTX_GATE_DIM]
        add     x21, x27, x9
        PLAN_SEG 0, 4, x21, x25
        str     x27, [sp, #PL_RUNS + 8]
        PLAN_SEG 1, 5, x28, x25
        PLAN_SEG 2, 6, x28, x25
        ldr     x9, [x19, #CTX_GATE_DIM]
        add     x0, x27, x28, lsl #1
        add     x0, x0, x9
        str     x0, [x24, #LT_PROJ_M]
        str     x27, [x24, #LT_OUT_K]
        mov     x3, #3
        cbz     x9, 4f
        ldr     x10, [sp, #PL_RUNS]
        ldr     x11, [sp, #PL_SRS]
        ldr     x12, [x19, #CTX_HEAD_DIM]
        madd    x10, x12, x11, x10
        stp     x10, x27, [sp, #PL_RUNS + 48]
        mov     x13, #9                         // runs 0 and 3
        stp     x12, x13, [sp, #PL_GRP]
        mov     x3, #4
4:
        mov     x1, x25
        add     x2, x24, #LT_SLOT + 2 * 8
        bl      gg_add_mat
        strb    w0, [x24, #LT_WT_PROJ]
        cbnz    w0, .Lgp_q35q4
        stp     xzr, xzr, [sp, #PL_GRP]
        PLAN_SEG 0, 7, x25, x27                 // attn_output [dim, q_dim]
        mov     x0, x25
        mov     x1, x27
        add     x2, x24, #LT_SLOT + 3 * 8
        mov     x3, #1
        bl      gg_add_mat
        strb    w0, [x24, #LT_WT_OUT]
        cbnz    w0, .Lgp_q35q4
        b       .Lgp35_ffn
.Lgp35_lin:
        ldr     x21, [x19, #CTX_CONV_DIM]       // ssm_conv1d: F32 [channel][tap] in the file
        add     x0, x23, #15
        mov     x1, #GG_TYPE_F32
        mov     x2, #LIN_CONV_K
        mov     x3, x21
        lsl     x4, x21, #4
        bl      gg_tensor
        lsl     x1, x21, #4
        add     x2, x24, #LT_SLOT + 6 * 8
        mov     x3, #GI_CONV
        mov     x4, x1
        mov     x5, #LIN_CONV_K
        bl      ld_add_citem
        cbnz    x0, .Lgp_range
        ldr     x21, [x19, #CTX_LIN_HEADS]
        PLAN_VEC 16, x21, 7                     // ssm_a: -exp(A_log)
        PLAN_VEC 17, x21, 8                     // ssm_dt.bias
        ldr     x21, [x19, #CTX_LIN_DIM]
        PLAN_VEC 18, x21, 9                     // ssm_norm
        ldr     x21, [x19, #CTX_LIN_HEADS]
        PLAN_FMAT 19, 10                        // ssm_beta
        PLAN_FMAT 20, 11                        // ssm_alpha
        ldr     x21, [x19, #CTX_CONV_DIM]       // W_proj = attn_qkv | attn_gate
        PLAN_SEG 0, 12, x21, x25
        ldr     x21, [x19, #CTX_VAL_DIM]
        PLAN_SEG 1, 13, x21, x25
        ldr     x9, [x19, #CTX_CONV_DIM]
        add     x0, x9, x21
        str     x0, [x24, #LT_PROJ_M]
        str     x21, [x24, #LT_OUT_K]
        mov     x1, x25
        add     x2, x24, #LT_SLOT + 2 * 8
        mov     x3, #2
        bl      gg_add_mat
        strb    w0, [x24, #LT_WT_PROJ]
        cbnz    w0, .Lgp_q35q4
        PLAN_SEG 0, 14, x25, x21                // ssm_out [dim, value width]
        mov     x0, x25
        mov     x1, x21
        add     x2, x24, #LT_SLOT + 3 * 8
        mov     x3, #1
        bl      gg_add_mat
        strb    w0, [x24, #LT_WT_OUT]
        cbnz    w0, .Lgp_q35q4
.Lgp35_ffn:
        PLAN_FFN
        ldrb    w9, [x24, #LT_WT_GU]
        ldrb    w10, [x24, #LT_WT_DOWN]
        orr     w9, w9, w10
        cbnz    w9, .Lgp_q35q4
        add     x24, x24, #LT_STRIDE
        add     x23, x23, #TN_PER_LAYER
        add     x22, x22, #1
        ldr     x9, [x19, #CTX_N_LAYERS]
        cmp     x22, x9
        b.lo    .Lgp35
        b       .Lgp_emb
.Lgp_range:
        FAIL    me_range
.Lgp_mixed:
        FAIL    gg_e_mixed
.Lgp_embq4:
        FAIL    gg_e_embq4
.Lgp_q35q4:
        FAIL    gg_e_q35q4
.Lgp_fmat:
        FAIL    gg_e_fmat
        .size gg_plan, . - gg_plan

// gg_add_mat(x0 M, x1 K, x2 address of the engine's pointer, x3 runs) -> x0 =
// the engine's weight type of the matrix. The runs {file offset, rows}, their
// format and file row bytes are the caller's PL_* locals at its sp. Appends
// the matrix to ld_mats.
gg_add_mat:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        ADDR    x9, g_ld
        ldr     x10, [x9, #LD_NMAT]
        cmp     x10, #LD_MAX_MATS
        b.hs    8f
        add     x11, x10, #1
        str     x11, [x9, #LD_NMAT]
        mov     x11, #ME_SIZE
        ADDR    x19, ld_mats
        madd    x19, x10, x11, x19
        add     x9, x29, #32                    // the caller's locals
        ldp     x10, x11, [x9, #PL_RUNS]
        stp     x10, x11, [x19, #ME_SEG]
        ldp     x12, x13, [x9, #PL_RUNS + 16]
        stp     x12, x13, [x19, #ME_SEG + 16]
        ldp     x12, x13, [x9, #PL_RUNS + 32]
        stp     x12, x13, [x19, #ME_SEG + 32]
        ldp     x12, x13, [x9, #PL_RUNS + 48]
        stp     x12, x13, [x19, #ME_SEG + 48]
        ldp     x12, x13, [x9, #PL_GRP]
        stp     x12, x13, [x19, #ME_GRP]
        ldp     x12, x13, [x9, #PL_FMT]         // format, bytes of a row in the file
        str     x13, [x19, #ME_SRS]
        stp     x12, x3, [x19, #ME_FMT]
        mov     x20, #0                         // engine type and row bytes: Q8_0, K + K/16
        add     x9, x1, x1, lsr #4
        cmp     x12, #MF_GG_Q4_K
        b.ne    1f
        mov     x20, #2                         // Q4_K, K/2 + K/16
        lsr     x9, x1, #1
        add     x9, x9, x1, lsr #4
        ADDR    x11, g_ctx                      // the model holds Q4_K tensors (the status line names
        mov     w13, #1                         // the Q4 kernel); which ones is in the layer table
        str     w13, [x11, #CTX_Q4_LAYERS]
        str     w20, [x11, #CTX_Q4_TYPE]
1:
        mul     x9, x9, x0
        stp     x10, x9, [x19, #ME_OFF]         // (first run's offset; bytes of all rows)
        stp     x0, x1, [x19, #ME_M]
        stp     x20, x2, [x19, #ME_TYPE]
        str     xzr, [x19, #ME_XROWS]
        mov     x2, x20
        bl      q8_layout
        cbnz    x0, 2f
        ldr     x1, [x19, #ME_BYTES]
        mov     x2, #0
2:
        stp     x1, x0, [x19, #ME_DBYTES]
        str     x2, [x19, #ME_THP]
        mov     x0, x20
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
8:
        FAIL    gg_e_meta

// ----------------------------------------------------------------------------
// gg_item(x0 kind, x1 src, x2 dst, x3 bytes at src, x4 parameter): an item
// the engine keeps in another form than the file's (src is the scratch
// buffer, so the read window is gone).
//   GI_CONV    F32 [channels][taps] -> [taps][channels] (x4 = taps)
//   GI_Q8F32   Q8_0 blocks -> F32: scale * value, exact in single precision
// Leaf; clobbers x0-x3, x9-x13, v0, v1.
// ----------------------------------------------------------------------------
        .type gg_item, %function
gg_item:
        ADDR    x9, g_gg
        str     xzr, [x9, #GG_WLEN]
        cmp     x0, #GI_CONV
        b.ne    3f
        lsl     x9, x4, #2
        udiv    x9, x3, x9                      // channels
        mov     x10, #0
1:
        cmp     x10, x9
        b.hs    9f
        mov     x11, #0
2:
        ldr     w12, [x1], #4
        madd    x13, x11, x9, x10
        str     w12, [x2, x13, lsl #2]
        add     x11, x11, #1
        cmp     x11, x4
        b.lo    2b
        add     x10, x10, #1
        b       1b
3:
        mov     x9, #34
        udiv    x9, x3, x9                      // blocks
4:
        cbz     x9, 9f
        ldrh    w10, [x1], #2
        fmov    s0, w10
        fcvt    s0, h0
        mov     x11, #32
5:
        ldrsb   w12, [x1], #1
        scvtf   s1, w12
        fmul    s1, s1, s0
        str     s1, [x2], #4
        subs    x11, x11, #1
        b.ne    5b
        sub     x9, x9, #1
        b       4b
9:
        ret
        .size gg_item, . - gg_item

// ----------------------------------------------------------------------------
// gg_q8_rows(x0 src, x1 dst, x2 rows, x3 K): GGUF Q8_0 rows (K/32 blocks of
// fp16 scale + 32 int8) -> .asmbin rows (K int8, then K/32 fp16 scales).
// Leaf; clobbers x0-x2, x9-x13, v0, v1.
// ----------------------------------------------------------------------------
        .type gg_q8_rows, %function
gg_q8_rows:
        lsr     x9, x3, #5                      // blocks per row
        cbz     x2, 3f
1:
        add     x10, x1, x3                     // scales of this row
        mov     x11, x9
2:
        ldrh    w12, [x0]
        ldur    q0, [x0, #2]
        ldur    q1, [x0, #18]
        add     x0, x0, #34
        stp     q0, q1, [x1], #32
        strh    w12, [x10], #2
        subs    x11, x11, #1
        b.ne    2b
        mov     x1, x10
        subs    x2, x2, #1
        b.ne    1b
3:
        ret
        .size gg_q8_rows, . - gg_q8_rows

// ----------------------------------------------------------------------------
// gg_q4k_rows(x0 src, x1 dst, x2 rows, x3 K): GGUF Q4_K rows -> the engine's
// Q4_K rows. A super-block of 256 weights is 144 bytes in both: in the file
// {fp16 d, fp16 dmin, 12 bytes of packed 6-bit scales and mins, 128 code
// bytes}; in the engine all code bytes of the row first (the same bytes, 128
// per super-block), then per super-block 16 bytes {d, dmin, 8 x (scale low 4
// bits | min low 4 bits << 4), u32 of the high bits: scale j at 2j, min j at
// 16 + 2j}. The same values, moved. Leaf; clobbers x0-x2, x9-x17, v0-v7.
// ----------------------------------------------------------------------------
        .global gg_q4k_rows
        .type gg_q4k_rows, %function
gg_q4k_rows:
        lsr     x9, x3, #8                      // super-blocks per row
        cbz     x2, 9f
1:
        add     x10, x1, x3, lsr #1             // headers of this row
        mov     x11, x9
2:
        ldp     q0, q1, [x0, #16]               // codes
        ldp     q2, q3, [x0, #48]
        ldp     q4, q5, [x0, #80]
        ldp     q6, q7, [x0, #112]
        stp     q0, q1, [x1]
        stp     q2, q3, [x1, #32]
        stp     q4, q5, [x1, #64]
        stp     q6, q7, [x1, #96]
        add     x1, x1, #128
        ldr     w12, [x0]                       // d, dmin
        str     w12, [x10]
        mov     x13, #0                         // j
        mov     w14, #0                         // high bits
3:
        add     x15, x0, x13
        cmp     x13, #4
        b.hs    4f
        ldrb    w16, [x15, #4]                  // j < 4: scale = s[j] & 63, min = s[j + 4] & 63
        ldrb    w17, [x15, #8]
        and     w16, w16, #63
        and     w17, w17, #63
        b       5f
4:
        ldrb    w12, [x15, #8]                  // s[j + 4]: low nibble scale, high nibble min
        ldrb    w16, [x15, #0]                  // s[j - 4] >> 6: high bits of the scale
        ldrb    w17, [x15, #4]                  // s[j] >> 6: high bits of the min
        lsr     w16, w16, #6
        lsr     w17, w17, #6
        and     w15, w12, #15
        orr     w16, w15, w16, lsl #4
        lsr     w12, w12, #4
        orr     w17, w12, w17, lsl #4
5:
        and     w12, w16, #15
        and     w15, w17, #15
        orr     w12, w12, w15, lsl #4
        add     x15, x10, x13
        strb    w12, [x15, #4]
        lsr     w16, w16, #4
        lsr     w17, w17, #4
        lsl     x12, x13, #1
        lsl     w16, w16, w12
        orr     w14, w14, w16
        add     w12, w12, #16
        lsl     w17, w17, w12
        orr     w14, w14, w17
        add     x13, x13, #1
        cmp     x13, #8
        b.lo    3b
        str     w14, [x10, #12]
        add     x10, x10, #16
        add     x0, x0, #144
        subs    x11, x11, #1
        b.ne    2b
        mov     x1, x10
        subs    x2, x2, #1
        b.ne    1b
9:
        ret
        .size gg_q4k_rows, . - gg_q4k_rows

// ----------------------------------------------------------------------------
// gg_q6k_rows(x0 src, x1 dst, x2 rows, x3 K): GGUF Q6_K rows -> Q8_0 rows.
// There is no 6-bit kernel, so the weights are requantized, which changes
// them slightly. A super-block of 256 weights (210 bytes: 128 of low 4 bits,
// 64 of high 2 bits, 16 int8 scales, fp16 d) is w = d * v with the integer
// v = scale[sub-block] * (q - 32), |v| <= 4096. Per 32 weights, with m the
// largest |v|:
//     q8    = sign(v) * ((2 * |v| * 127 + m) / (2 * m))     integer division
//     scale = fp16((float)d * (float)m / 127.0f)            single precision, to nearest even
// (m = 0: zeros). The rule is the same in scripts/gguf_to_asmbin.py; integer
// but for the scale, which is three IEEE operations in a fixed order.
// Frame: 512 bytes of v, K, the row count. Clobbers x0-x17, v0-v2.
// ----------------------------------------------------------------------------
        .global gg_q6k_rows
        .type gg_q6k_rows, %function
gg_q6k_rows:
        sub     sp, sp, #544
        str     x3, [sp, #512]                  // K
        str     x2, [sp, #520]                  // rows left
        lsr     x9, x3, #8                      // super-blocks per row
        cbz     x2, 9f
1:
        ldr     x3, [sp, #512]
        add     x10, x1, x3                     // scales of this row
        mov     x11, x9
2:
        // v[256]: two halves of 128, each four strands of 32 (as llama.cpp's dequantize_row_q6_K)
        mov     x12, #0                         // half
3:
        add     x13, x0, x12, lsl #6            // ql + 64 * half
        add     x14, x0, #128
        add     x14, x14, x12, lsl #5           // qh + 32 * half
        add     x15, x0, #192
        add     x15, x15, x12, lsl #3           // scales + 8 * half
        lsl     x16, x12, #8
        add     x16, sp, x16                    // v + 128 * half (int16)
        mov     x17, #0                         // l
4:
        ldrb    w4, [x13, x17]                  // ql[l]
        add     x7, x13, x17
        ldrb    w5, [x7, #32]                   // ql[l + 32]
        ldrb    w6, [x14, x17]                  // qh[l]
        lsr     x7, x17, #4                     // is
        add     x7, x15, x7                     // &scale[is]
        add     x2, x16, x17, lsl #1            // &v[l]
        and     w8, w4, #15                     // strand 0
        and     w3, w6, #3
        orr     w8, w8, w3, lsl #4
        sub     w8, w8, #32
        ldrsb   w3, [x7]
        mul     w8, w8, w3
        strh    w8, [x2]
        and     w8, w5, #15                     // strand 1
        ubfx    w3, w6, #2, #2
        orr     w8, w8, w3, lsl #4
        sub     w8, w8, #32
        ldrsb   w3, [x7, #2]
        mul     w8, w8, w3
        strh    w8, [x2, #64]
        lsr     w8, w4, #4                      // strand 2
        ubfx    w3, w6, #4, #2
        orr     w8, w8, w3, lsl #4
        sub     w8, w8, #32
        ldrsb   w3, [x7, #4]
        mul     w8, w8, w3
        strh    w8, [x2, #128]
        lsr     w8, w5, #4                      // strand 3
        lsr     w3, w6, #6
        orr     w8, w8, w3, lsl #4
        sub     w8, w8, #32
        ldrsb   w3, [x7, #6]
        mul     w8, w8, w3
        strh    w8, [x2, #192]
        add     x17, x17, #1
        cmp     x17, #32
        b.lo    4b
        add     x12, x12, #1
        cmp     x12, #2
        b.lo    3b
        // eight blocks of 32
        ldrh    w4, [x0, #208]
        fmov    s0, w4
        fcvt    s0, h0                          // d
        mov     w4, #127
        ucvtf   s2, w4
        mov     x12, #0                         // block
        mov     x13, sp
5:
        mov     w14, #0                         // m
        mov     x15, #0
6:
        ldrsh   w16, [x13, x15, lsl #1]
        cmp     w16, #0
        cneg    w16, w16, lt
        cmp     w16, w14
        csel    w14, w16, w14, hi
        add     x15, x15, #1
        cmp     x15, #32
        b.lo    6b
        ucvtf   s1, w14
        fmul    s1, s0, s1
        fdiv    s1, s1, s2
        fcvt    h1, s1
        fmov    w16, s1
        cmp     w14, #0
        csel    w16, wzr, w16, eq
        strh    w16, [x10], #2
        mov     x15, #0
        lsl     w17, w14, #1                    // 2m
7:
        ldrsh   w16, [x13, x15, lsl #1]
        mov     w5, #0
        cbz     w14, 8f
        cmp     w16, #0
        cneg    w4, w16, lt
        mov     w5, #254
        madd    w4, w4, w5, w14                 // 2 * |v| * 127 + m
        udiv    w5, w4, w17
        cmp     w16, #0
        cneg    w5, w5, lt
8:
        strb    w5, [x1], #1
        add     x15, x15, #1
        cmp     x15, #32
        b.lo    7b
        add     x13, x13, #64
        add     x12, x12, #1
        cmp     x12, #8
        b.lo    5b
        add     x0, x0, #210
        subs    x11, x11, #1
        b.ne    2b
        mov     x1, x10
        ldr     x2, [sp, #520]
        subs    x2, x2, #1
        str     x2, [sp, #520]
        b.ne    1b
9:
        add     sp, sp, #544
        ret
        .size gg_q6k_rows, . - gg_q6k_rows

// ----------------------------------------------------------------------------
// int64 gg_tokenizer(void) -> 0, or the error line. The four tables of an
// .asmbin tokenizer section, in one block of their own:
//   byte table      u32[256]: token of each byte value
//   token offsets   u32[vocab + 1] into the token bytes
//   token bytes     the text of every token: a NORMAL token's characters are
//                   the GPT-2 byte alphabet (one character per byte), control
//                   and user-defined tokens are their text, UNUSED entries
//                   are empty
//   merge table     2^19 slots {u64 key = left << 32 | right, u32 merged,
//                   u32 rank}, Fibonacci hash, linear probing, in merge order
// Working memory (given back): the tokens array as it is in the file, a
// pointer per token, the token types, and a hash of token text -> id (the
// first id of a text wins, as a dict built in id order would have it).
// x22 = vocab, x23 = tokens array, x24 = pointers, x25 = types, x26 = hash,
// x27 = token bytes cursor, x28 = token.
// ----------------------------------------------------------------------------
        .type gg_tokenizer, %function
gg_tokenizer:
        GG_ENTER
        ldr     x22, [x19, #CTX_VOCAB_SIZE]
        ldr     x9, [x20, #GG_TT_N]
        cmp     x9, x22
        b.eq    1f
        FAIL    gg_e_toktypes
1:
        // the tables' block: 1024 | (vocab + 1) * 4 | token bytes | merge table
        add     x9, x22, #1
        lsl     x9, x9, #2
        add     x9, x9, #1024 + 63
        and     x9, x9, #~63                    // token bytes at
        ldr     x10, [x20, #GG_TOK_STRB]
        add     x10, x9, x10
        add     x10, x10, #63
        and     x10, x10, #~63                  // merge table at
        mov     x11, #((MODEL_HT_MASK + 1) * 16)
        add     x0, x10, x11
        stp     x9, x10, [sp, #-32]!
        str     x0, [sp, #16]
        mov     x1, #0
        bl      ld_alloc
        cbnz    x0, 2f
        FAIL    gg_e_mem
2:
        ldr     x9, [sp, #16]
        stp     x0, x9, [x21, #LD_TOKBLK]
        ldp     x9, x10, [sp], #32
        str     x0, [x19, #CTX_B2T_PTR]
        add     x11, x0, #1024
        str     x11, [x19, #CTX_TOK_OFFS_PTR]
        add     x11, x0, x9
        str     x11, [x19, #CTX_TOK_BYTES_PTR]
        mov     x27, x11
        add     x11, x0, x10
        str     x11, [x19, #CTX_HT_PTR]
        // working memory: tokens array | vocab * 8 | vocab * 4 | 2^HASH_BITS * 4
        ldp     x9, x10, [x20, #GG_TOK_OFF]
        ldr     x11, [x20, #GG_TOK_END]
        sub     x11, x11, x9                    // bytes of the tokens array
        add     x11, x11, #15
        and     x11, x11, #~15
        str     x11, [sp, #-16]!
        add     x0, x11, x22, lsl #3
        add     x0, x0, x22, lsl #2
        mov     x12, #(4 << HASH_BITS)
        add     x0, x0, x12
        str     x0, [sp, #8]
        mov     x1, #0
        bl      ld_alloc
        cbnz    x0, 3f
        FAIL    gg_e_mem
3:
        ldp     x11, x9, [sp], #16
        stp     x0, x9, [x21, #LD_TMP]
        mov     x23, x0
        add     x24, x23, x11
        add     x25, x24, x22, lsl #3
        add     x26, x25, x22, lsl #2
        mov     x0, x26                         // empty hash
        mov     x1, #(4 << HASH_BITS)
4:
        stp     xzr, xzr, [x0], #16
        subs    x1, x1, #16
        b.ne    4b
        ldr     x0, [x20, #GG_TOK_OFF]
        ldr     x1, [x20, #GG_TOK_END]
        sub     x1, x1, x0
        mov     x2, x23
        bl      ld_read
        cbz     x0, 5f
        FAIL    gg_e_read
5:
        ldr     x0, [x20, #GG_TT_OFF]
        lsl     x1, x22, #2
        mov     x2, x25
        bl      ld_read
        cbz     x0, 6f
        FAIL    gg_e_read
6:
        // ---- every token: its text into the token bytes, its string into the hash ----
        mov     x28, #0
        mov     x21, x23                        // cursor in the tokens array
.Ltk:
        ldr     x9, [x21]                       // length (checked when the array was walked)
        str     x21, [x24, x28, lsl #3]
        add     x10, x21, #8                    // string
        ldr     x11, [x19, #CTX_TOK_BYTES_PTR]
        sub     x11, x27, x11
        ldr     x12, [x19, #CTX_TOK_OFFS_PTR]
        str     w11, [x12, x28, lsl #2]
        ldr     w13, [x25, x28, lsl #2]         // type
        cmp     w13, #TOK_UNUSED
        b.eq    .Ltk_hash
        cmp     w13, #TOK_NORMAL
        b.eq    .Ltk_bpe
        mov     x14, x9                         // control, user-defined: the text as it is
7:
        cbz     x14, .Ltk_hash
        ldrb    w15, [x10], #1
        strb    w15, [x27], #1
        sub     x14, x14, #1
        b       7b
.Ltk_bpe:
        add     x14, x10, x9                    // end
8:
        cmp     x10, x14
        b.hs    .Ltk_hash
        ldrb    w15, [x10], #1                  // one UTF-8 character -> code point
        cmp     w15, #0x80
        b.lo    9f
        and     w16, w15, #0xE0
        cmp     w16, #0xC0
        b.ne    .Ltk_notbpe                     // the alphabet ends at U+0143: two bytes at most
        cmp     x10, x14
        b.hs    .Ltk_notbpe
        ldrb    w16, [x10], #1
        and     w17, w16, #0xC0
        cmp     w17, #0x80
        b.ne    .Ltk_notbpe
        and     w15, w15, #0x1F
        and     w16, w16, #0x3F
        orr     w15, w16, w15, lsl #6
        cmp     w15, #0x100
        b.lo    9f
        sub     w16, w15, #0x100                // 0x100 .. 0x120: bytes 0 .. 0x20
        cmp     w15, #0x120
        b.ls    10f
        sub     w16, w15, #0x121 - 0x7F         // 0x121 .. 0x142: bytes 0x7F .. 0xA0
        cmp     w15, #0x142
        b.ls    10f
        mov     w16, #0xAD                      // 0x143: byte 0xAD
        cmp     w15, #0x143
        b.eq    10f
.Ltk_notbpe:
        FAIL    gg_e_notbpe
9:
        mov     w16, w15
10:
        strb    w16, [x27], #1
        b       8b
.Ltk_hash:
        add     x0, x21, #8
        mov     x1, x9
        mov     x2, #0
        mov     x3, #0
        bl      gg_lookup                       // -> x0 = id or -1, x1 = the free slot
        tbz     x0, #63, 11f                    // a text seen before keeps its first id
        add     w9, w28, #1
        str     w9, [x1]
11:
        ldr     x9, [x21]
        add     x21, x21, #8
        add     x21, x21, x9
        add     x28, x28, #1
        cmp     x28, x22
        b.lo    .Ltk
        ldr     x11, [x19, #CTX_TOK_BYTES_PTR]
        sub     x11, x27, x11
        ldr     x12, [x19, #CTX_TOK_OFFS_PTR]
        str     w11, [x12, x22, lsl #2]

        // ---- byte table: the token whose text is the character of byte b ----
        mov     x28, #0
.Lb2t:
        mov     w9, w28                         // character of the byte: itself if printable,
        sub     w10, w28, #0x21                 // else 0x100 + its rank among the others
        cmp     w10, #0x7E - 0x21
        b.ls    13f
        sub     w10, w28, #0xA1
        cmp     w10, #0xAC - 0xA1
        b.ls    13f
        cmp     w28, #0xAE
        b.hs    13f
        add     w9, w28, #0x100                 // 0 .. 0x20
        cmp     w28, #0x20
        b.ls    13f
        add     w9, w28, #0x121 - 0x7F          // 0x7F .. 0xA0
        cmp     w28, #0xA0
        b.ls    13f
        mov     w9, #0x143                      // 0xAD
13:
        sub     sp, sp, #16
        cmp     w9, #0x80
        b.hs    14f
        strb    w9, [sp]
        mov     x1, #1
        b       15f
14:
        lsr     w10, w9, #6
        orr     w10, w10, #0xC0
        strb    w10, [sp]
        and     w10, w9, #0x3F
        orr     w10, w10, #0x80
        strb    w10, [sp, #1]
        mov     x1, #2
15:
        mov     x0, sp
        mov     x2, #0
        mov     x3, #0
        bl      gg_lookup
        add     sp, sp, #16
        tbz     x0, #63, 16f
        FAIL    gg_e_nobyte
16:
        ldr     x9, [x19, #CTX_B2T_PTR]
        str     w0, [x9, x28, lsl #2]
        add     x28, x28, #1
        cmp     x28, #256
        b.lo    .Lb2t

        // ---- merge table ----
        ldr     x9, [x19, #CTX_HT_PTR]
        mov     x10, #(MODEL_HT_MASK + 1)
        mov     x11, #0xFFFFFFFF00000000        // merged 0, rank empty
17:
        stp     xzr, x11, [x9], #16
        subs    x10, x10, #1
        b.ne    17b
        ldp     x9, x28, [x20, #GG_MG_OFF]
        str     x9, [x20, #GG_POS]
        mov     x10, #((MODEL_HT_MASK + 1) / 2) // half full at most: probing stays short
        cmp     x28, x10
        b.ls    18f
        FAIL    gg_e_merges
18:
        mov     x21, #0                         // rank
.Lmg:
        cmp     x21, x28
        b.hs    .Lmg_done
        bl      gg_str                          // "left right"
        mov     x9, #0
19:
        cmp     x9, x1
        b.hs    .Lmg_bad
        ldrb    w10, [x0, x9]
        cmp     w10, #' '
        b.eq    20f
        add     x9, x9, #1
        b       19b
20:
        sub     sp, sp, #48
        stp     x0, x9, [sp]                    // left, its length
        add     x10, x0, x9
        add     x10, x10, #1
        sub     x11, x1, x9
        sub     x11, x11, #1
        stp     x10, x11, [sp, #16]             // right, its length
        mov     x1, x9
        mov     x2, #0
        mov     x3, #0
        bl      gg_lookup
        tbnz    x0, #63, .Lmg_bad
        str     x0, [sp, #32]
        ldp     x0, x1, [sp, #16]
        mov     x2, #0
        mov     x3, #0
        bl      gg_lookup
        tbnz    x0, #63, .Lmg_bad
        str     x0, [sp, #40]
        ldp     x0, x1, [sp]
        ldp     x2, x3, [sp, #16]
        bl      gg_lookup                       // the two joined
        tbnz    x0, #63, .Lmg_bad
        ldp     x9, x10, [sp, #32]
        add     sp, sp, #48
        orr     x9, x10, x9, lsl #32            // key
        movz    x10, #(FIB_MULT_64 & 0xFFFF)
        movk    x10, #((FIB_MULT_64 >> 16) & 0xFFFF), lsl #16
        movk    x10, #((FIB_MULT_64 >> 32) & 0xFFFF), lsl #32
        movk    x10, #((FIB_MULT_64 >> 48) & 0xFFFF), lsl #48
        mul     x10, x9, x10
        lsr     x10, x10, #HT_SHIFT
        ldr     x11, [x19, #CTX_HT_PTR]
21:
        add     x12, x11, x10, lsl #4
        ldr     w13, [x12, #HT_RANK]
        cmn     w13, #1
        b.eq    22f
        add     x10, x10, #1
        and     x10, x10, #MODEL_HT_MASK
        b       21b
22:
        str     x9, [x12, #HT_KEY]
        str     w0, [x12, #HT_MERGED]
        str     w21, [x12, #HT_RANK]
        add     x21, x21, #1
        b       .Lmg
.Lmg_bad:
        FAIL    gg_e_merge
.Lmg_done:
        // ---- the ids the engine has built in must be these tokens (Qwen3;
        // the ids of a Qwen3.5 file are where gg_parse found the texts) ----
        ldr     x9, [x19, #CTX_VERSION]
        cmp     x9, #ASMBIN_VERSION_V3
        b.eq    25f
        ADDR    x21, gg_specials
23:
        ldr     w9, [x21], #4
        cbz     w9, 25f
        cmp     x9, x22
        b.hs    24f
        ldr     x12, [x19, #CTX_TOK_OFFS_PTR]
        add     x12, x12, x9, lsl #2
        ldp     w10, w11, [x12]
        ldr     x0, [x19, #CTX_TOK_BYTES_PTR]
        add     x0, x0, x10
        sub     x1, x11, x10
        str     x1, [sp, #-16]!
        str     x0, [sp, #8]
        mov     x0, x21
        bl      gg_strlen
        mov     x3, x0
        mov     x2, x21
        add     x21, x21, x0
        add     x21, x21, #4                    // past the NUL, to the next 4-byte boundary
        and     x21, x21, #~3
        ldp     x1, x0, [sp], #16
        bl      gg_eq
        cbnz    x0, 23b
24:
        FAIL    gg_e_specials
25:
        ADDR    x21, g_ld
        ldp     x0, x1, [x21, #LD_TMP]
        stp     xzr, xzr, [x21, #LD_TMP]
        bl      ld_free
        b       gg_ok
        .size gg_tokenizer, . - gg_tokenizer

// ----------------------------------------------------------------------------
// gg_lookup(x0 a, x1 length, x2 b, x3 length) -> x0 = id of the token whose
// string in the file is a followed by b, or -1; x1 = the hash slot where the
// search ended (free when the result is -1). x24 = token pointers, x26 =
// hash (the caller's). Clobbers x2-x17.
// ----------------------------------------------------------------------------
gg_lookup:
        mov     x4, x0
        mov     x5, x1
        mov     x6, x2
        mov     x7, x3
        movz    x13, #0x2325
        movk    x13, #0x8422, lsl #16
        movk    x13, #0x9ce4, lsl #32
        movk    x13, #0xcbf2, lsl #48
        movz    x9, #0x01b3
        movk    x9, #0x0100, lsl #32
        mov     x10, x4
        mov     x11, x5
1:
        cbz     x11, 2f
        ldrb    w12, [x10], #1
        eor     x13, x13, x12
        mul     x13, x13, x9
        sub     x11, x11, #1
        b       1b
2:
        mov     x10, x6
        mov     x11, x7
3:
        cbz     x11, 4f
        ldrb    w12, [x10], #1
        eor     x13, x13, x12
        mul     x13, x13, x9
        sub     x11, x11, #1
        b       3b
4:
        eor     x13, x13, x13, lsr #32
        and     x13, x13, #((1 << HASH_BITS) - 1)
        add     x14, x5, x7                     // length looked for
5:
        add     x1, x26, x13, lsl #2
        ldr     w15, [x1]
        cbz     w15, 9f
        sub     w15, w15, #1
        ldr     x16, [x24, x15, lsl #3]         // candidate: length, then bytes
        ldr     x17, [x16], #8
        cmp     x17, x14
        b.ne    8f
        mov     x10, x4
        mov     x11, x5
6:
        cbz     x11, 7f
        ldrb    w12, [x10], #1
        ldrb    w9, [x16], #1
        sub     x11, x11, #1
        cmp     w12, w9
        b.eq    6b
        b       8f
7:
        mov     x10, x6
        mov     x11, x7
71:
        cbz     x11, 72f
        ldrb    w12, [x10], #1
        ldrb    w9, [x16], #1
        sub     x11, x11, #1
        cmp     w12, w9
        b.eq    71b
        b       8f
72:
        mov     x0, x15
        ret
8:
        add     x13, x13, #1
        and     x13, x13, #((1 << HASH_BITS) - 1)
        b       5b
9:
        mov     x0, #-1
        ret

        .section .rodata
gg_scalar_size: .byte   1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8
// offsets in g_gg of the header's dim, hidden_dim, n_layers, n_heads, n_kv_heads, head_dim
gg_hdr_fields:  .byte   GG_EMB, GG_FF, GG_BLOCKS, GG_HEADS, GG_HEADS_KV, GG_KEY_LEN
gg_s_qwen35:    .ascii  "qwen35"
gg_s_gpt2:      .ascii  "gpt2"
gg_n_emb:       .asciz  "token_embd.weight"
gg_n_onorm:     .asciz  "output_norm.weight"
gg_n_output:    .asciz  "output.weight"
gg_k0:          .asciz  "general.architecture"
gg_k1:          .asciz  "qwen3.block_count"
gg_k2:          .asciz  "qwen3.context_length"
gg_k3:          .asciz  "qwen3.embedding_length"
gg_k4:          .asciz  "qwen3.feed_forward_length"
gg_k5:          .asciz  "qwen3.attention.head_count"
gg_k6:          .asciz  "qwen3.attention.head_count_kv"
gg_k7:          .asciz  "qwen3.attention.key_length"
gg_k8:          .asciz  "qwen3.attention.layer_norm_rms_epsilon"
gg_k9:          .asciz  "qwen3.rope.freq_base"
gg_k10:         .asciz  "tokenizer.ggml.model"
gg_k11:         .asciz  "tokenizer.ggml.tokens"
gg_k12:         .asciz  "tokenizer.ggml.token_type"
gg_k13:         .asciz  "tokenizer.ggml.merges"
gg_k14:         .asciz  "tokenizer.chat_template"
gg_k15:         .asciz  "general.alignment"
gg_k16:         .asciz  "qwen35.ssm.conv_kernel"
gg_k17:         .asciz  "qwen35.ssm.state_size"
gg_k18:         .asciz  "qwen35.ssm.group_count"
gg_k19:         .asciz  "qwen35.ssm.time_step_rank"
gg_k20:         .asciz  "qwen35.ssm.inner_size"
gg_k21:         .asciz  "qwen35.full_attention_interval"
gg_k22:         .asciz  "qwen35.rope.dimension_count"
gg_k23:         .asciz  "qwen35.block_count"            // keys 1..9 of a Qwen3.5 file
gg_k24:         .asciz  "qwen35.context_length"
gg_k25:         .asciz  "qwen35.embedding_length"
gg_k26:         .asciz  "qwen35.feed_forward_length"
gg_k27:         .asciz  "qwen35.attention.head_count"
gg_k28:         .asciz  "qwen35.attention.head_count_kv"
gg_k29:         .asciz  "qwen35.attention.key_length"
gg_k30:         .asciz  "qwen35.attention.layer_norm_rms_epsilon"
gg_k31:         .asciz  "qwen35.rope.freq_base"
// texts of the template tokens of a Qwen3.5 file, in the order of the v3
// header fields: 16 bytes each, the length first
        .balign 16
gg_spec_texts:
        .byte   13
        .ascii  "<|endoftext|>"
        .balign 16
        .byte   12
        .ascii  "<|im_start|>"
        .balign 16
        .byte   10
        .ascii  "<|im_end|>"
        .balign 16
        .byte   7
        .ascii  "<think>"
        .balign 16
        .byte   8
        .ascii  "</think>"
        .balign 16
        .byte   4
        .ascii  "user"
        .balign 16
        .byte   9
        .ascii  "assistant"
        .balign 16
        .byte   2, 0xC4, 0x8A                   // "\n" in the byte-level BPE alphabet (U+010A)
        .balign 16
        .byte   4, 0xC4, 0x8A, 0xC4, 0x8A       // "\n\n"
        .balign 16
gg_x0:          .asciz  "attn_norm.weight"
gg_x1:          .asciz  "attn_q_norm.weight"
gg_x2:          .asciz  "attn_k_norm.weight"
gg_x3:          .asciz  "ffn_norm.weight"
gg_x4:          .asciz  "attn_q.weight"
gg_x5:          .asciz  "attn_k.weight"
gg_x6:          .asciz  "attn_v.weight"
gg_x7:          .asciz  "attn_output.weight"
gg_x8:          .asciz  "ffn_gate.weight"
gg_x9:          .asciz  "ffn_up.weight"
gg_x10:         .asciz  "ffn_down.weight"
gg_x11:         .asciz  "post_attention_norm.weight"    // from here on: Qwen3.5
gg_x12:         .asciz  "attn_qkv.weight"
gg_x13:         .asciz  "attn_gate.weight"
gg_x14:         .asciz  "ssm_out.weight"
gg_x15:         .asciz  "ssm_conv1d.weight"
gg_x16:         .asciz  "ssm_a"
gg_x17:         .asciz  "ssm_dt.bias"
gg_x18:         .asciz  "ssm_norm.weight"
gg_x19:         .asciz  "ssm_beta.weight"
gg_x20:         .asciz  "ssm_alpha.weight"
// GGUF tensor type numbers and names (for the refusal line); 0xFF ends the list
gg_type_names:
        .byte   0
        .asciz  "F32"
        .byte   1
        .asciz  "F16"
        .byte   2
        .asciz  "Q4_0"
        .byte   3
        .asciz  "Q4_1"
        .byte   6
        .asciz  "Q5_0"
        .byte   7
        .asciz  "Q5_1"
        .byte   8
        .asciz  "Q8_0"
        .byte   10
        .asciz  "Q2_K"
        .byte   11
        .asciz  "Q3_K"
        .byte   12
        .asciz  "Q4_K"
        .byte   13
        .asciz  "Q5_K"
        .byte   14
        .asciz  "Q6_K"
        .byte   30
        .asciz  "BF16"
        .byte   0xFF
gg_m_key1:      .asciz  "error: GGUF metadata key "
gg_m_key2:      .asciz  " is missing or has an unexpected type"
gg_m_tensor:    .asciz  "error: GGUF tensor "
gg_m_missing:   .asciz  " is missing"
gg_m_shape:     .asciz  " does not have the shape the model's dimensions give"
gg_m_type:      .asciz  " has type "
gg_m_type2:     .asciz  ", which is not supported\n"
gg_e_meta:      .asciz  "error: GGUF metadata is malformed, or the file ends inside it\n"
gg_e_read:      .asciz  "error: cannot read the model file\n"
gg_e_mem:       .asciz  "error: not enough memory for the model\n"
gg_e_untied:    .asciz  "error: model stores an untied lm_head (output.weight), which is not supported\n"
gg_e_arch:      .asciz  "error: not a Qwen3 or Qwen3.5 GGUF file (general.architecture is not qwen3 or qwen35)\n"
gg_e_tokmodel:  .asciz  "error: GGUF tokenizer is not byte-level BPE (tokenizer.ggml.model is not gpt2)\n"
gg_e_template:  .asciz  "error: the chat template in the GGUF file is not a known Qwen template\n"
gg_e_toktypes:  .asciz  "error: GGUF tokenizer: token types and tokens differ in number\n"
gg_e_mixed:     .asciz  "error: GGUF tensors that the engine runs as one matrix (attn_q with attn_k, ffn_gate with ffn_up) have different types\n"
gg_e_embq4:     .asciz  "error: GGUF tensor token_embd.weight has type Q4_K, which is not supported for the embedding\n"
gg_e_notbpe:    .asciz  "error: GGUF tokenizer: a token is not text of the byte-level BPE alphabet\n"
gg_e_nobyte:    .asciz  "error: GGUF tokenizer: a byte value has no token\n"
gg_e_merges:    .asciz  "error: GGUF tokenizer: more merges than the merge table holds\n"
gg_e_merge:     .asciz  "error: GGUF tokenizer: a merge names a token that is not in the vocabulary\n"
gg_e_specials35: .asciz "error: GGUF tokenizer: a token the Qwen chat template needs is not in the vocabulary\n"
gg_e_q35q4:     .asciz  "error: Q4_K tensors in a Qwen3.5 GGUF file are not supported\n"
gg_e_fmat:      .asciz  "error: GGUF tensors ssm_alpha and ssm_beta must be F32 or Q8_0\n"
gg_e_specials:  .asciz  "error: GGUF tokenizer: the Qwen special tokens are not at the ids the engine uses\n"
        .balign 8
gg_keys:        .quad   gg_k0, gg_k1, gg_k2, gg_k3, gg_k4, gg_k5, gg_k6, gg_k7, gg_k8, gg_k9
                .quad   gg_k10, gg_k11, gg_k12, gg_k13, gg_k14, gg_k15, gg_k16, gg_k17, gg_k18, gg_k19
                .quad   gg_k20, gg_k21, gg_k22, gg_k23, gg_k24, gg_k25, gg_k26, gg_k27, gg_k28, gg_k29
                .quad   gg_k30, gg_k31, 0
gg_suffixes:    .quad   gg_x0, gg_x1, gg_x2, gg_x3, gg_x4, gg_x5, gg_x6, gg_x7, gg_x8, gg_x9, gg_x10
                .quad   gg_x11, gg_x12, gg_x13, gg_x14, gg_x15, gg_x16, gg_x17, gg_x18, gg_x19, gg_x20, 0
// FNV-1a (64 bit) of the chat templates the built-in template stands for
gg_templates:
        .quad   0x25c53352722a3ce6              // Qwen3 (Qwen/Qwen3-0.6B-GGUF, 4100 bytes)
        .quad   0x16df8fc8bc7d0164              // Qwen3 as Unsloth's GGUF files carry it (4761 bytes):
                                                // the same output, tool-call loop and splits reworded
        .quad   0
gg_templates35:
        .quad   0xec78de75eacfb478              // Qwen3.5 as Unsloth's GGUF files carry it (7816 bytes)
        .quad   0
        .balign 4
// token ids the engine has built in, and the text each must have
gg_specials:
        .word   TOK_ENDOFTEXT
        .asciz  "<|endoftext|>"
        .balign 4
        .word   TOK_IM_START
        .asciz  "<|im_start|>"
        .balign 4
        .word   TOK_IM_END
        .asciz  "<|im_end|>"
        .balign 4
        .word   TOK_THINK_START
        .asciz  "<think>"
        .balign 4
        .word   TOK_THINK_END
        .asciz  "</think>"
        .balign 4
        .word   TOK_USER
        .asciz  "user"
        .balign 4
        .word   TOK_ASSISTANT
        .asciz  "assistant"
        .balign 4
        .word   TOK_NL
        .asciz  "\n"
        .balign 4
        .word   TOK_NL2
        .asciz  "\n\n"
        .balign 4
        .word   0

        .bss
        .balign 16
g_gg:
        .skip   GG_SIZE
gg_name:
        .skip   64
        .balign 16
gg_tens:
        .skip   TN_COUNT * TN_SIZE
gg_tens_end:
