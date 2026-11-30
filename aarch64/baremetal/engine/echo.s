// ============================================================================
// echo.s -- a model-free engine: the smallest implementation of the engine
// interface (docs/BAREMETAL.md), written directly against the platform services.
// It answers with the last message in upper case, 16 bytes per "token".
// The conversion runs through plat_parallel_for, so booting this engine
// exercises the platform, the HTTP path and the core pool without any model.
// Build with BM_ENGINE=echo.
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .equ    PIECE,          16
        .equ    CHUNK,          256             // bytes per parallel-for index
        .equ    BUF_SIZE,       262144
        .equ    CHECK_N,        1000

        .text
        .global engine_load, engine_init, engine_info, engine_generate

// engine_load(x0 = plat_env) -> LOAD_WHOLE: no model here; a payload file, if
// there is one, arrives whole in ENV_PAYLOAD as before.
        .type engine_load, %function
engine_load:
        mov     x0, #LOAD_WHOLE
        ret
        .size engine_load, . - engine_load

// engine_init(x0 = plat_env) -> 0. Checks the pool: CHECK_N indices, each
// adding its number to one sum, must give CHECK_N * (CHECK_N - 1) / 2.
        .type engine_init, %function
engine_init:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     x0, #BUF_SIZE
        bl      plat_alloc
        cbz     x0, 8f
        STG     x0, g_buf
        STG     xzr, g_sum
        ADRL    x0, check_fn
        mov     x1, #0
        mov     x2, #CHECK_N
        bl      plat_parallel_for
        LDG     x9, g_sum
        ldr     x10, =CHECK_N * (CHECK_N - 1) / 2
        cmp     x9, x10
        b.ne    8f
        mov     x0, #0
        b       9f
8:      mov     x0, #-1
9:      ldp     x29, x30, [sp], #16
        ret
        .size engine_init, . - engine_init
        .ltorg

// (arg, index, worker)
check_fn:
        ADRL    x9, g_sum
        ldaddal x1, x10, [x9]
        ret

        .type engine_info, %function
engine_info:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
        ADRL    x9, s_name
        str     x9, [x19, #EI_NAME]
        mov     x9, #BUF_SIZE
        str     x9, [x19, #EI_CTX]
        mov     x9, #32768
        str     x9, [x19, #EI_MAX_TOKENS]
        bl      plat_ncpus
        str     x0, [x19, #EI_THREADS]
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size engine_info, . - engine_info

// engine_generate(x0 = gen_req) -> GEN_*
        .type engine_generate, %function
engine_generate:
        ENTER
        mov     x19, x0
        ldr     x9, [x19, #GR_NMSG]
        cbnz    x9, 1f
        mov     x0, #GEN_BAD_REQUEST
        str     xzr, [x19, #GR_ERRMSG]
        b       9f
1:      ldr     x10, [x19, #GR_MSGS]
        sub     x9, x9, #1
        mov     x11, #MSG_SIZE
        madd    x10, x9, x11, x10
        ldp     x20, x21, [x10, #MSG_TEXT]      // last message
        cmp     x21, #BUF_SIZE
        b.ls    2f
        mov     x0, #GEN_TOO_LONG
        b       9f
2:      STG     x20, g_src
        STG     x21, g_len
        ADRL    x0, upper_fn
        mov     x1, #0
        add     x2, x21, #CHUNK - 1
        lsr     x2, x2, #8
        bl      plat_parallel_for
        LDG     x22, g_buf
        mov     x23, #0                         // bytes emitted
        mov     x24, #0                         // pieces
        ldr     x25, [x19, #GR_MAX_TOKENS]
        mov     x26, #GS_STOP
3:      cmp     x23, x21
        b.hs    6f
        mov     x26, #GS_LENGTH
        cmp     x24, x25
        b.hs    6f
        mov     x26, #GS_STOP
        ldr     x9, [x19, #GR_POLL]
        cbz     x9, 4f
        ldr     x0, [x19, #GR_CTX]
        blr     x9
        cbnz    x0, 5f
4:      sub     x2, x21, x23
        mov     x9, #PIECE
        cmp     x2, x9
        csel    x2, x2, x9, lo
        mov     x27, x2
        ldr     x0, [x19, #GR_CTX]
        add     x1, x22, x23
        ldr     x9, [x19, #GR_EMIT]
        blr     x9
        add     x23, x23, x27
        add     x24, x24, #1
        cbz     x0, 3b
5:      mov     x26, #GS_CANCELLED
6:      str     x26, [x19, #GR_STOP]
        str     x21, [x19, #GR_NPROMPT]
        str     x24, [x19, #GR_NGEN]
        str     xzr, [x19, #GR_PREFILL_NS]
        str     xzr, [x19, #GR_DECODE_NS]
        mov     x0, #GEN_OK
9:      LEAVE
        .size engine_generate, . - engine_generate

// (arg, index, worker): upper-case CHUNK bytes of the source into the buffer
upper_fn:
        LDG     x9, g_src
        LDG     x10, g_len
        LDG     x11, g_buf
        lsl     x12, x1, #8
        add     x13, x12, #CHUNK
        cmp     x13, x10
        csel    x13, x13, x10, lo
1:      cmp     x12, x13
        b.hs    2f
        ldrb    w14, [x9, x12]
        sub     w15, w14, #'a'
        cmp     w15, #25
        sub     w15, w14, #32
        csel    w14, w15, w14, ls
        strb    w14, [x11, x12]
        add     x12, x12, #1
        b       1b
2:      ret

        .section .rodata
s_name: .asciz "echo"

        .bss
        .balign 8
g_buf:  .quad 0
g_sum:  .quad 0
g_src:  .quad 0
g_len:  .quad 0
