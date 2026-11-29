// ============================================================================
// main.s -- AArch64 port of 01-qwen3-inference/main.asm (FAST_Q8=1).
// Pure A64 Linux ELF entrypoint (_start), CLI and generation loop.
//
// Zero libc, zero libm, zero dynamic libraries. Same CLI flags, same --chat
// REPL and byte-identical stdout/stderr as the x86 binary, except:
//   - the usage banner names the architecture ("pure AArch64 NEON");
//   - a startup CPU feature check (AT_HWCAP: ASIMDDP + ATOMICS) that prints
//     msg_err_cpu and exits 4 on CPUs lacking dotprod or LSE.
//   - default -t (no -t flag) is the number of CPUs in the affinity mask
//     (tp_default_threads), not 32; the usage line for -t says so.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "constants.inc"

        // AT_HWCAP (include/uapi/linux/auxvec.h) and the arm64 bits we need
        // (arch/arm64/include/uapi/asm/hwcap.h: HWCAP_ATOMICS = 1 << 8,
        //  HWCAP_ASIMDDP = 1 << 20).
        .equ    AT_NULL,        0
        .equ    AT_HWCAP,       16
        .equ    HWCAP_ATOMICS_BIT, 8
        .equ    HWCAP_ASIMDDP_BIT, 20
        .equ    EXIT_CPU,       4

        .text
        .global _start

.macro  ADDR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm

// x0 = fd, write NUL-terminated string at sym
.macro  PUTS fd, sym
        mov     x0, #\fd
        ADDR    x1, \sym
        bl      write_cstr
.endm

// store 64-bit / 32-bit value reg into global sym (x9 scratch)
.macro  STQ reg, sym
        adrp    x9, \sym
        str     \reg, [x9, :lo12:\sym]
.endm
.macro  LDQ reg, sym
        adrp    x9, \sym
        ldr     \reg, [x9, :lo12:\sym]
.endm

// if (str_eq(x22, flag) == 0) goto next
.macro  FLAG sym, next
        mov     x0, x22
        ADDR    x1, \sym
        bl      str_eq
        cbz     x0, \next
.endm

// ++idx; if idx >= argc goto usage; x0 = argv[idx]
.macro  NEXTARG
        add     x21, x21, #1
        cmp     x21, x19
        b.hs    .Lusage
        ldr     x0, [x20, x21, lsl #3]
.endm

_start:
        // Linux AArch64 initial stack: [sp] = argc, [sp+8] = argv[0], ...,
        // NULL, envp..., NULL, auxv pairs. sp is 16-byte aligned at entry.
        ldr     x19, [sp]                       // argc
        add     x20, sp, #8                     // argv

        // ---- CPU feature check: walk past argv and envp to the auxv ----
        add     x9, x20, x19, lsl #3
        add     x9, x9, #8                      // envp
1:
        ldr     x10, [x9], #8
        cbnz    x10, 1b                         // x9 -> auxv
        mov     x11, #0                         // hwcap (0 if absent)
2:
        ldp     x10, x12, [x9], #16
        cbz     x10, 3f                         // AT_NULL
        cmp     x10, #AT_HWCAP
        b.ne    2b
        mov     x11, x12
3:
        tbz     x11, #HWCAP_ASIMDDP_BIT, .Lerr_cpu
        tbz     x11, #HWCAP_ATOMICS_BIT, .Lerr_cpu

        // ---- default CLI options ----
        STQ     xzr, opt_model
        ADDR    x10, def_prompt
        STQ     x10, opt_prompt
        mov     x10, #128
        STQ     x10, opt_max_tok
        // A64 default -t: CPUs in the affinity mask, clamped to [1, MAX_THREADS]
        // (x86 hard-codes 32). Intentional difference, see DESIGN.md.
        bl      tp_default_threads
        STQ     x0, opt_threads
        mov     x10, #2048
        STQ     x10, opt_ctx_len
        STQ     wzr, opt_think
        STQ     wzr, opt_raw
        STQ     wzr, opt_chat
        STQ     wzr, opt_has_prompt
        STQ     wzr, opt_print_toks
        STQ     xzr, g_chat_pos
        STQ     xzr, opt_tokens_csv
        STQ     xzr, opt_dump_logits
        STQ     wzr, opt_temp                   // 0.0f = greedy argmax
        movz    w10, #0x3333
        movk    w10, #0x3F73, lsl #16           // 0.95f
        STQ     w10, opt_topp
        mov     x10, #42
        STQ     x10, opt_rng

        // ---- parse argv[1 .. argc-1] ----
        mov     x21, #1
.Larg_lp:
        cmp     x21, x19
        b.hs    .Largs_done
        ldr     x22, [x20, x21, lsl #3]         // arg

        FLAG    flg_m, .Lchk_p
        NEXTARG
        STQ     x0, opt_model
        b       .Larg_next
.Lchk_p:
        FLAG    flg_p, .Lchk_n
        NEXTARG
        STQ     x0, opt_prompt
        mov     w10, #1
        STQ     w10, opt_has_prompt
        b       .Larg_next
.Lchk_n:
        FLAG    flg_n, .Lchk_t
        NEXTARG
        bl      parse_u64
        STQ     x0, opt_max_tok
        b       .Larg_next
.Lchk_t:
        FLAG    flg_t, .Lchk_c
        NEXTARG
        bl      parse_u64
        STQ     x0, opt_threads
        b       .Larg_next
.Lchk_c:
        FLAG    flg_c, .Lchk_think
        NEXTARG
        bl      parse_u64
        STQ     x0, opt_ctx_len
        b       .Larg_next
.Lchk_think:
        FLAG    flg_think, .Lchk_raw
        mov     w10, #1
        STQ     w10, opt_think
        b       .Larg_next
.Lchk_raw:
        FLAG    flg_raw, .Lchk_tokens
        mov     w10, #1
        STQ     w10, opt_raw
        b       .Larg_next
.Lchk_tokens:
        FLAG    flg_tokens, .Lchk_temp
        NEXTARG
        STQ     x0, opt_tokens_csv
        b       .Larg_next
.Lchk_temp:
        FLAG    flg_temp, .Lchk_topp
        NEXTARG
        bl      parse_f32
        STQ     s0, opt_temp
        b       .Larg_next
.Lchk_topp:
        FLAG    flg_topp, .Lchk_seed
        NEXTARG
        bl      parse_f32
        STQ     s0, opt_topp
        b       .Larg_next
.Lchk_seed:
        FLAG    flg_seed, .Lchk_dump
        NEXTARG
        bl      parse_u64
        cbnz    x0, 4f
        mov     x0, #1                          // xorshift64* state must be non-zero
4:
        STQ     x0, opt_rng
        b       .Larg_next
.Lchk_dump:
        FLAG    flg_dump, .Lchk_ptoks
        NEXTARG
        STQ     x0, opt_dump_logits
        b       .Larg_next
.Lchk_ptoks:
        FLAG    flg_ptoks, .Lchk_chat
        mov     w10, #1
        STQ     w10, opt_print_toks
        b       .Larg_next
.Lchk_chat:
        FLAG    flg_chat, .Lchk_help
        mov     w10, #1
        STQ     w10, opt_chat
        b       .Larg_next
.Lchk_help:
        mov     x0, x22
        ADDR    x1, flg_h
        bl      str_eq
        cbnz    x0, .Lusage
        mov     x0, x22
        ADDR    x1, flg_help
        bl      str_eq
        cbnz    x0, .Lusage
.Larg_next:
        add     x21, x21, #1
        b       .Larg_lp

.Largs_done:
        LDQ     x0, opt_model
        cbz     x0, .Lusage

        // Load & mmap model
        LDQ     x1, opt_ctx_len
        bl      model_init
        tbnz    x0, #63, .Lerr_model

        // Start thread pool
        LDQ     x0, opt_threads
        bl      tp_init

        ADDR    x23, g_ctx
        LDQ     w10, opt_chat
        cbnz    w10, .Lenter_chat

        // ====================================================================
        // SINGLE-SHOT MODE
        // ====================================================================
        LDQ     x10, opt_tokens_csv
        cbnz    x10, .Lparse_csv

        LDQ     x0, opt_prompt
        ldr     x1, [x23, #CTX_BUF_PROMPT]
        mov     x2, #MAX_PROMPT_TOKENS
        LDQ     w3, opt_raw
        LDQ     w4, opt_think
        bl      tok_build_chat_prompt
        mov     x19, x0                         // n_prompt
        b       .Lhave_prompt

.Lparse_csv:
        // x10 = csv ptr, x11 = prompt buffer, x19 = count
        ldr     x11, [x23, #CTX_BUF_PROMPT]
        mov     x19, #0
        mov     x14, #10
.Lcsv_lp:
        ldrb    w12, [x10]
        cbz     w12, .Lhave_prompt
        cmp     x19, #MAX_PROMPT_TOKENS
        b.hs    .Lhave_prompt
        mov     x13, #0
.Lcsv_num:
        ldrb    w12, [x10]
        sub     w12, w12, #'0'
        cmp     w12, #9
        b.hi    .Lcsv_sep
        madd    x13, x13, x14, x12              // rax = rax*10 + digit (mod 2^64)
        add     x10, x10, #1
        b       .Lcsv_num
.Lcsv_sep:
        str     w13, [x11, x19, lsl #2]
        add     x19, x19, #1
        ldrb    w12, [x10]
        cmp     w12, #','
        b.ne    .Lcsv_chk_end
        add     x10, x10, #1
        b       .Lcsv_lp
.Lcsv_chk_end:
        cbz     w12, .Lhave_prompt
        add     x10, x10, #1
        b       .Lcsv_lp

.Lhave_prompt:
        cbz     x19, .Lerr_prompt
        mov     x0, x19
        bl      run_tokens
        b       .Lshutdown

        // ====================================================================
        // INTERACTIVE MULTI-TURN CHAT MODE (--chat, raw stdin/stdout)
        // ====================================================================
.Lenter_chat:
        PUTS    2, msg_chat_help

        // -p "..." with --chat: run it as turn 1 and keep its KV-cache
        LDQ     w10, opt_has_prompt
        cbz     w10, .Lchat_loop
        LDQ     x0, opt_prompt
        ldr     x1, [x23, #CTX_BUF_PROMPT]
        mov     x2, #MAX_PROMPT_TOKENS
        LDQ     w3, opt_raw
        LDQ     w4, opt_think
        bl      tok_build_chat_prompt
        cbz     x0, .Lchat_loop
        bl      run_tokens

.Lchat_loop:
        PUTS    2, msg_chat_prompt

        ADDR    x0, g_line_buf
        mov     x1, #4096
        bl      read_stdin_line
        tbnz    x0, #63, .Lshutdown             // EOF / Ctrl-D

        // Trim leading spaces / tabs
        ADDR    x19, g_line_buf
5:
        ldrb    w10, [x19]
        cmp     w10, #' '
        b.eq    6f
        cmp     w10, #9
        b.ne    7f
6:
        add     x19, x19, #1
        b       5b
7:
        mov     x0, x19
        bl      str_len
        cbz     x0, .Lchat_loop                 // empty line
        add     x10, x19, x0
        sub     x10, x10, #1
8:
        cmp     x10, x19
        b.lo    .Lchk_chat_cmd
        ldrb    w11, [x10]
        cmp     w11, #' '
        b.eq    9f
        cmp     w11, #9
        b.ne    .Lchk_chat_cmd
9:
        strb    wzr, [x10]
        sub     x10, x10, #1
        b       8b

.Lchk_chat_cmd:
        // /quit, /exit, exit
        mov     x22, x19
        FLAG    cmd_quit, 10f
        b       .Lshutdown
10:
        FLAG    cmd_exit_slash, 11f
        b       .Lshutdown
11:
        FLAG    cmd_exit, 12f
        b       .Lshutdown
12:
        // /clear, /new, /reset
        FLAG    cmd_clear, 13f
        b       .Ldo_clear
13:
        FLAG    cmd_new, 14f
        b       .Ldo_clear
14:
        FLAG    cmd_reset, 15f
        b       .Ldo_clear
15:
        // /think
        FLAG    cmd_think, 16f
        mov     w10, #1
        STQ     w10, opt_think
        PUTS    2, msg_think_on
        b       .Lchat_loop
16:
        FLAG    cmd_nothink, .Lchat_infer
        STQ     wzr, opt_think
        PUTS    2, msg_think_off
        b       .Lchat_loop

.Ldo_clear:
        STQ     xzr, g_chat_pos
        PUTS    2, msg_chat_cleared
        mov     x0, #2
        ldr     x1, [x23, #CTX_MAX_SEQ]
        bl      write_u64
        PUTS    2, msg_close_nl
        b       .Lchat_loop

.Lchat_infer:
        mov     x0, x19
        ldr     x1, [x23, #CTX_BUF_PROMPT]
        mov     x2, #MAX_PROMPT_TOKENS
        LDQ     w3, opt_raw
        LDQ     w4, opt_think
        bl      tok_build_chat_prompt
        cbz     x0, .Lchat_loop
        bl      run_tokens
        b       .Lchat_loop

.Lshutdown:
        bl      tp_shutdown
        bl      model_free
        mov     x0, #0
        bl      sys_exit_group

.Lusage:
        PUTS    2, msg_usage
        mov     x0, #1
        bl      sys_exit_group

.Lerr_model:
        PUTS    2, msg_err_model
        mov     x0, #2
        bl      sys_exit_group

.Lerr_prompt:
        PUTS    2, msg_err_prompt
        mov     x0, #3
        bl      sys_exit_group

.Lerr_cpu:
        PUTS    2, msg_err_cpu
        mov     x0, #EXIT_CPU
        bl      sys_exit_group

// ============================================================================
// void run_tokens(uint64 n_prompt in x0)
// Prefill (from g_chat_pos) + streaming decode + optional KV-cache close.
// x19 = i / max_tok (rbx), x20 = n_prompt (r12), x21 = pos (r13),
// x22 = prompt buf / next_tok (r14), x23 = n_gen (r15), x24 = g_ctx (rbp),
// x25 = last_tok_unfed
// ============================================================================
        .type run_tokens, %function
run_tokens:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]

        mov     x20, x0                         // n_prompt
        ADDR    x24, g_ctx

        // Multi-turn KV-cache bounds check (chat mode only)
        LDQ     w10, opt_chat
        cbz     w10, 1f
        LDQ     x10, g_chat_pos
        cbz     x10, 1f
        add     x11, x10, x20
        add     x11, x11, #64
        ldr     x12, [x24, #CTX_MAX_SEQ]
        cmp     x11, x12
        b.lo    1f
        STQ     xzr, g_chat_pos
        PUTS    2, msg_ctx_full
1:
        ldr     x10, [x24, #CTX_MAX_SEQ]
        cmp     x20, x10
        b.ls    2f
        mov     x20, x10
2:
        // PROMPT_TOKENS if requested
        LDQ     w10, opt_print_toks
        cbz     w10, 3f
        PUTS    2, msg_ptoks
        ldr     x0, [x24, #CTX_BUF_PROMPT]
        mov     x1, x20
        bl      write_tok_csv_stderr
3:
        // ===================== PREFILL =====================
        bl      sys_clock_ns
        STQ     x0, tm_prefill_start

        LDQ     x21, g_chat_pos                 // pos
        mov     x19, #0                         // i
        ldr     x22, [x24, #CTX_BUF_PROMPT]
4:
        cmp     x19, x20
        b.hs    5f
        ldr     w0, [x22, x19, lsl #2]          // token_id (zero-extended)
        mov     x1, x21
        add     x10, x19, #1
        cmp     x10, x20
        cset    x2, eq                          // compute_logits = (i == n_prompt - 1)
        bl      transformer_forward
        add     x19, x19, #1
        add     x21, x21, #1
        b       4b
5:
        bl      sys_clock_ns
        STQ     x0, tm_prefill_end

        // Optional: dump raw float32 logits after prefill
        LDQ     x0, opt_dump_logits
        cbz     x0, 6f
        bl      sys_openat_wr
        tbnz    x0, #63, 6f
        mov     x23, x0                         // dump fd
        ldr     x1, [x24, #CTX_BUF_LOGITS]
        ldr     x2, [x24, #CTX_VOCAB_SIZE]
        lsl     x2, x2, #2
        bl      sys_write_all                   // w0 = fd
        mov     x0, x23
        bl      sys_close
6:
        // First generated token from prefill logits
        bl      pick_next_token
        mov     x22, x0                         // next_tok

        // ===================== DECODE =====================
        bl      sys_clock_ns
        STQ     x0, tm_decode_start

        mov     x25, #0                         // last_tok_unfed = 0
        mov     x23, #0                         // n_gen = 0
        LDQ     x19, opt_max_tok
.Ldec_lp:
        cmp     x23, x19
        b.hs    .Ldec_done
        // Stop on EOS (<|im_end|> or <|endoftext|>)
        ldr     x10, [x24, #CTX_EOS_1]
        cmp     x22, x10
        b.eq    .Ldec_done
        ldr     x10, [x24, #CTX_EOS_2]
        cmp     x22, x10
        b.eq    .Ldec_done

        // Record & stream token to stdout
        ldr     x10, [x24, #CTX_BUF_GEN]
        str     w22, [x10, x23, lsl #2]
        add     x23, x23, #1
        mov     x0, x22
        bl      tok_write_stdout

        cmp     x23, x19
        b.hs    .Ldec_done_unfed
        ldr     x10, [x24, #CTX_MAX_SEQ]
        cmp     x21, x10
        b.hs    .Ldec_done

        mov     x0, x22
        mov     x1, x21
        mov     x2, #1                          // compute_logits = 1
        bl      transformer_forward
        add     x21, x21, #1

        bl      pick_next_token
        mov     x22, x0
        b       .Ldec_lp

.Ldec_done_unfed:
        mov     x25, #1
.Ldec_done:
        bl      sys_clock_ns
        STQ     x0, tm_decode_end

        // Trailing newline on stdout
        mov     x0, #1
        ADDR    x1, msg_nl
        mov     x2, #1
        bl      sys_write_all

        // --chat: close assistant turn in KV-cache with <|im_end|> + \n
        LDQ     w10, opt_chat
        cbz     w10, .Lafter_kv_close
        cbz     x25, .Lclose_eot
        ldr     x10, [x24, #CTX_MAX_SEQ]
        cmp     x21, x10
        b.hs    .Lsave_chat_pos
        mov     x0, x22
        mov     x1, x21
        mov     x2, #0
        bl      transformer_forward
        add     x21, x21, #1
.Lclose_eot:
        LDQ     w10, opt_raw
        cbnz    w10, .Lsave_chat_pos
        add     x10, x21, #2
        ldr     x11, [x24, #CTX_MAX_SEQ]
        cmp     x10, x11
        b.hs    .Lsave_chat_pos
        movz    w0, #(TOK_IM_END & 0xFFFF)
        movk    w0, #(TOK_IM_END >> 16), lsl #16
        mov     x1, x21
        mov     x2, #0
        bl      transformer_forward
        add     x21, x21, #1
        mov     x0, #TOK_NL
        mov     x1, x21
        mov     x2, #0
        bl      transformer_forward
        add     x21, x21, #1
.Lsave_chat_pos:
        STQ     x21, g_chat_pos
.Lafter_kv_close:

        // GEN_TOKENS if requested
        LDQ     w10, opt_print_toks
        cbz     w10, 7f
        PUTS    2, msg_gtoks
        ldr     x0, [x24, #CTX_BUF_GEN]
        mov     x1, x23
        bl      write_tok_csv_stderr
7:
        // ---- performance summary to stderr ----
        PUTS    2, msg_prefill
        mov     x0, #2
        mov     x1, x20
        bl      write_u64
        PUTS    2, msg_in

        LDQ     x10, tm_prefill_end
        LDQ     x11, tm_prefill_start
        subs    x10, x10, x11
        b.ne    8f
        mov     x10, #1
8:
        scvtf   d0, x10                         // dt_ns
        ADDR    x11, d_consts
        ldr     d1, [x11, #0]                   // 1e6
        fdiv    d1, d0, d1                      // ms
        STQ     d0, tm_tmp
        mov     x0, #2
        fmov    d0, d1
        bl      write_f64_2dp
        PUTS    2, msg_ms_open
        scvtf   d0, x20
        ADDR    x11, d_consts
        ldr     d1, [x11, #8]                   // 1e9
        fmul    d0, d0, d1
        LDQ     d1, tm_tmp
        fdiv    d0, d0, d1                      // tok/s
        mov     x0, #2
        bl      write_f64_2dp
        PUTS    2, msg_tps_end

        PUTS    2, msg_decode
        mov     x0, #2
        mov     x1, x23
        bl      write_u64
        PUTS    2, msg_in

        LDQ     x10, tm_decode_end
        LDQ     x11, tm_decode_start
        subs    x10, x10, x11
        b.ne    9f
        mov     x10, #1
9:
        scvtf   d0, x10                         // dt_ns
        STQ     d0, tm_tmp
        ADDR    x11, d_consts
        ldr     d1, [x11, #0]
        fdiv    d0, d0, d1                      // ms
        mov     x0, #2
        bl      write_f64_2dp
        PUTS    2, msg_ms_open
        mov     x10, x23
        cmp     x10, #1
        b.ls    10f
        sub     x10, x10, #1                    // exact number of decode forward passes
10:
        scvtf   d0, x10
        ADDR    x11, d_consts
        ldr     d1, [x11, #8]
        fmul    d0, d0, d1
        LDQ     d1, tm_tmp
        fdiv    d0, d0, d1
        mov     x0, #2
        bl      write_f64_2dp
        PUTS    2, msg_tps_thr
        mov     x0, #2
        LDQ     x1, opt_threads
        bl      write_u64

        LDQ     w10, opt_chat
        cbz     w10, 11f
        PUTS    2, msg_ctx_lbl
        mov     x0, #2
        mov     x1, x21
        bl      write_u64
        PUTS    2, msg_slash
        mov     x0, #2
        ldr     x1, [x24, #CTX_MAX_SEQ]
        bl      write_u64
        mov     x0, #2
        ADDR    x1, msg_nl
        mov     x2, #1
        bl      sys_write_all
        b       12f
11:
        PUTS    2, msg_close_nl
12:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x29, x30, [sp], #96
        ret
        .size run_tokens, . - run_tokens

// ----------------------------------------------------------------------------
// int64 read_stdin_line(char *buf in x0, uint64 max_len in x1)
// Raw SYS_read(0, ..., 1) line reader. Returns len >= 0, or -1 on EOF.
// Leaf: x9 = buf, x10 = max_len - 1, x11 = count, byte buffer at [sp].
// ----------------------------------------------------------------------------
        .type read_stdin_line, %function
read_stdin_line:
        sub     sp, sp, #16
        mov     x9, x0
        sub     x10, x1, #1
        mov     x11, #0
1:
        mov     x0, #0                          // fd = 0 (stdin)
        mov     x1, sp
        mov     x2, #1
        mov     x8, #SYS_read
        svc     #0
        cmn     x0, #4                          // EINTR
        b.eq    1b
        cmp     x0, #0
        b.le    2f
        ldrb    w12, [sp]
        cmp     w12, #10                        // '\n'
        b.eq    3f
        cmp     w12, #13                        // '\r'
        b.eq    1b
        cmp     x11, x10
        b.hs    1b
        strb    w12, [x9, x11]
        add     x11, x11, #1
        b       1b
2:
        cbnz    x11, 3f
        mov     x0, #-1
        add     sp, sp, #16
        ret
3:
        strb    wzr, [x9, x11]
        mov     x0, x11
        add     sp, sp, #16
        ret
        .size read_stdin_line, . - read_stdin_line

// ----------------------------------------------------------------------------
// uint64 pick_next_token(void) -> x0
// Greedy argmax when !(opt_temp > 0.0f) (NaN -> greedy, as vucomiss/ja),
// else temperature + top-p sampling.
// ----------------------------------------------------------------------------
        .type pick_next_token, %function
pick_next_token:
        ADDR    x10, g_ctx
        LDQ     s0, opt_temp
        fcmp    s0, #0.0
        b.gt    1f
        ldr     x0, [x10, #CTX_BUF_LOGITS]
        ldr     x1, [x10, #CTX_VOCAB_SIZE]
        b       argmax_f32                      // tail call
1:
        ldr     x0, [x10, #CTX_BUF_LOGITS]
        ldr     x1, [x10, #CTX_BUF_PROBS]
        ldr     x2, [x10, #CTX_VOCAB_SIZE]
        LDQ     s1, opt_topp
        ADDR    x3, opt_rng
        b       sample_top_p                    // tail call
        .size pick_next_token, . - pick_next_token

// ----------------------------------------------------------------------------
// void write_tok_csv_stderr(const uint32 *toks, uint64 count)
// ----------------------------------------------------------------------------
        .type write_tok_csv_stderr, %function
write_tok_csv_stderr:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x20, x0
        mov     x21, x1
        mov     x19, #0
1:
        cmp     x19, x21
        b.hs    3f
        cbz     x19, 2f
        mov     x0, #2
        ADDR    x1, msg_comma
        mov     x2, #1
        bl      sys_write_all
2:
        mov     x0, #2
        ldr     w1, [x20, x19, lsl #2]
        bl      write_u64
        add     x19, x19, #1
        b       1b
3:
        mov     x0, #2
        ADDR    x1, msg_nl
        mov     x2, #1
        bl      sys_write_all
        ldp     x19, x20, [sp, #16]
        ldr     x21, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
        .size write_tok_csv_stderr, . - write_tok_csv_stderr

        .section .rodata
        .balign 8
d_consts:
        .quad   0x412E848000000000              // +0 d_1e6 = 1000000.0
        .quad   0x41CDCD6500000000              // +8 d_1e9 = 1000000000.0

flg_m:          .asciz "-m"
flg_p:          .asciz "-p"
flg_n:          .asciz "-n"
flg_t:          .asciz "-t"
flg_c:          .asciz "-c"
flg_think:      .asciz "--think"
flg_raw:        .asciz "--raw"
flg_tokens:     .asciz "--tokens"
flg_temp:       .asciz "--temp"
flg_topp:       .asciz "--topp"
flg_seed:       .asciz "--seed"
flg_dump:       .asciz "--dump-logits"
flg_ptoks:      .asciz "--print-tokens"
flg_chat:       .asciz "--chat"
flg_h:          .asciz "-h"
flg_help:       .asciz "--help"

cmd_quit:       .asciz "/quit"
cmd_exit_slash: .asciz "/exit"
cmd_exit:       .asciz "exit"
cmd_clear:      .asciz "/clear"
cmd_new:        .asciz "/new"
cmd_reset:      .asciz "/reset"
cmd_think:      .asciz "/think"
cmd_nothink:    .asciz "/nothink"

def_prompt:     .asciz "Hello!"
msg_nl:         .byte  10
msg_comma:      .ascii ","
msg_slash:      .asciz "/"
msg_ptoks:      .asciz "PROMPT_TOKENS:"
msg_gtoks:      .asciz "GEN_TOKENS:"
msg_prefill:    .asciz "[asm-llm] prefill: "
msg_decode:     .asciz "[asm-llm] decode : "
msg_in:         .asciz " tok in "
msg_ms_open:    .asciz " ms ("
msg_tps_end:    .asciz " tok/s)\n"
msg_tps_thr:    .asciz " tok/s, threads="
msg_ctx_lbl:    .asciz ") ctx="
msg_close_nl:   .asciz ")\n"
msg_chat_help:  .asciz "Interactive Multi-Turn Chat (/clear, /think, /nothink, /quit)\n"
msg_chat_prompt: .asciz "\nasm-llm> "
msg_chat_cleared: .asciz "[chat] history cleared (ctx=0/"
msg_ctx_full:   .asciz "[chat] context full, resetting KV-cache\n"
msg_think_on:   .asciz "[mode] think=1\n"
msg_think_off:  .asciz "[mode] think=0\n"
msg_err_model:  .asciz "error: failed to load .asmbin model\n"
msg_err_prompt: .asciz "error: empty prompt\n"
msg_err_cpu:    .asciz "error: this CPU lacks AArch64 dotprod (asimddp) and/or LSE atomics, required by asm-llm\n"
msg_usage:
        .ascii "asm-llm (pure AArch64 NEON Qwen3-0.6B Q8_0, zero libc)\n"
        .ascii "Usage: asm-llm -m <model.asmbin> [options]\n"
        .ascii "  -m <path>            Path to .asmbin model (required)\n"
        .ascii "  -p <prompt>          Prompt text (default: Hello!)\n"
        .ascii "  -n <max_tokens>      Max generated tokens (default: 128)\n"
        .ascii "  -t <threads>         Thread count (default: CPUs in affinity mask, max 64)\n"
        .ascii "  -c <ctx_len>         Max context / KV cache length (default: 2048)\n"
        .ascii "  --chat               Interactive multi-turn chat (preserves KV-cache)\n"
        .ascii "  --think              Enable Qwen3 <think> reasoning mode\n"
        .ascii "  --raw                Do not wrap prompt in Qwen3 chat template\n"
        .ascii "  --tokens <csv>       Pass exact comma-separated token IDs\n"
        .ascii "  --temp <float>       Temperature (0.0 = greedy, default: 0.0)\n"
        .ascii "  --topp <float>       Top-p threshold when temp > 0 (default: 0.95)\n"
        .ascii "  --seed <uint>        PRNG seed for sampling (default: 42)\n"
        .ascii "  --dump-logits <path> Dump float32 prefill logits to file\n"
        .asciz "  --print-tokens       Print prompt & generated token IDs to stderr\n"

        .bss
        .balign 8
opt_model:        .skip 8
opt_prompt:       .skip 8
opt_max_tok:      .skip 8
opt_threads:      .skip 8
opt_ctx_len:      .skip 8
opt_tokens_csv:   .skip 8
opt_dump_logits:  .skip 8
opt_rng:          .skip 8
g_chat_pos:       .skip 8
opt_temp:         .skip 4
opt_topp:         .skip 4
opt_think:        .skip 4
opt_raw:          .skip 4
opt_chat:         .skip 4
opt_has_prompt:   .skip 4
opt_print_toks:   .skip 4
        .balign 8
tm_prefill_start: .skip 8
tm_prefill_end:   .skip 8
tm_decode_start:  .skip 8
tm_decode_end:    .skip 8
tm_tmp:           .skip 8
g_line_buf:       .skip 4096
