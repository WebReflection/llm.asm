; ============================================================================
; main.asm — Pure x86-64 Linux ELF entrypoint (_start), CLI & Generation Loop
;
; Zero libc, zero libm, zero dynamic libraries.
; Build: nasm -f elf64 + ld --gc-sections -s
;
; Without -t (or with -t 0) tp_init picks min(32, max(1, avail - 1)), avail =
; CPUs in the affinity mask capped by the cgroup CPU quota (threads.asm). Test
; hooks, not in the usage text: --cpus <n> replaces avail,
; --cgroup-root <dir> reads the quota files under dir instead of
; /sys/fs/cgroup, --proc-cgroup <file> replaces /proc/self/cgroup.
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "isa.inc"

%define EXIT_CPU            4           ; exit status of the CPU feature check

; ---- Worker mode (--worker): framed protocol on stdin/stdout ----
; Same wire protocol as the AArch64 port (aarch64/DESIGN.md, "Worker mode").
; All integers are little-endian. Frame = 8-byte header {u32 payload_len,
; u8 version, u8 type, u16 reserved = 0} + payload.
%define SYS_ppoll           271
%define W_VERSION           1
%define W_MAX_PAYLOAD       65536
%define W_MAX_SEGMENTS      4096
%define W_REQ_FIXED         32          ; fixed part of a GENERATE payload
%define WT_GENERATE         0x01        ; front end -> engine
%define WT_CANCEL           0x02
%define WT_READY            0x81        ; engine -> front end
%define WT_TOKEN            0x82
%define WT_DONE             0x83
%define WT_ERROR            0x84
%define WF_RESET            1           ; GENERATE flags
%define WF_THINK            2
%define WF_SEED             4
%define SEG_TOKENS          1           ; segment kinds
%define SEG_TEXT            2
%define SEG_CHAT            3
%define WS_EOS              1           ; DONE stop reasons
%define WS_MAX_TOKENS       2
%define WS_CTX_FULL         3
%define WS_CANCELLED        4
%define WS_ERROR            5
%define WD_CTX_RESET        1           ; DONE flags
%define WD_KV_DISCARDED     2
%define WE_FRAME            1           ; ERROR codes (index into w_err_tab)
%define WE_VERSION          2
%define WE_TOO_LARGE        3
%define WE_TYPE             4
%define WE_FIELD            5
%define WE_SEGMENT          6
%define WE_TOKEN            7
%define WE_PROMPT_LEN       8
%define WE_EMPTY            9
%define WE_PROTOCOL         10
%define WE_TRUNCATED        11
%define EXIT_WORKER         5           ; exit code after a fatal protocol error

extern g_ctx
extern sys_openat_wr
extern sys_close
extern sys_write_all
extern sys_clock_ns
extern sys_exit_group
extern str_len
extern str_eq
extern parse_u64
extern parse_f32
extern write_cstr
extern write_u64
extern write_f64_2dp

extern argmax_f32
extern sample_top_p
extern tp_init
extern tp_shutdown
extern tp_n_threads
extern tp_set_cpus
extern tp_set_cgroup_root
extern tp_set_proc_cgroup
extern tok_build_chat_prompt
extern g_tok_pretok
extern tok_encode_bpe
extern tok_write_stdout
extern model_init
extern g_model_err
extern model_free
extern transformer_forward

; CPUID.1:ECX bits the build needs; OSXSAVE(27) and AVX(28) in both builds
%if AVX1
CPU_NEED_ECX equ 0x18080200             ; SSSE3(9) | SSE4.1(19) | OSXSAVE(27) | AVX(28)
%else
CPU_NEED_ECX equ 0x38001000             ; FMA(12) | OSXSAVE(27) | AVX(28) | F16C(29)
%endif

section .text

global _start

_start:
    ; Linux x86-64 initial stack: [rsp] = argc, [rsp+8] = argv[0], ...
    mov     r12, [rsp]                  ; argc
    lea     r13, [rsp + 8]              ; argv
    and     rsp, -16                    ; 16-byte align stack for all calls

    ; Require the build's instruction sets with YMM state enabled by the OS
    ;   default: AVX2 + FMA + F16C      AVX1=1: AVX + SSSE3 + SSE4.1
    xor     eax, eax
    cpuid
%if AVX1
    test    eax, eax                    ; leaf 1 needed
    jz      .err_cpu
%else
    cmp     eax, 7                      ; leaf 7 needed for AVX2
    jb      .err_cpu
%endif
    mov     eax, 1
    cpuid
    and     ecx, CPU_NEED_ECX
    cmp     ecx, CPU_NEED_ECX
    jne     .err_cpu
    xor     ecx, ecx
    xgetbv                              ; XCR0: SSE(1) | AVX(2) state
    and     eax, 6
    cmp     eax, 6
    jne     .err_cpu
%if AVX1 == 0
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    test    ebx, 0x20                   ; AVX2(5)
    jz      .err_cpu
%endif

    ; Initialize default CLI options
    mov     qword [rel opt_model], 0
    lea     rax, [rel def_prompt]
    mov     [rel opt_prompt], rax
    mov     qword [rel opt_max_tok], 128
    mov     qword [rel opt_threads], 0  ; 0 = auto-detect available CPUs
    mov     qword [rel opt_ctx_len], 2048
    mov     dword [rel opt_think], 0
    mov     dword [rel opt_raw], 0
    mov     dword [rel opt_chat], 0
    mov     dword [rel opt_has_prompt], 0
    mov     dword [rel opt_print_toks], 0
    mov     dword [rel opt_worker], 0
    mov     qword [rel g_chat_pos], 0
    mov     qword [rel opt_tokens_csv], 0
    mov     qword [rel opt_dump_logits], 0
    mov     dword [rel opt_temp], 0     ; 0.0f = greedy argmax
    mov     eax, 0x3F733333             ; 0.95f
    mov     [rel opt_topp], eax
    mov     qword [rel opt_rng], 42

    ; Parse argv[1 .. argc-1]
    mov     rbx, 1
.arg_lp:
    cmp     rbx, r12
    jae     .args_done

    mov     r14, [r13 + rbx*8]          ; arg = argv[rbx]

    ; -m <model_path>
    mov     rdi, r14
    lea     rsi, [rel flg_m]
    call    str_eq
    test    eax, eax
    jz      .chk_p
    inc     rbx
    cmp     rbx, r12
    jae     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel opt_model], rax
    jmp     .arg_next

.chk_p:
    mov     rdi, r14
    lea     rsi, [rel flg_p]
    call    str_eq
    test    eax, eax
    jz      .chk_n
    inc     rbx
    cmp     rbx, r12
    jae     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel opt_prompt], rax
    mov     dword [rel opt_has_prompt], 1
    jmp     .arg_next

.chk_n:
    mov     rdi, r14
    lea     rsi, [rel flg_n]
    call    str_eq
    test    eax, eax
    jz      .chk_t
    inc     rbx
    cmp     rbx, r12
    jae     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     ecx, MAX_GEN_TOKENS         ; capacity of CTX_BUF_GEN
    cmp     rax, rcx
    cmova   rax, rcx
    mov     [rel opt_max_tok], rax
    jmp     .arg_next

.chk_t:
    mov     rdi, r14
    lea     rsi, [rel flg_t]
    call    str_eq
    test    eax, eax
    jz      .chk_c
    inc     rbx
    cmp     rbx, r12
    jae     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel opt_threads], rax
    jmp     .arg_next

.chk_c:
    mov     rdi, r14
    lea     rsi, [rel flg_c]
    call    str_eq
    test    eax, eax
    jz      .chk_think
    inc     rbx
    cmp     rbx, r12
    jae     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel opt_ctx_len], rax
    jmp     .arg_next

.chk_think:
    mov     rdi, r14
    lea     rsi, [rel flg_think]
    call    str_eq
    test    eax, eax
    jz      .chk_raw
    mov     dword [rel opt_think], 1
    jmp     .arg_next

.chk_raw:
    mov     rdi, r14
    lea     rsi, [rel flg_raw]
    call    str_eq
    test    eax, eax
    jz      .chk_tokens
    mov     dword [rel opt_raw], 1
    jmp     .arg_next

.chk_tokens:
    mov     rdi, r14
    lea     rsi, [rel flg_tokens]
    call    str_eq
    test    eax, eax
    jz      .chk_temp
    inc     rbx
    cmp     rbx, r12
    jae     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel opt_tokens_csv], rax
    jmp     .arg_next

.chk_temp:
    mov     rdi, r14
    lea     rsi, [rel flg_temp]
    call    str_eq
    test    eax, eax
    jz      .chk_topp
    inc     rbx
    cmp     rbx, r12
    jae     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_f32
    vmovss  [rel opt_temp], xmm0
    jmp     .arg_next

.chk_topp:
    mov     rdi, r14
    lea     rsi, [rel flg_topp]
    call    str_eq
    test    eax, eax
    jz      .chk_seed
    inc     rbx
    cmp     rbx, r12
    jae     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_f32
    vmovss  [rel opt_topp], xmm0
    jmp     .arg_next

.chk_seed:
    mov     rdi, r14
    lea     rsi, [rel flg_seed]
    call    str_eq
    test    eax, eax
    jz      .chk_dump
    inc     rbx
    cmp     rbx, r12
    jae     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    test    rax, rax
    jnz     .store_seed
    mov     rax, 1                      ; xorshift64* state must be non-zero
.store_seed:
    mov     [rel opt_rng], rax
    jmp     .arg_next

.chk_dump:
    mov     rdi, r14
    lea     rsi, [rel flg_dump_all]
    call    str_eq
    test    eax, eax
    jz      .chk_dump1
    inc     rbx
    cmp     rbx, r12
    jae     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel opt_dump_all], rax
    jmp     .arg_next

.chk_dump1:
    mov     rdi, r14
    lea     rsi, [rel flg_dump]
    call    str_eq
    test    eax, eax
    jz      .chk_ptoks
    inc     rbx
    cmp     rbx, r12
    jae     .usage
    mov     rax, [r13 + rbx*8]
    mov     [rel opt_dump_logits], rax
    jmp     .arg_next

.chk_ptoks:
    mov     rdi, r14
    lea     rsi, [rel flg_ptoks]
    call    str_eq
    test    eax, eax
    jz      .chk_chat
    mov     dword [rel opt_print_toks], 1
    jmp     .arg_next

.chk_chat:
    mov     rdi, r14
    lea     rsi, [rel flg_chat]
    call    str_eq
    test    eax, eax
    jz      .chk_pretok
    mov     dword [rel opt_chat], 1
    jmp     .arg_next

.chk_pretok:
    mov     rdi, r14
    lea     rsi, [rel flg_pretok]
    call    str_eq
    test    eax, eax
    jz      .chk_nopretok
    mov     qword [rel g_tok_pretok], 1
    jmp     .arg_next

.chk_nopretok:
    mov     rdi, r14
    lea     rsi, [rel flg_nopretok]
    call    str_eq
    test    eax, eax
    jz      .chk_worker
    mov     qword [rel g_tok_pretok], 0
    jmp     .arg_next

.chk_worker:
    mov     rdi, r14
    lea     rsi, [rel flg_worker]
    call    str_eq
    test    eax, eax
    jz      .chk_cpus
    mov     dword [rel opt_worker], 1
    jmp     .arg_next

.chk_cpus:
    mov     rdi, r14
    lea     rsi, [rel flg_cpus]
    call    str_eq
    test    eax, eax
    jz      .chk_cg_root
    inc     rbx
    cmp     rbx, r12
    jae     .usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     rdi, rax
    call    tp_set_cpus
    jmp     .arg_next

.chk_cg_root:
    mov     rdi, r14
    lea     rsi, [rel flg_cg_root]
    call    str_eq
    test    eax, eax
    jz      .chk_proc_cg
    inc     rbx
    cmp     rbx, r12
    jae     .usage
    mov     rdi, [r13 + rbx*8]
    call    tp_set_cgroup_root
    jmp     .arg_next

.chk_proc_cg:
    mov     rdi, r14
    lea     rsi, [rel flg_proc_cg]
    call    str_eq
    test    eax, eax
    jz      .chk_help
    inc     rbx
    cmp     rbx, r12
    jae     .usage
    mov     rdi, [r13 + rbx*8]
    call    tp_set_proc_cgroup
    jmp     .arg_next

.chk_help:
    mov     rdi, r14
    lea     rsi, [rel flg_h]
    call    str_eq
    test    eax, eax
    jnz     .usage
    mov     rdi, r14
    lea     rsi, [rel flg_help]
    call    str_eq
    test    eax, eax
    jnz     .usage

.arg_next:
    inc     rbx
    jmp     .arg_lp

.args_done:
    mov     rdi, [rel opt_model]
    test    rdi, rdi
    jz      .usage


    ; Load & mmap model
    mov     rsi, [rel opt_ctx_len]
    call    model_init
    test    rax, rax
    js      .err_model

    ; Start thread pool
    mov     rdi, [rel opt_threads]
    call    tp_init
    mov     [rel opt_threads], rax

    lea     rbp, [rel g_ctx]
    cmp     dword [rel opt_worker], 0
    jne     worker_main
    cmp     dword [rel opt_chat], 0
    jne     .enter_chat

    ; ========================================================================
    ; SINGLE-SHOT MODE (100% identical to original behavior)
    ; ========================================================================
    mov     rax, [rel opt_tokens_csv]
    test    rax, rax
    jnz     .parse_csv_toks

    mov     rdi, [rel opt_prompt]
    mov     rsi, [rbp + CTX_BUF_PROMPT]
    mov     rdx, MAX_PROMPT_TOKENS
    mov     ecx, [rel opt_raw]
    mov     r8d, [rel opt_think]
    call    tok_build_chat_prompt
    mov     r12, rax                    ; r12 = n_prompt
    jmp     .have_prompt

.parse_csv_toks:
    mov     rsi, rax                    ; csv string ptr
    mov     rdi, [rbp + CTX_BUF_PROMPT]
    xor     r12d, r12d                  ; count
.csv_lp:
    cmp     byte [rsi], 0
    je      .have_prompt
    cmp     r12, MAX_PROMPT_TOKENS
    jae     .have_prompt
    xor     eax, eax
.csv_num:
    movzx   edx, byte [rsi]
    sub     edx, '0'
    cmp     edx, 9
    ja      .csv_sep
    imul    rax, rax, 10
    add     rax, rdx
    inc     rsi
    jmp     .csv_num
.csv_sep:
    mov     [rdi + r12*4], eax
    inc     r12
    cmp     byte [rsi], ','
    jne     .csv_chk_end
    inc     rsi
    jmp     .csv_lp
.csv_chk_end:
    cmp     byte [rsi], 0
    je      .have_prompt
    inc     rsi
    jmp     .csv_lp

.have_prompt:
    test    r12, r12
    jz      .err_prompt
    mov     rdi, r12
    call    run_tokens
    jmp     .shutdown

    ; ========================================================================
    ; INTERACTIVE MULTI-TURN CHAT MODE (--chat, zero-libc raw stdin/stdout)
    ; ========================================================================
.enter_chat:
    mov     edi, 2
    lea     rsi, [rel msg_chat_help]
    call    write_cstr

    ; If user also passed -p "...", run it as Turn 1 and keep its KV-cache
    cmp     dword [rel opt_has_prompt], 0
    je      .chat_loop
    mov     rdi, [rel opt_prompt]
    mov     rsi, [rbp + CTX_BUF_PROMPT]
    mov     rdx, MAX_PROMPT_TOKENS
    mov     ecx, [rel opt_raw]
    mov     r8d, [rel opt_think]
    call    tok_build_chat_prompt
    test    rax, rax
    jz      .chat_loop
    mov     rdi, rax
    call    run_tokens

.chat_loop:
    mov     edi, 2
    lea     rsi, [rel msg_chat_prompt]
    call    write_cstr

    lea     rdi, [rel g_line_buf]
    mov     rsi, 4096
    call    read_stdin_line
    test    rax, rax
    js      .shutdown                   ; EOF / Ctrl-D

    ; Trim leading spaces/tabs
    lea     r12, [rel g_line_buf]
.trim_lead:
    mov     al, [r12]
    cmp     al, ' '
    je      .adv_lead
    cmp     al, 9
    je      .adv_lead
    jmp     .trim_tail
.adv_lead:
    inc     r12
    jmp     .trim_lead

.trim_tail:
    mov     rdi, r12
    call    str_len
    test    rax, rax
    jz      .chat_loop                  ; empty line
    lea     rcx, [r12 + rax - 1]
.tt_lp:
    cmp     rcx, r12
    jb      .chk_chat_cmd
    mov     al, [rcx]
    cmp     al, ' '
    je      .tt_chop
    cmp     al, 9
    je      .tt_chop
    jmp     .chk_chat_cmd
.tt_chop:
    mov     byte [rcx], 0
    dec     rcx
    jmp     .tt_lp

.chk_chat_cmd:
    ; /quit, /exit, exit
    mov     rdi, r12
    lea     rsi, [rel cmd_quit]
    call    str_eq
    test    eax, eax
    jnz     .shutdown

    mov     rdi, r12
    lea     rsi, [rel cmd_exit_slash]
    call    str_eq
    test    eax, eax
    jnz     .shutdown

    mov     rdi, r12
    lea     rsi, [rel cmd_exit]
    call    str_eq
    test    eax, eax
    jnz     .shutdown

    ; /clear, /new, /reset
    mov     rdi, r12
    lea     rsi, [rel cmd_clear]
    call    str_eq
    test    eax, eax
    jnz     .do_clear

    mov     rdi, r12
    lea     rsi, [rel cmd_new]
    call    str_eq
    test    eax, eax
    jnz     .do_clear

    mov     rdi, r12
    lea     rsi, [rel cmd_reset]
    call    str_eq
    test    eax, eax
    jnz     .do_clear

    ; /think
    mov     rdi, r12
    lea     rsi, [rel cmd_think]
    call    str_eq
    test    eax, eax
    jz      .chk_cmd_nothink
    mov     dword [rel opt_think], 1
    mov     edi, 2
    lea     rsi, [rel msg_think_on]
    call    write_cstr
    jmp     .chat_loop

.chk_cmd_nothink:
    mov     rdi, r12
    lea     rsi, [rel cmd_nothink]
    call    str_eq
    test    eax, eax
    jz      .chat_infer
    mov     dword [rel opt_think], 0
    mov     edi, 2
    lea     rsi, [rel msg_think_off]
    call    write_cstr
    jmp     .chat_loop

.do_clear:
    mov     qword [rel g_chat_pos], 0
    mov     edi, 2
    lea     rsi, [rel msg_chat_cleared]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rbp + CTX_MAX_SEQ]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_close_nl]
    call    write_cstr
    jmp     .chat_loop

.chat_infer:
    mov     rdi, r12
    mov     rsi, [rbp + CTX_BUF_PROMPT]
    mov     rdx, MAX_PROMPT_TOKENS
    mov     ecx, [rel opt_raw]
    mov     r8d, [rel opt_think]
    call    tok_build_chat_prompt
    test    rax, rax
    jz      .chat_loop
    mov     rdi, rax
    call    run_tokens
    jmp     .chat_loop

.shutdown:
    call    tp_shutdown
    call    model_free
    xor     edi, edi
    call    sys_exit_group

.usage:
    mov     edi, 2
    lea     rsi, [rel msg_usage]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

.err_model:
    mov     edi, 2
    lea     rsi, [rel msg_err_model]
    cmp     rax, -5                     ; unsupported shape: model_check's own line
    jne     .err_model_msg
    mov     rsi, [rel g_model_err]
.err_model_msg:
    call    write_cstr
    mov     edi, 2
    call    sys_exit_group

.err_prompt:
    mov     edi, 2
    lea     rsi, [rel msg_err_prompt]
    call    write_cstr
    mov     edi, 3
    call    sys_exit_group

.err_cpu:
    mov     edi, 2
    lea     rsi, [rel msg_err_cpu]
    call    write_cstr
    mov     edi, EXIT_CPU
    call    sys_exit_group

; ============================================================================
; Worker mode (--worker). Entered from _start after model_init + tp_init with
; rbp = g_ctx; never returns. Serves one GENERATE request at a time through
; run_tokens (opt_chat = 1, so the KV cache persists between requests unless
; the request sets WF_RESET, exactly like the --chat REPL). Clean EOF on stdin
; between frames -> _start.shutdown (exit 0). Fatal protocol errors -> ERROR
; frame, exit EXIT_WORKER. Same protocol as aarch64/main.s.
; Registers: rbx = w_rx, r12 = payload length, r13 = payload offset,
; r14 = prompt token count, r15 = segments left.
; ============================================================================
worker_main:
    mov     dword [rel opt_chat], 1
    mov     dword [rel opt_print_toks], 0
    mov     qword [rel opt_dump_logits], 0
    mov     qword [rel opt_dump_all], 0
    mov     qword [rel g_chat_pos], 0

    ; READY: {u32 version, vocab, max_seq, max_prompt, max_gen, eos1, eos2,
    ;         threads (as threads=), pool threads}
    lea     rbx, [rel w_tx]
    mov     dword [rbx + 8], W_VERSION
    mov     rax, [rbp + CTX_VOCAB_SIZE]
    mov     [rbx + 12], eax
    mov     rax, [rbp + CTX_MAX_SEQ]
    mov     [rbx + 16], eax
    mov     dword [rbx + 20], MAX_PROMPT_TOKENS
    mov     dword [rbx + 24], MAX_GEN_TOKENS
    mov     rax, [rbp + CTX_EOS_1]
    mov     [rbx + 28], eax
    mov     rax, [rbp + CTX_EOS_2]
    mov     [rbx + 32], eax
    mov     rax, [rel opt_threads]
    mov     [rbx + 36], eax
    mov     rax, [rel tp_n_threads]
    mov     [rbx + 40], eax
    mov     edi, WT_READY
%ifdef QWEN35
    ; .asmbin v3: 40 more bytes for a front end's chat template: ids of
    ; <|im_start|>, <|im_end|>, <think>, </think>, "user", "assistant", "\n",
    ; "\n\n", then the sampling limit and 1 if THINK appends "<think>\n"
    xor     ecx, ecx
.ready_ids:
    mov     rax, [rbp + CTX_TOK_IM_START + rcx*8]
    mov     [rbx + 44 + rcx*4], eax
    inc     ecx
    cmp     ecx, 8
    jb      .ready_ids
    mov     rax, [rbp + CTX_SAMPLE_N]
    mov     [rbx + 76], eax
    mov     rax, [rbp + CTX_TPL_THINK_NL]
    mov     [rbx + 80], eax
    mov     esi, 76
%else
    mov     esi, 36
%endif
    call    w_send_tx

.loop:
    lea     rdi, [rel w_rx_hdr]
    mov     esi, 8
    call    w_read_exact
    test    eax, eax
    jz      .have_hdr
    cmp     eax, 1
    je      _start.shutdown             ; EOF at a frame boundary
    mov     edi, WE_TRUNCATED
    jmp     .fatal
.have_hdr:
    lea     rax, [rel w_rx_hdr]
    mov     r12d, [rax]                 ; payload length
    cmp     byte [rax + 4], W_VERSION
    je      .ver_ok
    mov     edi, WE_VERSION
    jmp     .fatal
.ver_ok:
    cmp     r12d, W_MAX_PAYLOAD
    jbe     .len_ok
    mov     edi, WE_TOO_LARGE
    jmp     .fatal
.len_ok:
    test    r12d, r12d
    jz      .have_payload
    lea     rdi, [rel w_rx]
    mov     rsi, r12
    call    w_read_exact
    test    eax, eax
    jz      .have_payload
    mov     edi, WE_TRUNCATED
    jmp     .fatal
.have_payload:
    lea     rax, [rel w_rx_hdr]
    mov     edi, WE_FRAME
    cmp     word [rax + 6], 0           ; reserved
    jne     .err
    movzx   ecx, byte [rax + 5]         ; type
    cmp     ecx, WT_CANCEL
    jne     .not_cancel
    test    r12d, r12d
    jnz     .err                        ; CANCEL carries no payload
    jmp     .loop                       ; idle: nothing to cancel
.not_cancel:
    mov     edi, WE_TYPE
    cmp     ecx, WT_GENERATE
    jne     .err

    ; ---- GENERATE: validate the fixed part ----
    mov     edi, WE_FIELD
    cmp     r12d, W_REQ_FIXED
    jb      .err
    lea     rbx, [rel w_rx]
    test    dword [rbx], ~(WF_RESET | WF_THINK | WF_SEED)
    jnz     .err
    cmp     dword [rbx + 4], MAX_GEN_TOKENS
    ja      .err
    vmovss  xmm0, [rbx + 8]             ; temperature: 0 <= t <= 100
    vxorps  xmm1, xmm1, xmm1
    vucomiss xmm0, xmm1
    jb      .err                        ; t < 0 or NaN (unordered sets CF)
    vucomiss xmm0, [rel w_temp_max]
    ja      .err
    vmovss  xmm0, [rbx + 12]            ; top_p: 0 < p <= 1
    vucomiss xmm0, xmm1
    jbe     .err                        ; p <= 0 or NaN
    vucomiss xmm0, [rel w_one]
    ja      .err
    cmp     dword [rbx + 28], 0         ; reserved
    jne     .err
    mov     edi, WE_SEGMENT
    mov     r15d, [rbx + 24]            ; n_segments
    test    r15d, r15d
    jz      .err
    cmp     r15d, W_MAX_SEGMENTS
    ja      .err

    ; ---- segments -> prompt tokens in CTX_BUF_PROMPT ----
    mov     r13d, W_REQ_FIXED
    xor     r14d, r14d
.seg:
    test    r15, r15
    jz      .seg_done
    mov     edi, WE_SEGMENT
    lea     rax, [r13 + 8]
    cmp     rax, r12
    ja      .err
    mov     ecx, [rbx + r13]            ; kind
    mov     edx, [rbx + r13 + 4]        ; count (tokens) or length (bytes)
    mov     r13, rax                    ; -> segment data
    cmp     rdx, W_MAX_PAYLOAD
    ja      .err
    cmp     ecx, SEG_TOKENS
    jne     .seg_text
    lea     r8, [r13 + rdx*4]           ; end of data
    cmp     r8, r12
    ja      .err
    mov     edi, WE_PROMPT_LEN
    mov     eax, MAX_PROMPT_TOKENS
    sub     rax, r14
    cmp     rdx, rax
    ja      .err
    mov     edi, WE_TOKEN
    mov     r9, [rbp + CTX_VOCAB_SIZE]
    mov     r10, [rbp + CTX_BUF_PROMPT]
    lea     rsi, [rbx + r13]
    xor     eax, eax
.seg_tok_lp:
    cmp     rax, rdx
    jae     .seg_tok_done
    mov     ecx, [rsi + rax*4]
    cmp     rcx, r9
    jae     .err
    mov     [r10 + r14*4], ecx
    inc     r14
    inc     rax
    jmp     .seg_tok_lp
.seg_tok_done:
    mov     r13, r8
    jmp     .seg_next

.seg_text:
    lea     r8, [r13 + rdx]             ; end of data
    cmp     r8, r12
    ja      .err
    cmp     ecx, SEG_TEXT
    jne     .seg_chat
    ; raw text: BPE without template; base tokens need len <= free slots
    mov     edi, WE_PROMPT_LEN
    mov     eax, MAX_PROMPT_TOKENS
    sub     rax, r14
    cmp     rdx, rax
    ja      .err
    lea     rdi, [rbx + r13]
    mov     rsi, rdx
    mov     rcx, rax
    mov     rdx, [rbp + CTX_BUF_PROMPT]
    lea     rdx, [rdx + r14*4]
    mov     r13, r8
    call    tok_encode_bpe
    add     r14, rax
    jmp     .seg_next

.seg_chat:
    cmp     ecx, SEG_CHAT
    jne     .err
    ; user turn through the CLI chat template (tok_build_chat_prompt): it
    ; reserves 16 slots and would silently truncate longer text.
    mov     edi, WE_PROMPT_LEN
    lea     rax, [rdx + r14 + 16]
    cmp     rax, MAX_PROMPT_TOKENS
    ja      .err
    mov     edi, WE_FIELD               ; NUL bytes are not allowed
    lea     rsi, [rbx + r13]
    lea     r9, [rel w_text]
    xor     eax, eax
.seg_chat_cp:
    cmp     rax, rdx
    jae     .seg_chat_cp_done
    movzx   ecx, byte [rsi + rax]
    test    ecx, ecx
    jz      .err
    mov     [r9 + rax], cl
    inc     rax
    jmp     .seg_chat_cp
.seg_chat_cp_done:
    mov     byte [r9 + rax], 0
    mov     r13, r8
    mov     rdi, r9
    mov     rsi, [rbp + CTX_BUF_PROMPT]
    lea     rsi, [rsi + r14*4]
    mov     edx, MAX_PROMPT_TOKENS
    sub     rdx, r14
    xor     ecx, ecx                    ; raw = 0
    mov     r8d, [rbx]
    and     r8d, WF_THINK
    call    tok_build_chat_prompt
    add     r14, rax
.seg_next:
    dec     r15
    jmp     .seg
.seg_done:
    mov     edi, WE_SEGMENT
    cmp     r13, r12                    ; no trailing bytes
    jne     .err
    mov     edi, WE_EMPTY
    test    r14, r14
    jz      .err
    mov     edi, WE_PROMPT_LEN
    cmp     r14, [rbp + CTX_MAX_SEQ]
    ja      .err

    ; ---- apply the request and run it ----
    mov     eax, [rbx + 4]
    mov     [rel opt_max_tok], rax
    mov     eax, [rbx + 8]
    mov     [rel opt_temp], eax
    mov     eax, [rbx + 12]
    mov     [rel opt_topp], eax
    test    dword [rbx], WF_SEED        ; reseed (0 -> 1, as --seed)
    jz      .no_seed
    mov     rax, [rbx + 16]
    test    rax, rax
    jnz     .store_seed
    mov     eax, 1
.store_seed:
    mov     [rel opt_rng], rax
.no_seed:
    test    dword [rbx], WF_RESET       ; new conversation
    jz      .no_reset
    mov     qword [rel g_chat_pos], 0
.no_reset:
    mov     dword [rel w_stop], 0
    mov     dword [rel w_flags], 0
    mov     dword [rel w_exit], 0
    mov     rdi, r14
    call    run_tokens

    ; DONE: {u32 stop, flags, n_prompt, n_gen, u64 prefill_ns, decode_ns,
    ;        u32 ctx_pos, max_seq}
    lea     rbx, [rel w_tx]
    mov     eax, [rel w_stop]
    mov     [rbx + 8], eax
    mov     eax, [rel w_flags]
    mov     [rbx + 12], eax
    mov     rax, [rel w_n_prompt]
    mov     [rbx + 16], eax
    mov     rax, [rel w_n_gen]
    mov     [rbx + 20], eax
    mov     rax, [rel tm_prefill_end]
    sub     rax, [rel tm_prefill_start]
    mov     [rbx + 24], rax
    mov     rax, [rel tm_decode_end]
    sub     rax, [rel tm_decode_start]
    mov     [rbx + 32], rax
    mov     rax, [rel w_pos]
    mov     [rbx + 40], eax
    mov     rax, [rbp + CTX_MAX_SEQ]
    mov     [rbx + 44], eax
    mov     edi, WT_DONE
    mov     esi, 40
    call    w_send_tx
    mov     eax, [rel w_exit]
    test    eax, eax
    jz      .loop
    cmp     eax, 1
    je      _start.shutdown             ; stdin closed during generation
    mov     edi, WE_PROTOCOL
    jmp     .fatal

.err:                                   ; edi = code; request rejected
    call    w_send_error
    jmp     .loop
.fatal:                                 ; edi = code; cannot resync
    call    w_send_error
    mov     edi, EXIT_WORKER
    call    sys_exit_group

; ============================================================================
; void run_tokens(uint64 n_prompt in rdi)
; Runs prefill (from g_chat_pos) + streaming decode + optional KV-cache close
; ============================================================================
run_tokens:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 6 pushes + 8 + ret(8) = 64 -> 16B aligned

    mov     r12, rdi                    ; r12 = n_prompt
    lea     rbp, [rel g_ctx]

    ; Multi-turn KV-cache bounds check (chat mode only)
    cmp     dword [rel opt_chat], 0
    je      .ctx_room_ok
    mov     rax, [rel g_chat_pos]
    test    rax, rax
    jz      .ctx_room_ok
    lea     rcx, [rax + r12 + 64]
    cmp     rcx, [rbp + CTX_MAX_SEQ]
    jb      .ctx_room_ok
    mov     qword [rel g_chat_pos], 0
    mov     dword [rel w_flags], WD_CTX_RESET
    cmp     dword [rel opt_worker], 0
    jne     .ctx_room_ok
    mov     edi, 2
    lea     rsi, [rel msg_ctx_full]
    call    write_cstr
.ctx_room_ok:
    mov     rax, [rbp + CTX_MAX_SEQ]
    cmp     r12, rax
    jbe     .prompt_len_ok
    mov     r12, rax
.prompt_len_ok:

    ; Print PROMPT_TOKENS if requested
    cmp     dword [rel opt_print_toks], 0
    je      .do_prefill
    mov     edi, 2
    lea     rsi, [rel msg_ptoks]
    call    write_cstr
    mov     rdi, [rbp + CTX_BUF_PROMPT]
    mov     rsi, r12
    call    write_tok_csv_stderr

    ; ========================================================================
    ; PREFILL PHASE
    ; ========================================================================
.do_prefill:
    call    sys_clock_ns
    mov     [rel tm_prefill_start], rax

    ; Optional: --dump-all-logits writes float32 logits for EVERY prompt position
    mov     qword [rel dump_all_fd], -1
    mov     rdi, [rel opt_dump_all]
    test    rdi, rdi
    jz      .prefill_init
    call    sys_openat_wr
    mov     [rel dump_all_fd], rax
.prefill_init:
    mov     r13, [rel g_chat_pos]       ; pos = g_chat_pos
    xor     ebx, ebx                    ; i = 0
    mov     r14, [rbp + CTX_BUF_PROMPT]
.prefill_lp:
    cmp     rbx, r12
    jae     .prefill_done
    cmp     dword [rel opt_worker], 0
    je      .prefill_tok
    call    w_poll_cancel
    test    eax, eax
    jnz     .rt_prefill_cancel
.prefill_tok:
    mov     edi, [r14 + rbx*4]          ; token_id
    mov     rsi, r13                    ; pos
    lea     rax, [rbx + 1]
    xor     edx, edx
    cmp     rax, r12
    sete    dl                          ; compute_logits = (i == n_prompt - 1)
    cmp     qword [rel dump_all_fd], 0
    jl      .pf_fwd
    mov     edx, 1                      ; dump-all: logits at every position
.pf_fwd:
    call    transformer_forward
    mov     rdi, [rel dump_all_fd]
    test    rdi, rdi
    js      .pf_next
    mov     rsi, [rbp + CTX_BUF_LOGITS]
    mov     rdx, [rbp + CTX_VOCAB_SIZE]
    shl     rdx, 2
    call    sys_write_all
.pf_next:
    inc     rbx
    inc     r13
    jmp     .prefill_lp

.prefill_done:
    call    sys_clock_ns
    mov     [rel tm_prefill_end], rax

    ; Optional: dump raw float32 logits after prefill for exact verification
    mov     rdi, [rel opt_dump_logits]
    test    rdi, rdi
    jz      .sample_first
    call    sys_openat_wr
    test    rax, rax
    js      .sample_first
    mov     r15, rax                    ; dump fd
    mov     edi, r15d
    mov     rsi, [rbp + CTX_BUF_LOGITS]
    mov     rdx, [rbp + CTX_VOCAB_SIZE]
    shl     rdx, 2
    call    sys_write_all
    mov     rdi, r15
    call    sys_close

    ; Sample first generated token from prefill logits
.sample_first:
    call    pick_next_token
    mov     r14, rax                    ; r14 = next_tok

    ; ========================================================================
    ; DECODE PHASE
    ; ========================================================================
    call    sys_clock_ns
    mov     [rel tm_decode_start], rax

    mov     dword [rsp], 0              ; last_tok_unfed = 0
    xor     r15d, r15d                  ; n_gen = 0
    mov     rbx, [rel opt_max_tok]
.decode_lp:
    cmp     r15, rbx
    jae     .stop_max
    ; Stop on EOS (<|im_end|> or <|endoftext|>)
    cmp     r14, [rbp + CTX_EOS_1]
    je      .stop_eos
    cmp     r14, [rbp + CTX_EOS_2]
    je      .stop_eos

    ; Record & stream token to stdout immediately (worker: TOKEN frame, then
    ; cancel poll)
    mov     rax, [rbp + CTX_BUF_GEN]
    mov     [rax + r15*4], r14d
    inc     r15

    mov     rdi, r14
    cmp     dword [rel opt_worker], 0
    jne     .emit_worker
    call    tok_write_stdout
    jmp     .emitted
.emit_worker:
    call    w_emit_token
    test    eax, eax
    jnz     .decode_done_unfed          ; cancelled; w_stop already set
.emitted:

    ; Check if we reached max_tok or max_seq
    cmp     r15, rbx
    jae     .stop_max_unfed
    cmp     r13, [rbp + CTX_MAX_SEQ]
    jae     .stop_ctx

    ; Forward pass for generated token at position r13
    mov     rdi, r14
    mov     rsi, r13
    mov     edx, 1                      ; compute_logits = 1
    call    transformer_forward
    inc     r13

    call    pick_next_token
    mov     r14, rax
    jmp     .decode_lp

.stop_max_unfed:
    mov     dword [rel w_stop], WS_MAX_TOKENS
    jmp     .decode_done_unfed
.stop_max:
    mov     dword [rel w_stop], WS_MAX_TOKENS
    jmp     .decode_done
.stop_eos:
    mov     dword [rel w_stop], WS_EOS
    jmp     .decode_done
.stop_ctx:
    mov     dword [rel w_stop], WS_CTX_FULL
    jmp     .decode_done
.decode_done_unfed:
    mov     dword [rsp], 1
.decode_done:
    call    sys_clock_ns
    mov     [rel tm_decode_end], rax

    ; Trailing newline on stdout (not in worker mode)
    cmp     dword [rel opt_worker], 0
    jne     .nl_done
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    mov     edx, 1
    call    sys_write_all
.nl_done:

    ; In --chat mode, close assistant turn in KV-cache with <|im_end|> + \n
    cmp     dword [rel opt_chat], 0
    je      .after_kv_close

    cmp     dword [rsp], 0
    je      .close_eot
    cmp     r13, [rbp + CTX_MAX_SEQ]
    jae     .save_chat_pos
    mov     rdi, r14
    mov     rsi, r13
    xor     edx, edx
    call    transformer_forward
    inc     r13

.close_eot:
    cmp     dword [rel opt_raw], 0
    jne     .save_chat_pos
    lea     rax, [r13 + 2]
    cmp     rax, [rbp + CTX_MAX_SEQ]
    jae     .save_chat_pos
%ifdef QWEN35
    mov     edi, [rbp + CTX_TOK_IM_END]
%else
    mov     edi, TOK_IM_END
%endif
    mov     rsi, r13
    xor     edx, edx
    call    transformer_forward
    inc     r13
%ifdef QWEN35
    mov     edi, [rbp + CTX_TOK_NL]
%else
    mov     edi, TOK_NL
%endif
    mov     rsi, r13
    xor     edx, edx
    call    transformer_forward
    inc     r13
.save_chat_pos:
    mov     [rel g_chat_pos], r13
.after_kv_close:
    cmp     dword [rel opt_worker], 0
    jne     .rt_worker_ret

    ; Print GEN_TOKENS if requested
    cmp     dword [rel opt_print_toks], 0
    je      .print_stats
    mov     edi, 2
    lea     rsi, [rel msg_gtoks]
    call    write_cstr
    mov     rdi, [rbp + CTX_BUF_GEN]
    mov     rsi, r15
    call    write_tok_csv_stderr

    ; Print performance summary to stderr
.print_stats:
    ; Prefill stats
    mov     edi, 2
    lea     rsi, [rel msg_prefill]
    call    write_cstr
    mov     edi, 2
    mov     rsi, r12
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_in]
    call    write_cstr

    mov     rax, [rel tm_prefill_end]
    sub     rax, [rel tm_prefill_start]
    test    rax, rax
    jnz     .pf_nz
    mov     rax, 1
.pf_nz:
    vcvtsi2sd xmm0, xmm0, rax           ; dt_ns
    vdivsd  xmm1, xmm0, [rel d_1e6]     ; ms
    vmovsd  [rel tm_tmp], xmm0
    mov     edi, 2
    vmovapd xmm0, xmm1
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [rel msg_ms_open]
    call    write_cstr
    vcvtsi2sd xmm0, xmm0, r12
    vmulsd  xmm0, xmm0, [rel d_1e9]
    vdivsd  xmm0, xmm0, [rel tm_tmp]    ; tok/s
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [rel msg_tps_end]
    call    write_cstr

    ; Decode stats
    mov     edi, 2
    lea     rsi, [rel msg_decode]
    call    write_cstr
    mov     edi, 2
    mov     rsi, r15
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_in]
    call    write_cstr

    mov     rax, [rel tm_decode_end]
    sub     rax, [rel tm_decode_start]
    test    rax, rax
    jnz     .dec_nz
    mov     rax, 1
.dec_nz:
    vcvtsi2sd xmm0, xmm0, rax           ; dt_ns
    vmovsd  [rel tm_tmp], xmm0
    vdivsd  xmm0, xmm0, [rel d_1e6]     ; ms
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [rel msg_ms_open]
    call    write_cstr
    mov     rax, r15
    cmp     rax, 1
    jbe     .dec_cnt_ok
    dec     rax                         ; exact number of decode forward passes
.dec_cnt_ok:
    vcvtsi2sd xmm0, xmm0, rax
    vmulsd  xmm0, xmm0, [rel d_1e9]
    vdivsd  xmm0, xmm0, [rel tm_tmp]
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [rel msg_tps_thr]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rel opt_threads]
    call    write_u64

    cmp     dword [rel opt_chat], 0
    je      .stats_close_single
    mov     edi, 2
    lea     rsi, [rel msg_ctx_lbl]
    call    write_cstr
    mov     edi, 2
    mov     rsi, r13
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_slash]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rbp + CTX_MAX_SEQ]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_nl]
    mov     edx, 1
    call    sys_write_all
    jmp     .rt_done

.stats_close_single:
    mov     edi, 2
    lea     rsi, [rel msg_close_nl]
    call    write_cstr

.rt_done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

    ; Worker mode: cancel (or EOF on stdin) during prefill. The KV cache holds
    ; a partial prompt, so it is discarded (g_chat_pos = 0).
.rt_prefill_cancel:
    call    sys_clock_ns
    mov     [rel tm_prefill_end], rax
    mov     [rel tm_decode_start], rax
    mov     [rel tm_decode_end], rax
    mov     r12, rbx                    ; prompt tokens processed
    xor     r15d, r15d
    xor     r13d, r13d
    mov     qword [rel g_chat_pos], 0
    or      dword [rel w_flags], WD_KV_DISCARDED
    ; fall through
.rt_worker_ret:
    mov     [rel w_n_prompt], r12
    mov     [rel w_n_gen], r15
    mov     [rel w_pos], r13
    jmp     .rt_done

; ----------------------------------------------------------------------------
; int64 read_stdin_line(char *buf in rdi, uint64 max_len in rsi)
; Raw Linux SYS_read(0, ...) line reader. Returns len >= 0, or -1 on EOF.
; ----------------------------------------------------------------------------
read_stdin_line:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 16                     ; 3 pushes (24) + 16 + ret(8) = 48 -> 16B aligned
    mov     r12, rdi
    lea     r13, [rsi - 1]
    xor     ebx, ebx
.rd_lp:
    xor     edi, edi                    ; fd = 0 (stdin)
    mov     rsi, rsp
    mov     edx, 1
    mov     eax, SYS_read
    syscall
    cmp     rax, -4                     ; EINTR
    je      .rd_lp
    test    rax, rax
    jle     .rd_eof
    movzx   eax, byte [rsp]
    cmp     al, 10                      ; '\n'
    je      .rd_done
    cmp     al, 13                      ; '\r'
    je      .rd_lp
    cmp     rbx, r13
    jae     .rd_lp
    mov     [r12 + rbx], al
    inc     rbx
    jmp     .rd_lp
.rd_eof:
    test    rbx, rbx
    jnz     .rd_done
    mov     rax, -1
    jmp     .rd_ret
.rd_done:
    mov     byte [r12 + rbx], 0
    mov     rax, rbx
.rd_ret:
    add     rsp, 16
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint64 pick_next_token(void) -> rax
; Greedy argmax when opt_temp <= 0.0f, else temperature + top-p sampling.
; ----------------------------------------------------------------------------
pick_next_token:
    lea     rax, [rel g_ctx]
    vmovss  xmm0, [rel opt_temp]
    vxorps  xmm1, xmm1, xmm1
    vucomiss xmm0, xmm1
    ja      .sample
    mov     rdi, [rax + CTX_BUF_LOGITS]
%ifdef QWEN35
    mov     rsi, [rax + CTX_SAMPLE_N]   ; ids below the header's argmax_limit
%else
    mov     rsi, [rax + CTX_VOCAB_SIZE]
%endif
    jmp     argmax_f32
.sample:
    mov     rdi, [rax + CTX_BUF_LOGITS]
    mov     rsi, [rax + CTX_BUF_PROBS]
%ifdef QWEN35
    mov     rdx, [rax + CTX_SAMPLE_N]
%else
    mov     rdx, [rax + CTX_VOCAB_SIZE]
%endif
    vmovss  xmm1, [rel opt_topp]
    lea     rcx, [rel opt_rng]
    jmp     sample_top_p

; ----------------------------------------------------------------------------
; void write_tok_csv_stderr(const uint32 *toks, uint64 count)
; ----------------------------------------------------------------------------
write_tok_csv_stderr:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    xor     ebx, ebx
.lp:
    cmp     rbx, r13
    jae     .done
    test    rbx, rbx
    jz      .num
    mov     edi, 2
    lea     rsi, [rel msg_comma]
    mov     edx, 1
    call    sys_write_all
.num:
    mov     edi, 2
    mov     esi, [r12 + rbx*4]
    call    write_u64
    inc     rbx
    jmp     .lp
.done:
    mov     edi, 2
    lea     rsi, [rel msg_nl]
    mov     edx, 1
    call    sys_write_all
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; int64 w_read_exact(void *buf in rdi, uint64 n in rsi) -> rax
; Reads exactly n bytes from fd 0 (retries short reads and EINTR).
; 0 = done, 1 = EOF/error before the first byte, 2 = EOF/error after it.
; ----------------------------------------------------------------------------
w_read_exact:
    mov     r8, rdi
    mov     r9, rsi
    xor     r10d, r10d                  ; got
.lp:
    cmp     r10, r9
    jae     .ok
    xor     edi, edi                    ; fd = 0 (stdin)
    lea     rsi, [r8 + r10]
    mov     rdx, r9
    sub     rdx, r10
    mov     eax, SYS_read
    syscall
    cmp     rax, -4                     ; EINTR
    je      .lp
    test    rax, rax
    jle     .eof
    add     r10, rax
    jmp     .lp
.eof:
    mov     eax, 1
    test    r10, r10
    jz      .ret
    mov     eax, 2                      ; some bytes were read
.ret:
    ret
.ok:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; void w_send_tx(uint32 type in edi, uint64 payload_len in rsi)
; Sends the frame whose payload the caller put at w_tx + 8. Exits on a write
; error (front end gone).
; ----------------------------------------------------------------------------
w_send_tx:
    sub     rsp, 8
    lea     rax, [rel w_tx]
    mov     [rax], esi
    shl     edi, 8
    or      edi, W_VERSION              ; u8 version, u8 type, u16 0
    mov     [rax + 4], edi
    lea     rdx, [rsi + 8]
    mov     rsi, rax
    mov     edi, 1
    call    sys_write_all
    test    rax, rax
    jnz     w_write_failed
    add     rsp, 8
    ret

w_write_failed:
    mov     edi, EXIT_WORKER
    call    sys_exit_group

; ----------------------------------------------------------------------------
; void w_send_error(uint32 code in edi): ERROR {u32 code, u32 len, msg}
; ----------------------------------------------------------------------------
w_send_error:
    push    rbx
    lea     rax, [rel w_tx]
    mov     [rax + 8], edi
    lea     rcx, [rel w_err_tab]
    mov     edi, edi
    mov     rbx, [rcx + rdi*8]          ; message (code < table size)
    mov     rdi, rbx
    call    str_len
    lea     rdx, [rel w_tx]
    mov     [rdx + 12], eax
    xor     ecx, ecx                    ; copy message after the code
.cp:
    cmp     rcx, rax
    jae     .send
    movzx   esi, byte [rbx + rcx]
    mov     [rdx + rcx + 16], sil
    inc     rcx
    jmp     .cp
.send:
    lea     rsi, [rax + 8]
    mov     edi, WT_ERROR
    call    w_send_tx
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint64 w_emit_token(uint64 token in rdi) -> rax = 1 to stop generation
; TOKEN frame {u32 id, u32 nbytes, bytes}, then w_poll_cancel.
; ----------------------------------------------------------------------------
w_emit_token:
    push    rbx
    push    r12
    push    r13                         ; 3 pushes -> 16B aligned
    mov     rbx, rdi
    xor     r12d, r12d                  ; byte offset
    xor     r13d, r13d                  ; byte count
    lea     rax, [rel g_ctx]
    cmp     rbx, [rax + CTX_VOCAB_SIZE]
    jae     .hdr
    mov     rcx, [rax + CTX_TOK_OFFS_PTR]
    mov     edx, [rcx + rbx*4]          ; start offset
    mov     esi, [rcx + rbx*4 + 4]      ; end offset
    cmp     esi, edx
    jbe     .hdr
    mov     r12d, edx
    sub     esi, edx
    mov     r13d, esi
.hdr:
    lea     rsi, [rel w_tx]
    lea     eax, [r13 + 8]
    mov     [rsi], eax
    mov     dword [rsi + 4], W_VERSION | (WT_TOKEN << 8)
    mov     [rsi + 8], ebx
    mov     [rsi + 12], r13d
    mov     edi, 1
    mov     edx, 16
    call    sys_write_all
    test    rax, rax
    jnz     w_write_failed
    test    r13, r13
    jz      .poll
    lea     rax, [rel g_ctx]
    mov     rsi, [rax + CTX_TOK_BYTES_PTR]
    add     rsi, r12
    mov     rdx, r13
    mov     edi, 1
    call    sys_write_all
    test    rax, rax
    jnz     w_write_failed
.poll:
    call    w_poll_cancel
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint64 w_poll_cancel(void) -> rax = 1 to stop generation
; Non-blocking check of stdin between tokens (ppoll, zero timeout). A CANCEL
; frame stops with WS_CANCELLED; EOF stops with WS_CANCELLED and w_exit = 1
; (shut down after DONE); any other frame stops with WS_ERROR and w_exit = 2
; (DONE, then ERROR WE_PROTOCOL, then exit). Frame: [rsp] timespec {0, 0},
; [rsp+16] struct pollfd {fd 0, POLLIN}.
; ----------------------------------------------------------------------------
w_poll_cancel:
    sub     rsp, 40                     ; 40 + ret(8) = 48 -> 16B aligned
    xor     eax, eax
    mov     [rsp], rax
    mov     [rsp + 8], rax
    mov     rax, 1 << 32                ; fd = 0, events = POLLIN, revents = 0
    mov     [rsp + 16], rax
    lea     rdi, [rsp + 16]
    mov     esi, 1
    mov     rdx, rsp
    xor     r10d, r10d
    xor     r8d, r8d
    mov     eax, SYS_ppoll
    syscall
    test    rax, rax
    jle     .none                       ; nothing pending (or EINTR / error)
    lea     rdi, [rel w_rx_hdr]
    mov     esi, 8
    call    w_read_exact
    test    eax, eax
    jz      .got_hdr
    mov     dword [rel w_exit], 1       ; EOF: front end gone
    mov     eax, WS_CANCELLED
    jmp     .stop
.got_hdr:
    mov     rax, [rel w_rx_hdr]
    mov     rcx, (W_VERSION | (WT_CANCEL << 8)) << 32
    cmp     rax, rcx                    ; len 0, version 1, CANCEL, reserved 0
    mov     eax, WS_CANCELLED
    je      .stop
    mov     dword [rel w_exit], 2
    mov     eax, WS_ERROR
.stop:
    mov     [rel w_stop], eax
    mov     eax, 1
    add     rsp, 40
    ret
.none:
    xor     eax, eax
    add     rsp, 40
    ret

section .rodata
align 8
d_1e6:          dq 1000000.0
d_1e9:          dq 1000000000.0
w_err_tab:
    dq      w_e0, w_e1, w_e2, w_e3, w_e4, w_e5, w_e6, w_e7, w_e8, w_e9, w_e10, w_e11
w_temp_max:     dd 100.0                ; max temperature
w_one:          dd 1.0
w_e0:           db "ok", 0
w_e1:           db "bad frame header", 0
w_e2:           db "unsupported protocol version", 0
w_e3:           db "frame too large", 0
w_e4:           db "unknown frame type", 0
w_e5:           db "invalid request field", 0
w_e6:           db "malformed segment list", 0
w_e7:           db "token id out of range", 0
w_e8:           db "prompt too long", 0
w_e9:           db "empty prompt", 0
w_e10:          db "unexpected frame during generation", 0
w_e11:          db "truncated frame", 0


flg_m:          db "-m", 0
flg_p:          db "-p", 0
flg_n:          db "-n", 0
flg_t:          db "-t", 0
flg_c:          db "-c", 0
flg_think:      db "--think", 0
flg_raw:        db "--raw", 0
flg_tokens:     db "--tokens", 0
flg_temp:       db "--temp", 0
flg_topp:       db "--topp", 0
flg_seed:       db "--seed", 0
flg_dump:       db "--dump-logits", 0
flg_dump_all:   db "--dump-all-logits", 0
flg_ptoks:      db "--print-tokens", 0
flg_chat:       db "--chat", 0
flg_worker:     db "--worker", 0
flg_pretok:     db "--pretok", 0
flg_nopretok:   db "--no-pretok", 0
flg_h:          db "-h", 0
flg_help:       db "--help", 0
flg_cpus:       db "--cpus", 0
flg_cg_root:    db "--cgroup-root", 0
flg_proc_cg:    db "--proc-cgroup", 0

cmd_quit:       db "/quit", 0
cmd_exit_slash: db "/exit", 0
cmd_exit:       db "exit", 0
cmd_clear:      db "/clear", 0
cmd_new:        db "/new", 0
cmd_reset:      db "/reset", 0
cmd_think:      db "/think", 0
cmd_nothink:    db "/nothink", 0

def_prompt:     db "Hello!", 0
msg_nl:         db 10
msg_comma:      db ","
msg_slash:      db "/", 0
msg_ptoks:      db "PROMPT_TOKENS:", 0
msg_gtoks:      db "GEN_TOKENS:", 0
msg_prefill:    db "[asm-llm] prefill: ", 0
msg_decode:     db "[asm-llm] decode : ", 0
msg_in:         db " tok in ", 0
msg_ms_open:    db " ms (", 0
msg_tps_end:    db " tok/s)", 10, 0
msg_tps_thr:    db " tok/s, threads=", 0
msg_ctx_lbl:    db ") ctx=", 0
msg_close_nl:   db ")", 10, 0
msg_chat_help:  db "Interactive Multi-Turn Chat (/clear, /think, /nothink, /quit)", 10, 0
msg_chat_prompt: db 10, "asm-llm> ", 0
msg_chat_cleared: db "[chat] history cleared (ctx=0/", 0
msg_ctx_full:   db "[chat] context full, resetting KV-cache", 10, 0
msg_think_on:   db "[mode] think=1", 10, 0
msg_think_off:  db "[mode] think=0", 10, 0
msg_err_model:  db "error: failed to load .asmbin model", 10, 0
msg_err_prompt: db "error: empty prompt", 10, 0
%if AVX1
msg_err_cpu:    db "error: CPU lacks AVX, SSSE3 or SSE4.1 support", 10, 0
%else
msg_err_cpu:    db "error: CPU lacks AVX2, FMA or F16C support", 10, 0
%endif
msg_usage:
%if AVX1
    db "asm-llm (pure x86-64 AVX1 Qwen3-0.6B Q8_0, zero libc)", 10
%else
    db "asm-llm (pure x86-64 AVX2/FMA Qwen3-0.6B Q8_0, zero libc)", 10
%endif
    db "Usage: asm-llm -m <model.asmbin> [options]", 10
    db "  -m <path>            Path to .asmbin model (required)", 10
    db "  -p <prompt>          Prompt text (default: Hello!)", 10
    db "  -n <max_tokens>      Max generated tokens (default: 128)", 10
    db "  -t <threads>         Thread count (default: auto)", 10
    db "  -c <ctx_len>         Max context / KV cache length (default: 2048)", 10
    db "  --chat               Interactive multi-turn chat (preserves KV-cache)", 10
    db "  --think              Enable Qwen3 <think> reasoning mode", 10
    db "  --raw                Do not wrap prompt in Qwen3 chat template", 10
    db "  --tokens <csv>       Pass exact comma-separated token IDs", 10
    db "  --temp <float>       Temperature (0.0 = greedy, default: 0.0)", 10
    db "  --topp <float>       Top-p threshold when temp > 0 (default: 0.95)", 10
    db "  --seed <uint>        PRNG seed for sampling (default: 42)", 10
    db "  --dump-logits <path> Dump float32 prefill logits to file", 10
    db "  --print-tokens       Print prompt & generated token IDs to stderr", 10, 0

section .bss
alignb 8
opt_model:        resq 1
opt_prompt:       resq 1
opt_max_tok:      resq 1
opt_threads:      resq 1
opt_ctx_len:      resq 1
opt_tokens_csv:   resq 1
opt_dump_logits:  resq 1
opt_dump_all:     resq 1
dump_all_fd:      resq 1
opt_rng:          resq 1
g_chat_pos:       resq 1
opt_temp:         resd 1
opt_topp:         resd 1
opt_think:        resd 1
opt_raw:          resd 1
opt_chat:         resd 1
opt_has_prompt:   resd 1
opt_print_toks:   resd 1
opt_worker:       resd 1
alignb 8
tm_prefill_start: resq 1
tm_prefill_end:   resq 1
tm_decode_start:  resq 1
tm_decode_end:    resq 1
tm_tmp:           resq 1
w_n_prompt:       resq 1
w_n_gen:          resq 1
w_pos:            resq 1
w_stop:           resd 1
w_flags:          resd 1
w_exit:           resd 1
alignb 16
w_rx_hdr:         resb 16
w_tx:             resb 256
w_rx:             resb W_MAX_PAYLOAD
w_text:           resb MAX_PROMPT_TOKENS + 16
g_line_buf:       resb 4096
