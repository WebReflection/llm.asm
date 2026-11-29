// ============================================================================
// q8sel.inc -- run-time Q8 kernel selection (included by matmul.s in the
// Q8_RTSEL=1 build, the default fast build; see DESIGN.md "Run-time kernel
// selection").
//
// The kernels (all A5, so all give V19's bytes):
//   0 r1legacy  q8k_r1legacy      one row, x86-style prefetch (V2 walk)
//   1 r1none    q8k_r1none        one row, no software prefetch
//   2 r2pf512   q8k_r2pf512       two rows, 512 B prefetch per row stream (V15 walk)
//   3 il16sdot  q8i_range_il16    4-row interleaved copy made at load, sdot, IL 16
//   4 il8mmla   q8i_range_il8m    same with smmla, IL 8; needs HWCAP2_I8MM
//
// Startup (main.s, before model_init): q8_rt_init picks the kernel from the
// MIDR_EL1 table below and the thread count, or takes the one forced with
// --kernel. q8_prepare_model (q8il.inc) then makes the interleaved copies, only
// for kernels 3 and 4. After that the state below is read-only; worker threads
// are created later, which orders these writes before their first read.
//
// NUMA (q8_numa_init, before model_init): with more than one NUMA node online
// and at least Q8_NUMA_MIN_THREADS threads (or --numa-interleave=1)
// q8_prepare_model copies every matmul weight matrix
// into anonymous memory allocated under set_mempolicy(MPOL_INTERLEAVE, online
// nodes) and registers the copies in q8_tab, so the plain kernels read the
// copies; the interleaved kernels' copies are made under the same policy.
// ============================================================================

        .equ    Q8K_R1LEGACY, 0
        .equ    Q8K_R1NONE, 1
        .equ    Q8K_R2PF512, 2
        .equ    Q8K_IL16SDOT, 3
        .equ    Q8K_IL8MMLA, 4
        .equ    Q8K_N, 5
        .equ    Q8K_DEFAULT, Q8K_R2PF512        // unknown CPU, MIDR unreadable, Apple
        .equ    Q8_HWCAP2_I8MM_BIT, 13          // arch/arm64/include/uapi/asm/hwcap.h
        .equ    Q8_SEL_ANY, 0xFFFF
        .equ    Q8_SYS_SET_MEMPOLICY, 237       // include/uapi/asm-generic/unistd.h
        .equ    Q8_MPOL_DEFAULT, 0              // include/uapi/linux/mempolicy.h
        .equ    Q8_MPOL_INTERLEAVE, 3
        .equ    Q8_MAXNODE, 65                  // the kernel reads maxnode - 1 = 64 bits
        // Automatic NUMA copy: more than one node online AND at least this
        // many threads. Measured on 2-node Graviton5 (Qwen3-0.6B, tok/s,
        // copy off / on): 1T 49.7 / 46.1, 2T 88.5 / 83.0, 3T 104.2 / 119.6,
        // 4T 129.8 / 147.0, 8T 196.7 / 241.8, 16T 191.2 / 320.4. The copy
        // costs 6-7% at 1-2 threads and wins from 3 up.
        .equ    Q8_NUMA_MIN_THREADS, 3

        .global matmul_q8_0_range
        .global q8_kernel_lookup
        .global q8_kernel_name_of
        .global q8_kernel_name
        .global q8_kernel_set
        .global q8_kernel_test
        .global q8_rt_init
        .global q8_numa_init

// ----------------------------------------------------------------------------
// Selection table: THE place where the kernel choice per CPU lives.
// Row: implementer (MIDR[31:24]), part number (MIDR[15:4], Q8_SEL_ANY = any
// part), T, kernel when threads <= T, kernel when threads > T. First match
// wins; no match -> Q8K_DEFAULT. "threads" is the -t value clamped to [1, 64]
// (the pool size asked for). Each row comes from measurement: native decode
// throughput (real Qwen3-0.6B weights) of the tune-a64 builds of these
// kernels, on AWS Graviton2 (N1), Graviton3 (V1), Graviton4 (V2) and
// Graviton5 (V3) instances, done outside this repository; the Apple row from
// the Apple M5 one-thread measurements in DESIGN.md "Variants" (2 rows with
// 512 B prefetch best). Summary in DESIGN.md "Run-time kernel selection".
// If il8mmla is chosen on a CPU without HWCAP2_I8MM, il16sdot is used.
// ----------------------------------------------------------------------------
.macro  Q8SEL impl, part, t, k_le, k_gt
        .hword  \impl, \part
        .byte   \t, \k_le, \k_gt, 0
.endm
        .section .rodata
        .balign 8
q8_sel_tab:
        Q8SEL   0x41, 0xd0c, 64, Q8K_R1LEGACY, Q8K_R1LEGACY  // Neoverse N1 (Graviton2): r1legacy
        Q8SEL   0x41, 0xd40,  8, Q8K_IL16SDOT, Q8K_R2PF512   // Neoverse V1 (Graviton3): il16sdot <= 8 threads
        Q8SEL   0x41, 0xd4f, 64, Q8K_IL8MMLA,  Q8K_IL8MMLA   // Neoverse V2 (Graviton4): il8mmla
        Q8SEL   0x41, 0xd84,  2, Q8K_IL16SDOT, Q8K_R1NONE    // Neoverse V3 (Graviton5): il16sdot <= 2 threads
        Q8SEL   0x61, Q8_SEL_ANY, 64, Q8K_R2PF512, Q8K_R2PF512 // Apple: r2pf512
        .hword  0, 0                                         // end
        .byte   0, 0, 0, 0

// Kernel descriptors: name, function for registered (copied) W, function for
// any other W, repack function (0: no copy).
        .balign 8
q8_kdesc:
        .quad   q8_kn0, q8k_r1legacy, q8k_r1legacy, 0
        .quad   q8_kn1, q8k_r1none, q8k_r1none, 0
        .quad   q8_kn2, q8k_r2pf512, q8k_r2pf512, 0
        .quad   q8_kn3, q8i_range_il16, q8k_r2pf512, q8_repack_rows_il16
        .quad   q8_kn4, q8i_range_il8m, q8k_r2pf512, q8_repack_rows_il8m
q8_kn0: .asciz  "r1legacy"
q8_kn1: .asciz  "r1none"
q8_kn2: .asciz  "r2pf512"
q8_kn3: .asciz  "il16sdot"
q8_kn4: .asciz  "il8mmla"
q8_midr_path:
        .asciz  "/sys/devices/system/cpu/cpu0/regs/identification/midr_el1"
q8_node_path:
        .asciz  "/sys/devices/system/node/online"

        .data
        .balign 8
q8_hit_fn:      .quad   q8k_r2pf512             // W found in q8_tab: x0 = the copy
q8_miss_fn:     .quad   q8k_r2pf512             // any other W
q8_rp_fn:       .quad   0                       // repack for q8_register (0: none)
q8_sel_id:      .quad   Q8K_DEFAULT
q8_hwcap2:      .quad   0
q8_test_mode:   .quad   0                       // kernel-test drivers: repack misses on the fly
q8_numa_on:     .quad   0                       // copy weights under an interleave policy
q8_numa_mask:   .quad   0                       // online nodes 0..63
        .text

// ----------------------------------------------------------------------------
// matmul_q8_0_range (x0 W, x1 x, x2 out, x3 K, x4 r0, x5 r1): W in the copy
// table -> q8_hit_fn on the copy, otherwise q8_miss_fn on W. The table is
// sorted by W (q8_register), so this is a binary search. Clobbers x1 (the
// unused x argument), x6-x8, x16, x17 before the kernel runs.
// ----------------------------------------------------------------------------
        .type matmul_q8_0_range, %function
matmul_q8_0_range:
        subs    x6, x5, x4
        b.le    9f
        adrp    x16, q8_tab_n
        ldr     x7, [x16, :lo12:q8_tab_n]       // hi
        cbz     x7, 91f
        adrp    x16, q8_tab
        add     x16, x16, :lo12:q8_tab
        mov     x6, #0                          // lo
90:
        cmp     x6, x7
        b.hs    91f
        add     x17, x6, x7
        lsr     x17, x17, #1                    // mid
        add     x8, x16, x17, lsl #4
        ldr     x1, [x8]
        cmp     x1, x0
        b.eq    92f
        b.hi    93f
        add     x6, x17, #1
        b       90b
93:
        mov     x7, x17
        b       90b
91:
        adrp    x16, q8_miss_fn
        ldr     x16, [x16, :lo12:q8_miss_fn]
        br      x16
92:
        ldr     x0, [x8, #8]
        adrp    x16, q8_hit_fn
        ldr     x16, [x16, :lo12:q8_hit_fn]
        br      x16
9:
        ret
        .size matmul_q8_0_range, . - matmul_q8_0_range

// ----------------------------------------------------------------------------
// const char *q8_kernel_name_of(x0 id): name, or 0 for id >= Q8K_N. Leaf.
// const char *q8_kernel_name(void): name of the selected kernel. Leaf.
// ----------------------------------------------------------------------------
        .type q8_kernel_name, %function
q8_kernel_name:
        adrp    x0, q8_sel_id
        ldr     x0, [x0, :lo12:q8_sel_id]
        .type q8_kernel_name_of, %function
q8_kernel_name_of:
        cmp     x0, #Q8K_N
        b.hs    1f
        adrp    x9, q8_kdesc
        add     x9, x9, :lo12:q8_kdesc
        lsl     x0, x0, #5
        ldr     x0, [x9, x0]
        ret
1:
        mov     x0, #0
        ret
        .size q8_kernel_name_of, . - q8_kernel_name_of
        .size q8_kernel_name, . - q8_kernel_name

// ----------------------------------------------------------------------------
// int64 q8_kernel_lookup(x0 name): kernel id, or -1 for an unknown name.
// ----------------------------------------------------------------------------
        .type q8_kernel_lookup, %function
q8_kernel_lookup:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, #0
1:
        mov     x0, x20
        bl      q8_kernel_name_of
        cbz     x0, 2f
        mov     x1, x19
        bl      str_eq
        cbnz    x0, 3f
        add     x20, x20, #1
        b       1b
2:
        mov     x20, #-1
3:
        mov     x0, x20
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size q8_kernel_lookup, . - q8_kernel_lookup

// ----------------------------------------------------------------------------
// int64 q8_kernel_set(x0 id): make kernel id the selected one. Returns 0, or
// -1 (nothing changed) if id is out of range or is il8mmla and q8_hwcap2 has
// no HWCAP2_I8MM. Leaf. Must run before q8_prepare_model and tp_init.
// ----------------------------------------------------------------------------
        .type q8_kernel_set, %function
q8_kernel_set:
        cmp     x0, #Q8K_N
        b.hs    8f
        cmp     x0, #Q8K_IL8MMLA
        b.ne    1f
        adrp    x9, q8_hwcap2
        ldr     x9, [x9, :lo12:q8_hwcap2]
        tbz     x9, #Q8_HWCAP2_I8MM_BIT, 8f     // never execute smmla without it
1:
        adrp    x9, q8_kdesc
        add     x9, x9, :lo12:q8_kdesc
        add     x9, x9, x0, lsl #5
        ldp     x10, x11, [x9, #8]              // hit, miss
        ldr     x12, [x9, #24]                  // repack
        cbz     x12, 2f
        adrp    x13, q8_test_mode
        ldr     x13, [x13, :lo12:q8_test_mode]
        cbz     x13, 2f
        adrp    x11, q8i_scratch                // test drivers: unregistered W
        add     x11, x11, :lo12:q8i_scratch     // repacked per call, same kernel
2:
        adrp    x9, q8_hit_fn
        str     x10, [x9, :lo12:q8_hit_fn]
        adrp    x9, q8_miss_fn
        str     x11, [x9, :lo12:q8_miss_fn]
        adrp    x9, q8_rp_fn
        str     x12, [x9, :lo12:q8_rp_fn]
        adrp    x9, q8_sel_id
        str     x0, [x9, :lo12:q8_sel_id]
        mov     x0, #0
        ret
8:
        mov     x0, #-1
        ret
        .size q8_kernel_set, . - q8_kernel_set

// ----------------------------------------------------------------------------
// int64 q8_kernel_test(x0 hwcap2, x1 id): for single-threaded kernel-test
// drivers (tests/kt_sel.s): unregistered matrices go through the selected
// kernel too (il16sdot / il8mmla repack them per call). Returns as
// q8_kernel_set.
// ----------------------------------------------------------------------------
        .type q8_kernel_test, %function
q8_kernel_test:
        adrp    x9, q8_hwcap2
        str     x0, [x9, :lo12:q8_hwcap2]
        mov     x9, #1
        adrp    x10, q8_test_mode
        str     x9, [x10, :lo12:q8_test_mode]
        mov     x0, x1
        b       q8_kernel_set
        .size q8_kernel_test, . - q8_kernel_test

// ----------------------------------------------------------------------------
// uint64 q8_parse_hex(x0 str): optional blanks, optional 0x/0X, hex digits
// (stops at the first other byte). Leaf; clobbers x9-x11.
// ----------------------------------------------------------------------------
        .type q8_parse_hex, %function
q8_parse_hex:
        mov     x9, x0
        mov     x0, #0
1:
        ldrb    w10, [x9]
        cmp     w10, #' '
        b.eq    2f
        cmp     w10, #9
        b.ne    3f
2:
        add     x9, x9, #1
        b       1b
3:
        cmp     w10, #'0'
        b.ne    4f
        ldrb    w10, [x9, #1]
        orr     w10, w10, #0x20
        cmp     w10, #'x'
        b.ne    4f
        add     x9, x9, #2
4:
        ldrb    w10, [x9], #1
        sub     w11, w10, #'0'
        cmp     w11, #9
        b.ls    5f
        orr     w10, w10, #0x20
        sub     w11, w10, #'a'
        cmp     w11, #5
        b.hi    6f
        add     w11, w11, #10
5:
        lsl     x0, x0, #4
        add     x0, x0, x11
        b       4b
6:
        ret
        .size q8_parse_hex, . - q8_parse_hex

// ----------------------------------------------------------------------------
// int64 q8_rt_init(x0 hwcap2, x1 threads (clamped to [1, 64]), x2 forced
// kernel id or -1, x3 MIDR override string or 0): select the kernel.
// Not forced: MIDR_EL1 from x3 (test hook --midr) or from sysfs (unreadable
// -> 0, which matches no row), then q8_sel_tab. Returns 0, or 1 when the
// forced kernel needs i8mm and the CPU lacks it (nothing selected).
// ----------------------------------------------------------------------------
        .type q8_rt_init, %function
q8_rt_init:
        stp     x29, x30, [sp, #-112]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]             // buffer at sp+48 .. sp+111
        adrp    x9, q8_hwcap2
        str     x0, [x9, :lo12:q8_hwcap2]
        mov     x19, x0                         // hwcap2
        mov     x20, x1                         // threads
        tbnz    x2, #63, 1f
        mov     x0, x2
        bl      q8_kernel_set
        cmp     x0, #0
        cset    x0, ne
        b       9f
1:
        cbz     x3, 2f
        mov     x0, x3
        bl      q8_parse_hex
        b       4f
2:
        adrp    x0, q8_midr_path
        add     x0, x0, :lo12:q8_midr_path
        bl      sys_openat_ro
        mov     x21, x0
        mov     x0, #0
        tbnz    x21, #63, 4f                    // unreadable: MIDR 0, no row
        mov     x0, x21
        add     x1, sp, #48
        mov     x2, #63
        mov     x8, #SYS_read
        svc     #0
        mov     x22, x0
        mov     x0, x21
        bl      sys_close
        mov     x0, #0
        tbnz    x22, #63, 4f
        add     x9, sp, #48
        strb    wzr, [x9, x22]
        mov     x0, x9
        bl      q8_parse_hex
4:
        // table walk: x0 = MIDR
        ubfx    x10, x0, #24, #8                // implementer
        ubfx    x11, x0, #4, #12                // part number
        adrp    x9, q8_sel_tab
        add     x9, x9, :lo12:q8_sel_tab
        mov     x0, #Q8K_DEFAULT
5:
        ldrh    w12, [x9]
        cbz     w12, 7f
        ldrh    w13, [x9, #2]
        cmp     x12, x10
        b.ne    6f
        mov     w14, #Q8_SEL_ANY
        cmp     w13, w14
        b.eq    51f
        cmp     x13, x11
        b.ne    6f
51:
        ldrb    w12, [x9, #4]                   // T
        ldrb    w13, [x9, #5]                   // threads <= T
        ldrb    w14, [x9, #6]                   // threads > T
        cmp     x20, x12
        csel    x0, x13, x14, ls
        b       7f
6:
        add     x9, x9, #8
        b       5b
7:
        cmp     x0, #Q8K_IL8MMLA
        b.ne    8f
        tbnz    x19, #Q8_HWCAP2_I8MM_BIT, 8f
        mov     x0, #Q8K_IL16SDOT               // no i8mm: same layout family, sdot
8:
        bl      q8_kernel_set
        mov     x0, #0
9:
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #112
        ret
        .size q8_rt_init, . - q8_rt_init

// ----------------------------------------------------------------------------
// q8_parse_nodes(x0 str) -> x0 mask of nodes 0..63, x1 number of nodes, from
// a sysfs node list ("0", "0-1", "0,2-3", newline-terminated). Stops at the
// first malformed byte. Leaf; clobbers x9-x14.
// ----------------------------------------------------------------------------
        .type q8_parse_nodes, %function
q8_parse_nodes:
        mov     x9, x0
        mov     x0, #0
        mov     x1, #0
1:
        mov     x10, #0                         // a
        mov     x13, #0                         // digits
2:
        ldrb    w11, [x9]
        sub     w11, w11, #'0'
        cmp     w11, #9
        b.hi    3f
        mov     x12, #10
        madd    x10, x10, x12, x11
        add     x9, x9, #1
        add     x13, x13, #1
        b       2b
3:
        cbz     x13, 9f
        mov     x14, x10                        // b = a
        ldrb    w11, [x9]
        cmp     w11, #'-'
        b.ne    5f
        add     x9, x9, #1
        mov     x14, #0
        mov     x13, #0
4:
        ldrb    w11, [x9]
        sub     w11, w11, #'0'
        cmp     w11, #9
        b.hi    41f
        mov     x12, #10
        madd    x14, x14, x12, x11
        add     x9, x9, #1
        add     x13, x13, #1
        b       4b
41:
        cbz     x13, 9f
5:
        mov     x12, #4095                      // sanity bound on node ids
        cmp     x14, x12
        csel    x14, x12, x14, hi
6:
        cmp     x10, x14
        b.hi    7f
        add     x1, x1, #1
        cmp     x10, #64
        b.hs    61f
        mov     x12, #1
        lsl     x12, x12, x10
        orr     x0, x0, x12
61:
        add     x10, x10, #1
        b       6b
7:
        ldrb    w11, [x9]
        cmp     w11, #','
        b.ne    9f
        add     x9, x9, #1
        b       1b
9:
        ret
        .size q8_parse_nodes, . - q8_parse_nodes

// ----------------------------------------------------------------------------
// int64 q8_numa_init(x0 mode, x1 node list override or 0, x2 threads clamped
// to [1, 64]): mode -1 = auto (on when more than one node is online and
// threads >= Q8_NUMA_MIN_THREADS), 0 = off, 1 = on. The node list is
// /sys/devices/system/node/online (unreadable: no node, so auto is off) unless
// x1 gives one (test hook --numa-online). Returns 0. Must run before
// model_init (q8_prepare_model makes the copies).
// ----------------------------------------------------------------------------
        .type q8_numa_init, %function
q8_numa_init:
        stp     x29, x30, [sp, #-112]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]             // buffer at sp+48 .. sp+111
        mov     x19, x0
        mov     x20, x2                         // threads
        mov     x0, x1
        cbnz    x1, 2f
        add     x9, sp, #48
        strb    wzr, [x9]
        adrp    x0, q8_node_path
        add     x0, x0, :lo12:q8_node_path
        bl      sys_openat_ro
        mov     x21, x0
        add     x0, sp, #48
        tbnz    x21, #63, 2f                    // unreadable: empty list
        mov     x0, x21
        add     x1, sp, #48
        mov     x2, #63
        mov     x8, #SYS_read
        svc     #0
        mov     x22, x0
        mov     x0, x21
        bl      sys_close
        add     x0, sp, #48
        tbnz    x22, #63, 2f
        strb    wzr, [x0, x22]
2:
        bl      q8_parse_nodes
        adrp    x9, q8_numa_mask
        str     x0, [x9, :lo12:q8_numa_mask]
        cmp     x1, #1
        cset    x10, hi                         // auto: more than one node
        cmp     x20, #Q8_NUMA_MIN_THREADS
        csel    x10, x10, xzr, hs               // ... and enough threads
        cmp     x19, #0
        cset    x11, gt                         // forced on
        csel    x10, x10, x11, lt
        adrp    x9, q8_numa_on
        str     x10, [x9, :lo12:q8_numa_on]
        mov     x0, #0
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #112
        ret
        .size q8_numa_init, . - q8_numa_init

// ----------------------------------------------------------------------------
// q8_mempolicy(x0 on): on != 0 -> set_mempolicy(MPOL_INTERLEAVE, q8_numa_mask,
// 65), else set_mempolicy(MPOL_DEFAULT, NULL, 0). The result is ignored: when
// the call fails (ENOSYS / EPERM / EINVAL, e.g. under qemu-user or in a
// restricted container) the copies are still made, with the default policy.
// Leaf; clobbers x0-x2, x8, x9.
// ----------------------------------------------------------------------------
        .type q8_mempolicy, %function
q8_mempolicy:
        cbz     x0, 1f
        mov     x0, #Q8_MPOL_INTERLEAVE
        adrp    x1, q8_numa_mask
        add     x1, x1, :lo12:q8_numa_mask
        mov     x2, #Q8_MAXNODE
        b       2f
1:
        mov     x0, #Q8_MPOL_DEFAULT
        mov     x1, #0
        mov     x2, #0
2:
        mov     x8, #Q8_SYS_SET_MEMPOLICY
        svc     #0
        ret
        .size q8_mempolicy, . - q8_mempolicy
