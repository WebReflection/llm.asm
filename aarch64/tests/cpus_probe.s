// ============================================================================
// cpus_probe.s -- test driver for the pool's usable-CPU count and spin budget
// choice (aarch64/threads.s: tp_usable_cpus, tp_default_threads, tp_init).
// Static, no libc. Links with threads.o and the objects it needs (as
// tp_stress).
//
// Usage: cpus_probe [-c cpus] [-g cgroup_root] [-P proc_cgroup] [-t threads]
//   -c  tp_set_cpus(cpus)           (asm-llm --cpus)
//   -g  tp_set_cgroup_root(dir)     (asm-llm --cgroup-root)
//   -P  tp_set_proc_cgroup(file)    (asm-llm --proc-cgroup)
//   -t  pool size for tp_init (default: tp_default_threads())
// Prints one line on stdout and exits 0:
//   affinity=<A> cgroup=<C> usable=<U> default=<D> threads=<N> spin_us=<S> join_us=<J>
// A = tp_affinity_cpus (0: unreadable), C = tp_cgroup_cpus (0: no limit),
// N = threads in the pool after tp_init. Usage errors: exit 2.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "constants.inc"

        .text
        .global _start

.macro  ADDR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm

// print " <label>" then the value in x0
.macro  FIELD label, reg
        mov     x25, \reg
        mov     x0, #1
        ADDR    x1, \label
        bl      write_cstr
        mov     x0, #1
        mov     x1, x25
        bl      write_u64
.endm

_start:
        ldr     x19, [sp]                       // argc
        add     x20, sp, #8                     // argv
        mov     x23, #0                         // -c (0 = none)
        mov     x24, #0                         // -g (0 = default)
        mov     x26, #-1                        // -t (-1 = default)
        mov     x21, #1
.Larg:
        cmp     x21, x19
        b.hs    .Ldone_args
        ldr     x22, [x20, x21, lsl #3]
        ldrb    w9, [x22]
        cmp     w9, #'-'
        b.ne    .Lusage
        ldrb    w27, [x22, #1]
        ldrb    w9, [x22, #2]
        cbnz    w9, .Lusage
        add     x21, x21, #1
        cmp     x21, x19
        b.hs    .Lusage
        ldr     x0, [x20, x21, lsl #3]
        add     x21, x21, #1
        cmp     w27, #'g'
        b.ne    3f
        mov     x24, x0
        b       .Larg
3:
        cmp     w27, #'P'
        b.ne    1f
        ADDR    x9, proc_arg
        str     x0, [x9]
        b       .Larg
1:
        mov     x28, x0
        bl      parse_u64
        cmp     w27, #'c'
        b.ne    2f
        mov     x23, x0
        b       .Larg
2:
        cmp     w27, #'t'
        b.ne    .Lusage
        mov     x26, x0
        b       .Larg

.Ldone_args:
        mov     x0, x23
        bl      tp_set_cpus
        mov     x0, x24
        bl      tp_set_cgroup_root
        ADDR    x9, proc_arg
        ldr     x0, [x9]
        bl      tp_set_proc_cgroup

        bl      tp_affinity_cpus
        FIELD   s_aff, x0
        bl      tp_cgroup_cpus
        FIELD   s_cg, x0
        bl      tp_usable_cpus
        FIELD   s_usable, x0
        bl      tp_default_threads
        mov     x27, x0
        FIELD   s_def, x27
        cmn     x26, #1
        csel    x0, x27, x26, eq
        bl      tp_init
        bl      tp_get_nthreads
        FIELD   s_thr, x0
        bl      tp_get_spin_us
        mov     x27, x1
        FIELD   s_spin, x0
        FIELD   s_join, x27
        mov     x0, #1
        ADDR    x1, s_nl
        bl      write_cstr
        bl      tp_shutdown
        mov     x0, #0
        bl      sys_exit_group

.Lusage:
        mov     x0, #2
        ADDR    x1, s_usage
        bl      write_cstr
        mov     x0, #2
        bl      sys_exit_group

        .section .rodata
s_aff:    .asciz "affinity="
s_cg:     .asciz " cgroup="
s_usable: .asciz " usable="
s_def:    .asciz " default="
s_thr:    .asciz " threads="
s_spin:   .asciz " spin_us="
s_join:   .asciz " join_us="
s_nl:     .asciz "\n"
s_usage:  .asciz "usage: cpus_probe [-c cpus] [-g cgroup_root] [-P proc_cgroup] [-t threads]\n"

        .bss
        .balign 8
proc_arg: .skip 8                               // -P value (0 = default)
