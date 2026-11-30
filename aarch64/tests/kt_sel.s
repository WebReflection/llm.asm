// ============================================================================
// kt_sel.s -- kernel-test hook for the run-time selection build (Q8_RTSEL=1).
// Linked into kt_a64 (which calls q8_test_setup first thing, if present) to
// make every matmul_q8_0_range call of the driver run kernel KT_KERNEL
// (--defsym KT_KERNEL=<id>, ids in q8sel.inc), including the il16sdot /
// il8mmla interleaved kernels (unregistered matrices are repacked per call).
// HWCAP2 comes from the auxiliary vector, so il8mmla fails cleanly (exit 7)
// on a CPU without i8mm instead of running smmla. --defsym KT_Q4KERNEL=<id>
// does the same for the Q4 kernel (q4il repacks unregistered matrices per call).
// ============================================================================

        .arch   armv8.2-a
        .include "constants.inc"

        .ifndef KT_KERNEL
        .set    KT_KERNEL, 0
        .endif
        .equ    AT_NULL, 0
        .equ    AT_HWCAP2, 26

        .text
        .global q8_test_setup
// void q8_test_setup(x0 = initial sp of the process)
        .type q8_test_setup, %function
q8_test_setup:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ldr     x9, [x0]                        // argc
        add     x10, x0, #8
        add     x10, x10, x9, lsl #3
        add     x10, x10, #8                    // envp
1:
        ldr     x11, [x10], #8
        cbnz    x11, 1b
        mov     x12, #0
2:
        ldp     x11, x13, [x10], #16
        cbz     x11, 3f
        cmp     x11, #AT_HWCAP2
        b.ne    2b
        mov     x12, x13
3:
        mov     x0, x12
        mov     x1, #KT_KERNEL
        bl      q8_kernel_test
        cbnz    x0, 4f
        .ifdef  KT_Q4KERNEL                     // Q4 kernel id (q8sel.inc), same way
        mov     x0, #KT_Q4KERNEL
        bl      q4_kernel_test
        cbnz    x0, 4f
        .endif
        ldp     x29, x30, [sp], #16
        ret
4:
        mov     x0, #2
        adrp    x1, msg_fail
        add     x1, x1, :lo12:msg_fail
        mov     x2, #(msg_fail_end - msg_fail)
        mov     x8, #SYS_write
        svc     #0
        mov     x0, #7
        mov     x8, #SYS_exit_group
        svc     #0
        .size q8_test_setup, . - q8_test_setup

        .section .rodata
msg_fail:
        .ascii  "kt_sel: kernel not available on this CPU (q8_kernel_test failed)\n"
msg_fail_end:
