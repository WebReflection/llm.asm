// ============================================================================
// hv_call.s -- the one way vmbus.s reaches the Hyper-V hypervisor. Kept apart
// so the off-hardware test (tests/hv_mock.s) can stand in for it.
//
// On ARM64 a hypercall is an SMCCC call made with HVC ([linux]
// arch/arm64/hyperv/hv_core.c, asm/mshyperv.h): x0 = 0x46000001 (yielding
// call, 64-bit, owner "vendor specific hypervisor", function 1), x1 = the
// hypercall control word, x2.. = its arguments. The status comes back in
// x0; register results of HvGetVpRegisters in x6 and x7.
// ============================================================================

        .include "bm.inc"

        .text
        .global hv_hvc

// hv_hvc(x0 = control, x1..x6 = arguments) -> x0 = status, x1 = x6 and
// x2 = x7 as the hypervisor left them. Clobbers x0-x17.
        .type hv_hvc, %function
hv_hvc:
        mov     x7, x6
        mov     x6, x5
        mov     x5, x4
        mov     x4, x3
        mov     x3, x2
        mov     x2, x1
        mov     x1, x0
        movz    x0, #0x0001
        movk    x0, #0x4600, lsl #16
        hvc     #0
        mov     x1, x6
        mov     x2, x7
        ret
        .size hv_hvc, . - hv_hvc
