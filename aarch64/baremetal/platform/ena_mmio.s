// ============================================================================
// ena_mmio.s -- the three ways ena.s touches the device. Kept apart so the
// off-hardware test (tests/ena_mock.s) can stand in for the card.
// ============================================================================

        .include "bm.inc"

        .text
        .global ena_rd32, ena_wr32, ena_llq_put, g_ena_regs, g_ena_mem

// ena_rd32(w0 = register offset) -> w0. Clobbers x9.
ena_rd32:
        LDG     x9, g_ena_regs
        ldr     w0, [x9, x0]
        ret

// ena_wr32(w0 = register offset, w1 = value). Clobbers x9.
ena_wr32:
        LDG     x9, g_ena_regs
        str     w1, [x9, x0]
        ret

// ena_llq_put(x0 = entry in device memory, x1 = 128-byte entry): sixteen
// 64-bit writes, lowest address first. Clobbers x9, x10.
ena_llq_put:
        mov     x9, #16
1:      ldr     x10, [x1], #8
        str     x10, [x0], #8
        subs    x9, x9, #1
        b.ne    1b
        dmb     ish
        ret

        .bss
        .balign 8
g_ena_regs:     .quad 0
g_ena_mem:      .quad 0
