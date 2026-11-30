// ============================================================================
// gvnic_mmio.s -- the three ways gvnic.s touches the device (registers,
// doorbells, MSI-X table). Kept apart so the off-hardware test
// (tests/gvnic_mock.s) can stand in for the card. Values are passed as the
// bus carries them; gvnic.s does the byte swapping.
// ============================================================================

        .include "bm.inc"

        .text
        .global gv_rd32, gv_wr32, gv_wr16

// gv_rd32(x0 = address) -> w0
gv_rd32:
        ldr     w0, [x0]
        ret

// gv_wr32(x0 = address, w1 = value)
gv_wr32:
        str     w1, [x0]
        ret

// gv_wr16(x0 = address, w1 = value)
gv_wr16:
        strh    w1, [x0]
        ret
