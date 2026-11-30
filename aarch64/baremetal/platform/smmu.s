// ============================================================================
// smmu.s -- let one PCI function do DMA when an Arm SMMUv3 sits in front of
// it and nobody has set up a translation for it.
//
// On EC2 Graviton the ACPI IORT table can route the ENA function through an
// SMMUv3. iPXE's ENA driver (src/drivers/net/ena.c, ena_smmu_install, with
// include/ipxe/smmu.h and iort.h) handles that by installing a "bypass"
// stream table entry for the device; this file does the same, with the same
// preconditions, and reports on the console what it found:
//   - the IORT maps the function's requester id to an SMMUv3 node
//   - the SMMU is enabled (CR0.SMMUEN)
//   - its stream table is two-level, and the stream id is the first of its
//     level-2 span
//   - the level-1 descriptor for it is empty
// Then: level-1 descriptor = address of one bypass entry | span 1.
// Anything else is left untouched. Not exercised on hardware; QEMU's virt
// machine has an IORT without an SMMU unless iommu=smmuv3 is given.
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .equ    SMMU_CR0,       0x20
        .equ    SMMU_STRTAB_BASE, 0x80
        .equ    SMMU_STRTAB_BASE_CFG, 0x88

        .text
        .global smmu_bypass

.macro  SAY text, reg
        .pushsection .rodata
.Lsm\@: .asciz  "\text"
        .popsection
        mov     x1, \reg
        ADRL    x0, .Lsm\@
        bl      smmu_say
.endm

smmu_say:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, x1
        KPUTS   "smmu: "
        mov     x0, x19
        bl      kputs
        KPUTS   " "
        mov     x0, x20
        bl      kputx
        KPUTS   "\n"
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// smmu_bypass(x0 = PCI requester id: bus << 8 | device << 3 | function)
        .type smmu_bypass, %function
smmu_bypass:
        ENTER
        mov     x19, x0
        movz    w0, #0x4F49
        movk    w0, #0x5452, lsl #16            // "IORT"
        bl      acpi_find
        cbnz    x0, 1f
        SAY     "no IORT table; requester id", x19
        b       .Lret
1:      mov     x20, x0
        ldr     w21, [x20, #36]                 // number of nodes
        ldr     w9, [x20, #40]                  // offset of the first node
        add     x22, x20, x9
        ldr     w9, [x20, #4]
        add     x28, x20, x9                    // end of the table
.Lnode: cbz     w21, .Lnone
        add     x9, x22, #16
        cmp     x9, x28
        b.hi    .Lnone
        ldrb    w9, [x22]
        cmp     w9, #2                          // PCI root complex
        b.ne    .Lnext
        ldr     w23, [x22, #8]                  // id mappings
        ldr     w9, [x22, #12]
        add     x24, x22, x9
.Lmap:  cbz     w23, .Lnext
        ldp     w9, w10, [x24]                  // input base, count - 1
        subs    x11, x19, x9
        b.lo    2f
        cmp     x11, x10
        b.hi    2f
        ldp     w12, w13, [x24, #8]             // output base, output node offset
        add     x25, x11, x12                   // stream id
        add     x26, x20, x13                   // output node
        ldrb    w9, [x26]
        cmp     w9, #4                          // SMMUv3
        b.eq    .Lfound
2:      add     x24, x24, #20
        sub     w23, w23, #1
        b       .Lmap
.Lnext: ldrh    w9, [x22, #1]                   // node length
        cbz     w9, .Lnone
        add     x22, x22, x9
        sub     w21, w21, #1
        b       .Lnode
.Lnone: SAY     "none in front of requester id", x19
        b       .Lret

.Lfound:
        ldr     x27, [x26, #16]                 // SMMU register base
        SAY     "SMMUv3 registers at", x27
        SAY     "stream id", x25
        ldr     w9, [x27, #SMMU_CR0]
        tbnz    w9, #0, 3f
        SAY     "not enabled, nothing to do; CR0", x9
        b       .Lret
3:      ldr     w21, [x27, #SMMU_STRTAB_BASE_CFG]
        ubfx    w9, w21, #16, #2
        cmp     w9, #1                          // two-level stream table
        b.eq    4f
        SAY     "enabled with a linear stream table, left alone; STRTAB_BASE_CFG", x21
        b       .Lret
4:      ubfx    w22, w21, #6, #5                // split
        lsr     x23, x25, x22                   // level-1 index
        lsl     x9, x23, x22
        cmp     x9, x25
        b.eq    5f
        SAY     "stream id is not the first of its span, left alone; STRTAB_BASE_CFG", x21
        b       .Lret
5:      ldr     x9, [x27, #SMMU_STRTAB_BASE]
        and     x9, x9, #0x000FFFFFFFFFFFC0
        add     x24, x9, x23, lsl #3            // level-1 descriptor
        ldr     x9, [x24]
        tst     x9, #0x1F
        b.eq    6f
        SAY     "stream already has a level-1 descriptor, left alone:", x9
        b       .Lret
6:      ADRL    x9, bypass_ste
        orr     x9, x9, #1                      // span: one entry
        str     x9, [x24]
        dsb     sy
        SAY     "bypass entry installed at level-1 descriptor", x24
.Lret:  LEAVE
        .size smmu_bypass, . - smmu_bypass

        .section .data
        .balign 64
bypass_ste:                                     // stream table entry: valid, bypass
        .quad   0x9                             // V | config = bypass
        .quad   0x0000100000000000              // SHCFG: use the incoming attribute
        .quad   0, 0, 0, 0, 0, 0
