// ============================================================================
// mmu.s -- the platform's own identity map.
//
// The firmware's page tables are only guaranteed to cover what the firmware
// used. This map covers the whole physical address space, so the console
// UART, PCI configuration space, device BARs (also ones the platform assigns
// itself) and an SMMU can be reached without knowing how the firmware mapped
// them.
//
// 4 KiB granule, 48-bit input (or the CPU's physical size if smaller):
//   1 GiB that is all RAM in the UEFI memory map   normal memory block
//   1 GiB with no RAM                              device block (nGnRE, no execute)
//   1 GiB with both                                level-2 table, 2 MiB blocks
//                                                  (a 2 MiB piece with any RAM is normal)
// RAM = every memory-map type except reserved, MMIO and PAL code. Normal
// memory is read/write/execute: there is no W^X here.
// mmu_init() builds the tables (plat_alloc) and switches to them; the values
// go to g_sysregs for the other cores.
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .equ    GIB,            0x40000000
        .equ    BLK_NORMAL,     0x701           // block, attr 0, inner shareable, AF
        .equ    BLK_DEVICE,     0x405           // block, attr 1, AF (+ XN bits, set below)
        .equ    MAIR_VALUE,     0x04FF          // attr 0: normal write-back, attr 1: device nGnRE

        .text
        .global mmu_init

// ram_in(x0 = start, x1 = end) -> x0 = bytes of RAM in [start, end).
// Clobbers x9-x16.
ram_in:
        ADRL    x9, g_mmap_buf
        LDG     x10, g_mmap_size
        add     x10, x9, x10
        LDG     x11, g_mmap_desc_size
        mov     x12, #0
        cbz     x11, 3f
1:      add     x13, x9, x11
        cmp     x13, x10
        b.hi    3f
        ldr     w14, [x9]                       // type
        cbz     w14, 2f                         // reserved
        cmp     w14, #11                        // MMIO, MMIO port space, PAL code
        b.lo    11f
        cmp     w14, #13
        b.ls    2f
11:     ldr     x14, [x9, #8]                   // start
        ldr     x15, [x9, #24]
        add     x15, x14, x15, lsl #12          // end
        cmp     x14, x0
        csel    x14, x14, x0, hi                // max(start, lo)
        cmp     x15, x1
        csel    x15, x15, x1, lo                // min(end, hi)
        subs    x16, x15, x14
        b.ls    2f
        add     x12, x12, x16
2:      mov     x9, x13
        b       1b
3:      mov     x0, x12
        ret

// mmu_init() -> x0 = 0, or 1 if there is no memory for the tables (the
// firmware's map then stays in use).
        .type mmu_init, %function
mmu_init:
        ENTER
        // physical address bits, at most 48
        mrs     x9, id_aa64mmfr0_el1
        and     x19, x9, #15                    // PARange
        cmp     x19, #5
        mov     x10, #5
        csel    x19, x19, x10, lo
        ADRL    x10, pa_bits
        ldrb    w20, [x10, x19]
        mov     x21, #1
        sub     x10, x20, #30
        lsl     x21, x21, x10                   // GiB to map
        // attribute bits that depend on the exception level
        LDG     w9, g_el2
        mov     x27, #0
        mov     x28, #(3 << 53)                 // EL1: UXN | PXN on device memory
        cbz     w9, 1f
        mov     x27, #(1 << 6)                  // EL2: AP[1] is RES1
        mov     x28, #(1 << 54)                 //      XN
1:      mov     x0, #4096
        bl      plat_alloc
        cbz     x0, .Lfail
        mov     x22, x0                         // level 0
        mov     x23, #0                         // GiB index
        mov     x24, #0                         // current level 1 table
.Lgib:  cmp     x23, x21
        b.hs    .Lswitch
        tst     x23, #511
        b.ne    2f
        mov     x0, #4096
        bl      plat_alloc
        cbz     x0, .Lfail
        mov     x24, x0
        orr     x9, x24, #3                     // table descriptor
        lsr     x10, x23, #9
        str     x9, [x22, x10, lsl #3]
2:      lsl     x25, x23, #30                   // base address
        mov     x0, x25
        mov     x1, #GIB
        add     x1, x25, x1
        bl      ram_in
        and     x26, x23, #511
        cbnz    x0, 3f
        mov     x9, #BLK_DEVICE
        orr     x9, x9, x28
        b       4f
3:      mov     x9, #GIB
        cmp     x0, x9
        b.ne    5f
        mov     x9, #BLK_NORMAL
4:      orr     x9, x9, x27
        orr     x9, x9, x25
        str     x9, [x24, x26, lsl #3]
        b       .Lnext
5:      // mixed: 2 MiB blocks
        mov     x0, #4096
        bl      plat_alloc
        cbz     x0, .Lfail
        mov     x19, x0                         // level 2 (PARange no longer needed)
        orr     x9, x19, #3
        str     x9, [x24, x26, lsl #3]
        mov     x26, #0
6:      add     x0, x25, x26, lsl #21
        add     x1, x0, #0x200000
        bl      ram_in
        mov     x9, #BLK_NORMAL
        cbnz    x0, 7f
        mov     x9, #BLK_DEVICE
        orr     x9, x9, x28
7:      orr     x9, x9, x27
        add     x10, x25, x26, lsl #21
        orr     x9, x9, x10
        str     x9, [x19, x26, lsl #3]
        add     x26, x26, #1
        cmp     x26, #512
        b.lo    6b
        mrs     x9, id_aa64mmfr0_el1            // restore PARange for the TCR
        and     x19, x9, #15
        cmp     x19, #5
        mov     x10, #5
        csel    x19, x19, x10, lo
.Lnext: add     x23, x23, #1
        b       .Lgib

.Lswitch:
        mov     x2, #MAIR_VALUE
        ADRL    x12, g_sysregs
        LDG     w9, g_el2
        dsb     sy
        cbnz    w9, 8f
        // ---- EL1: MMU off, new registers, MMU on (code runs identity mapped) ----
        ldr     x1, =0x803510                   // T0SZ 16, WB walks, inner shareable, 4K, EPD1
        orr     x1, x1, x19, lsl #32            // IPS
        mrs     x3, sctlr_el1
        bic     x4, x3, #1
        msr     sctlr_el1, x4
        isb
        msr     mair_el1, x2
        msr     tcr_el1, x1
        msr     ttbr0_el1, x22
        isb
        tlbi    vmalle1
        dsb     nsh
        isb
        bic     x3, x3, #(1 << 19)              // no WXN: normal memory is RWX
        mov     x4, #0x1005                     // M, C, I
        orr     x3, x3, x4
        msr     sctlr_el1, x3
        isb
        b       9f
8:      // ---- EL2 ----
        ldr     x1, =0x80803510                 // as above, RES1 bits 31 and 23
        orr     x1, x1, x19, lsl #16            // PS
        mrs     x3, sctlr_el2
        bic     x4, x3, #1
        msr     sctlr_el2, x4
        isb
        msr     mair_el2, x2
        msr     tcr_el2, x1
        msr     ttbr0_el2, x22
        isb
        tlbi    alle2
        dsb     nsh
        isb
        bic     x3, x3, #(1 << 19)
        mov     x4, #0x1005
        orr     x3, x3, x4
        msr     sctlr_el2, x3
        isb
9:      str     x3, [x12, #0]                   // for the other cores (smp.s)
        str     x1, [x12, #8]
        str     x22, [x12, #16]
        str     x2, [x12, #24]
        mov     x0, #0
        b       10f
.Lfail: mov     x0, #1
10:     LEAVE
        .size mmu_init, . - mmu_init
        .ltorg

        .section .rodata
pa_bits:        .byte 32, 36, 40, 42, 44, 48
