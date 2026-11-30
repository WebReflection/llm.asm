// ============================================================================
// pci.s -- PCI configuration access through the ECAM window named by the ACPI
// MCFG table (first segment). The firmware has enumerated the buses; BARs are
// used as found, and a BAR it left unassigned can be placed at the start of
// the parent bridge's window (pci_bar_fix).
// ============================================================================

        .include "bm.inc"

        .text
        .global pci_find, pci_bar, pci_enable, pci_bdf, pci_bridge_of, pci_dump
        .global pci_bar_fix, pci_bar_size

// pci_ecam() -> x0 = ECAM base or 0; fills g_pci_ecam / g_pci_bus0 / g_pci_busn
pci_ecam:
        LDG     x0, g_pci_ecam
        cbnz    x0, 2f
        stp     x29, x30, [sp, #-16]!
        movz    w0, #0x434D
        movk    w0, #0x4746, lsl #16            // "MCFG"
        bl      acpi_find
        ldp     x29, x30, [sp], #16
        cbz     x0, 2f
        ldr     w9, [x0, #4]
        cmp     w9, #60
        b.hs    1f
        mov     x0, #0
        ret
1:      ldrb    w9, [x0, #54]                   // first bus
        ldrb    w10, [x0, #55]                  // last bus
        ldr     x0, [x0, #44]                   // base
        STG     x0, g_pci_ecam
        STG     x9, g_pci_bus0
        STG     x10, g_pci_busn
2:      ret

// pci_next(x0 = previous configuration space or 0) -> x0 = next present
// function, or 0 after the last. Clobbers x9-x14.
        .type pci_next, %function
pci_next:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
        bl      pci_ecam
        cbz     x0, 9f
        mov     x9, x0
        LDG     x10, g_pci_bus0
        LDG     x11, g_pci_busn
        sub     x11, x11, x10
        add     x11, x11, #1
        lsl     x11, x11, #8                    // functions in the window
        mov     x12, #0                         // function index (bus << 8 | devfn)
        cbz     x19, 2f
        sub     x12, x19, x9
        lsr     x12, x12, #12
        // single-function device: skip its other functions
        tst     x12, #7
        b.ne    1f
        ldrb    w13, [x19, #0x0E]
        tbnz    w13, #7, 1f
        add     x12, x12, #7
1:      add     x12, x12, #1
2:      cmp     x12, x11
        b.hs    8f
        add     x0, x9, x12, lsl #12
        ldrh    w13, [x0]
        mov     w14, #0xFFFF
        cmp     w13, w14
        b.ne    9f
        tst     x12, #7                         // no function 0: no device
        b.ne    1b
        add     x12, x12, #7
        b       1b
8:      mov     x0, #0
9:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size pci_next, . - pci_next

// pci_find(w0 = vendor, x1 = table of 16-bit device ids ending in 0)
//   -> x0 = configuration space address of the first match, or 0
        .type pci_find, %function
pci_find:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     w19, w0
        mov     x20, x1
        mov     x0, #0
1:      bl      pci_next
        cbz     x0, 9f
        ldr     w9, [x0]
        and     w10, w9, #0xFFFF
        cmp     w10, w19
        b.ne    1b
        lsr     w9, w9, #16
        mov     x10, x20
2:      ldrh    w11, [x10], #2
        cbz     w11, 1b
        cmp     w11, w9
        b.ne    2b
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size pci_find, . - pci_find

// pci_bdf(x0 = configuration space) -> x0 = bus << 8 | device << 3 | function
pci_bdf:
        LDG     x9, g_pci_ecam
        sub     x0, x0, x9
        lsr     x0, x0, #12
        LDG     x9, g_pci_bus0
        add     x0, x0, x9, lsl #8
        ret

// pci_bridge_of(x0 = configuration space) -> x0 = the PCI-PCI bridge whose
// secondary bus the device sits on, or 0 (device on a root bus)
        .type pci_bridge_of, %function
pci_bridge_of:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        bl      pci_bdf
        lsr     x19, x0, #8                     // our bus
        mov     x0, #0
1:      bl      pci_next
        cbz     x0, 9f
        ldrb    w9, [x0, #0x0E]
        and     w9, w9, #0x7F
        cmp     w9, #1                          // header type 1: bridge
        b.ne    1b
        ldrb    w9, [x0, #0x19]                 // secondary bus
        cmp     x9, x19
        b.ne    1b
9:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size pci_bridge_of, . - pci_bridge_of

// pci_bar(x0 = configuration space, w1 = BAR number) -> x0 = memory address
// (0 for an I/O or unassigned BAR). Clobbers x9-x11.
        .type pci_bar, %function
pci_bar:
        add     x9, x0, #0x10
        add     x9, x9, x1, lsl #2
        ldr     w10, [x9]
        mov     x0, #0
        tbnz    w10, #0, 1f                     // I/O space
        and     x0, x10, #0xFFFFFFF0
        ubfx    w11, w10, #1, #2
        cmp     w11, #2                         // 64-bit
        b.ne    1f
        ldr     w11, [x9, #4]
        orr     x0, x0, x11, lsl #32
1:      ret
        .size pci_bar, . - pci_bar

// pci_bar_size(x0 = configuration space, w1 = BAR number) -> x0 = size in
// bytes of a memory BAR (0: I/O space or not implemented). The BAR briefly
// holds all ones; memory decoding is off meanwhile. Clobbers x9-x15.
        .type pci_bar_size, %function
pci_bar_size:
        add     x9, x0, #0x10
        add     x9, x9, x1, lsl #2
        ldr     w10, [x9]                       // as assigned
        mov     x15, #0
        tbnz    w10, #0, 9f                     // I/O space
        ldrh    w11, [x0, #4]
        bic     w12, w11, #2
        strh    w12, [x0, #4]
        mov     w13, #-1
        str     w13, [x9]
        ldr     w14, [x9]
        str     w10, [x9]
        and     w14, w14, #0xFFFFFFF0           // address bits the device implements
        ubfx    w13, w10, #1, #2
        cmp     w13, #2                         // 64-bit
        b.ne    1f
        ldr     w10, [x9, #4]
        mov     w13, #-1
        str     w13, [x9, #4]
        ldr     w13, [x9, #4]
        str     w10, [x9, #4]
        orr     x14, x14, x13, lsl #32
        cbz     x14, 2f
        neg     x15, x14
        b       2f
1:      cbz     w14, 2f
        neg     w15, w14
2:      strh    w11, [x0, #4]
9:      mov     x0, x15
        ret
        .size pci_bar_size, . - pci_bar_size

// pci_bar_fix(x0 = configuration space, w1 = BAR number, w2 = 1 for the
// bridge's prefetchable window, 0 for its memory window)
//   -> x0 = BAR address. A BAR the firmware left at 0 is set to the start of
// the parent bridge's window (the device must be alone behind that bridge,
// as an ENA function is). 0 if that cannot be done.
        .type pci_bar_fix, %function
pci_bar_fix:
        ENTER
        mov     x19, x0
        mov     w20, w1
        mov     w21, w2
        bl      pci_bar
        cbnz    x0, 9f
        add     x22, x19, #0x10
        add     x22, x22, x20, lsl #2
        ldr     w23, [x22]                      // BAR type bits
        tbnz    w23, #0, 8f
        mov     w9, #-1                         // is the BAR implemented at all?
        str     w9, [x22]
        ldr     w9, [x22]
        str     w23, [x22]
        and     w9, w9, #0xFFFFFFF0
        cbz     w9, 8f
        mov     x0, x19
        bl      pci_bridge_of
        cbz     x0, 8f
        mov     x24, x0
        ldrh    w9, [x24, #4]
        orr     w9, w9, #6                      // bridge: memory + bus master
        strh    w9, [x24, #4]
        cbnz    w21, 1f
        ldrh    w9, [x24, #0x20]                // memory base
        and     x9, x9, #0xFFF0
        lsl     x25, x9, #16
        b       2f
1:      ldrh    w9, [x24, #0x24]                // prefetchable base
        and     x10, x9, #0xFFF0
        lsl     x25, x10, #16
        and     w9, w9, #0xF
        cmp     w9, #1                          // 64-bit window
        b.ne    2f
        ldr     w9, [x24, #0x28]
        orr     x25, x25, x9, lsl #32
2:      cbz     x25, 8f
        str     w25, [x22]
        ubfx    w9, w23, #1, #2
        cmp     w9, #2
        b.ne    3f
        lsr     x9, x25, #32
        str     w9, [x22, #4]
3:      mov     x0, x25
        b       9f
8:      mov     x0, #0
9:      LEAVE
        .size pci_bar_fix, . - pci_bar_fix

// pci_enable(x0 = configuration space): memory decode + bus master, INTx off
        .type pci_enable, %function
pci_enable:
        ldrh    w9, [x0, #4]
        mov     w10, #0x406
        orr     w9, w9, w10
        strh    w9, [x0, #4]
        ret
        .size pci_enable, . - pci_enable

// pci_dump(): one console line per PCI function (bring-up trace)
        .type pci_dump, %function
pci_dump:
        ENTER
        bl      pci_ecam
        cbnz    x0, 1f
        KPUTS   "pci: no MCFG table, no configuration access\n"
        b       9f
1:      KPUTS   "pci: ecam "
        LDG     x0, g_pci_ecam
        bl      kputx
        KPUTS   " buses "
        LDG     x0, g_pci_bus0
        bl      kputu
        KPUTS   "-"
        LDG     x0, g_pci_busn
        bl      kputu
        KPUTS   "\n"
        mov     x19, #0
2:      mov     x0, x19
        bl      pci_next
        cbz     x0, 9f
        mov     x19, x0
        KPUTS   "pci: "
        mov     x0, x19
        bl      pci_bdf
        bl      kputx4
        KPUTS   " id "
        ldrh    w0, [x19]
        bl      kputx4
        KPUTS   ":"
        ldrh    w0, [x19, #2]
        bl      kputx4
        KPUTS   " class "
        ldrh    w0, [x19, #0x0A]
        bl      kputx4
        KPUTS   " cmd "
        ldrh    w0, [x19, #4]
        bl      kputx4
        KPUTS   " bar0 "
        ldr     w0, [x19, #0x10]
        bl      kputx
        KPUTS   " bar2 "
        ldr     w0, [x19, #0x18]
        bl      kputx
        KPUTS   "\n"
        b       2b
9:      LEAVE
        .size pci_dump, . - pci_dump

// kputx4(w0): four hex digits
kputx4: stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     w19, w0
        mov     w20, #12
1:      lsr     w0, w19, w20
        and     w0, w0, #15
        cmp     w0, #10
        add     w9, w0, #'0'
        add     w0, w0, #'a' - 10
        csel    w0, w9, w0, lo
        bl      kputc
        subs    w20, w20, #4
        b.pl    1b
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

        .bss
        .balign 8
g_pci_ecam:     .quad 0
g_pci_bus0:     .quad 0
g_pci_busn:     .quad 0
