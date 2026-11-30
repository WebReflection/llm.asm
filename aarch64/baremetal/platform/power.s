// ============================================================================
// power.s -- the stop request of the machine's owner (the "power button").
//
// A cloud stop or a monitor's system_powerdown reaches an ACPI guest as a
// power-button event. Two sources are understood, both found by scanning the
// AML of the DSDT (and the SSDTs) for fixed byte patterns, with no AML
// interpreter:
//
//   GED    Generic Event Device "ACPI0013" as QEMU builds it: the first
//          SystemMemory OperationRegion after the _HID is a 32-bit event
//          register; reading it returns and clears the pending events, bit 1
//          is "power down".
//   PL061  ARM GPIO block "ARMH0061" with an _AEI event pin: the base comes
//          from the Memory32Fixed descriptor after the _HID, the pin from the
//          GpioInt descriptor. With several event pins the one whose _Exx /
//          _Lxx method does Notify(.., 0x80) is taken. The pin is set to
//          latch both edges in the raw interrupt status; its interrupt stays
//          masked in the PL061.
//
// Nothing here takes an interrupt: power_poll() reads the source at most
// every POLL_NS from the loops that already poll the network card and the
// console. LLM.CFG:
//
//   power=off | ged:HEXADDR | pl061:HEXADDR,PIN    instead of the scan
//   stop_ms=N    how long a request in flight may keep running after the
//                stop request (default 2000)
//
// After a stop request the TCP layer refuses new connections, the request in
// flight ends (cut short at stop_ms), and power_off() calls PSCI SYSTEM_OFF
// whatever onexit= says.
// ============================================================================

        .include "bm.inc"

        .equ    KIND_GED,       1
        .equ    KIND_PL061,     2
        .equ    POLL_NS,        5000000
        .equ    DEF_STOP_MS,    2000
        .equ    LATE_NS,        1000000000
        .equ    MAX_PINS,       8
        .equ    GPIODIR,        0x400
        .equ    GPIOIS,         0x404
        .equ    GPIOIBE,        0x408
        .equ    GPIOIE,         0x410
        .equ    GPIORIS,        0x414
        .equ    GPIOIC,         0x41C

        .text
        .global power_init, power_poll, power_request, power_expired, power_late, power_off
        .global g_power_at, g_power_cut

// memfind(x0 = start, x1 = end, x2 = pattern, x3 = length) -> x0 = match or 0
// Clobbers x9-x13.
memfind:
        sub     x1, x1, x3
1:      cmp     x0, x1
        b.hi    4f
        mov     x9, #0
2:      cmp     x9, x3
        b.hs    3f
        ldrb    w10, [x0, x9]
        ldrb    w11, [x2, x9]
        cmp     w10, w11
        b.ne    5f
        add     x9, x9, #1
        b       2b
5:      add     x0, x0, #1
        b       1b
3:      ret
4:      mov     x0, #0
        ret

// scan_table(x0 = ACPI table) -> x0 = KIND_* or 0, x1 = base, x2 = pin
// x19 = table, x20 = end, x21 = device _HID, x22 = scan limit, x23 = base
scan_table:
        ENTER
        mov     x19, x0
        ldr     w9, [x19, #4]
        add     x20, x19, x9
        // ---- Generic Event Device ----
        mov     x0, x19
        mov     x1, x20
        ADRL    x2, s_hid_ged
        mov     x3, #8
        bl      memfind
        cbz     x0, .Lst_pl061
        mov     x21, x0
        add     x22, x21, #1024
        cmp     x22, x20
        csel    x22, x22, x20, lo
        sub     x22, x22, #16
1:      cmp     x21, x22
        b.hs    .Lst_pl061
        ldrb    w9, [x21]                       // OpRegion: 5B 80 name space offset
        cmp     w9, #0x5B
        b.ne    2f
        ldrb    w9, [x21, #1]
        cmp     w9, #0x80
        b.ne    2f
        ldrb    w9, [x21, #6]                   // SystemMemory
        cbnz    w9, 2f
        ldrb    w9, [x21, #7]
        cmp     w9, #0x0C                       // DWord constant
        b.eq    3f
        cmp     w9, #0x0E                       // QWord constant
        b.eq    4f
2:      add     x21, x21, #1
        b       1b
3:      ldur    w1, [x21, #8]
        b       5f
4:      ldur    x1, [x21, #8]
5:      mov     x0, #KIND_GED
        mov     x2, #0
        b       .Lst_ret

        // ---- PL061 with an event pin ----
.Lst_pl061:
        mov     x0, x19
        mov     x1, x20
        ADRL    x2, s_hid_pl061
        mov     x3, #8
        bl      memfind
        cbz     x0, .Lst_none
        mov     x21, x0
        add     x22, x21, #2048
        cmp     x22, x20
        csel    x22, x22, x20, lo
        sub     x22, x22, #32
        mov     x24, x21
1:      cmp     x24, x22                        // Memory32Fixed: 86 09 00 rw base length
        b.hs    .Lst_none
        ldrb    w9, [x24]
        cmp     w9, #0x86
        b.ne    2f
        ldurh   w9, [x24, #1]
        cmp     w9, #9
        b.eq    3f
2:      add     x24, x24, #1
        b       1b
3:      ldur    w23, [x24, #4]
        // GpioInt descriptors: 8C length(2) revision 1, type 0 (interrupt),
        // pin table at offset 23
        ADRL    x25, g_pins
        mov     x26, #0                         // pins found
        mov     x24, x21
4:      cmp     x24, x22
        b.hs    6f
        ldrb    w9, [x24]
        cmp     w9, #0x8C
        b.ne    5f
        ldrb    w9, [x24, #3]
        cmp     w9, #1
        b.ne    5f
        ldrb    w9, [x24, #4]
        cbnz    w9, 5f
        ldurh   w9, [x24, #14]
        cmp     w9, #23
        b.ne    5f
        ldurh   w9, [x24, #23]
        cmp     x26, #MAX_PINS
        b.hs    6f
        str     x9, [x25, x26, lsl #3]
        add     x26, x26, #1
        ldurh   w9, [x24, #1]
        add     x24, x24, x9
        add     x24, x24, #3
        b       4b
5:      add     x24, x24, #1
        b       4b
6:      STG     x26, g_npins
        cbz     x26, .Lst_none
        // the pin whose event method notifies 0x80 (power button pressed)
        mov     x27, #0
7:      cmp     x27, x26
        b.hs    12f
        ldr     x28, [x25, x27, lsl #3]
        cmp     x28, #255
        b.hi    11f
        ADRL    x9, g_mname                     // "_Exx", then "_Lxx"
        mov     w10, #'_'
        strb    w10, [x9]
        mov     w10, #'E'
        strb    w10, [x9, #1]
        ADRL    x11, s_hex
        lsr     x12, x28, #4
        ldrb    w12, [x11, x12]
        strb    w12, [x9, #2]
        and     x12, x28, #15
        ldrb    w12, [x11, x12]
        strb    w12, [x9, #3]
8:      mov     x0, x19
        mov     x1, x20
        ADRL    x2, g_mname
        mov     x3, #4
        bl      memfind
        cbz     x0, 10f
        add     x9, x0, #4                      // look for Notify (86 name 0A 80)
        add     x10, x9, #40
        cmp     x10, x20
        csel    x10, x10, x20, lo
        mov     x11, #0                         // seen the Notify opcode
9:      add     x12, x9, #1
        cmp     x12, x10
        b.hs    10f
        ldrb    w13, [x9]
        cmp     w13, #0x86
        csinc   x11, x11, xzr, ne
        ldrh    w13, [x9]
        add     x9, x9, #1
        mov     w14, #0x800A
        cmp     w13, w14
        b.ne    9b
        cbz     x11, 9b
        b       13f
10:     ADRL    x9, g_mname
        ldrb    w10, [x9, #1]
        cmp     w10, #'L'
        b.eq    11f
        mov     w10, #'L'
        strb    w10, [x9, #1]
        b       8b
11:     add     x27, x27, #1
        b       7b
12:     cmp     x26, #1                         // no such method: a single pin is it
        b.ne    .Lst_many
        ldr     x28, [x25]
13:     mov     x0, #KIND_PL061
        mov     x1, x23
        mov     x2, x28
        b       .Lst_ret
.Lst_many:
        KPUTS   "power: PL061 at 0x"
        mov     x0, x23
        bl      kputx
        KPUTS   " has several event pins:"
        mov     x27, #0
14:     KPUTS   " "
        ldr     x0, [x25, x27, lsl #3]
        bl      kputu
        add     x27, x27, #1
        cmp     x27, x26
        b.lo    14b
        KPUTS   "; set power=pl061:ADDR,PIN\n"
.Lst_none:
        mov     x0, #0
.Lst_ret:
        LEAVE

// power_init(): find the stop signal source and arm it
// x19 = g_cfg, x20 = kind, x22 = base, x23 = pin
        .type power_init, %function
power_init:
        ENTER
        ADRL    x19, g_cfg
        mov     x20, #DEF_STOP_MS
        ldr     x0, [x19, #CFG_STOP_MS]
        cbz     x0, 1f
        bl      k_atou
        mov     x20, x0
1:      ldr     x9, =1000000
        mul     x20, x20, x9
        STG     x20, g_power_grace
        mov     x20, #0
        ldr     x21, [x19, #CFG_POWER]
        cbz     x21, .Lpi_scan
        ldrb    w9, [x21]
        cmp     w9, #'o'
        b.eq    .Lpi_off
        cmp     w9, #'g'
        b.eq    2f
        cmp     w9, #'p'
        b.ne    .Lpi_bad
        add     x0, x21, #6                     // "pl061:"
        bl      k_atox
        mov     x22, x0
        ldrb    w9, [x1]
        cmp     w9, #','
        b.ne    .Lpi_bad
        add     x0, x1, #1
        bl      k_atou
        mov     x23, x0
        mov     x20, #KIND_PL061
        b       .Lpi_have
2:      add     x0, x21, #4                     // "ged:"
        bl      k_atox
        mov     x22, x0
        mov     x20, #KIND_GED
        b       .Lpi_have
.Lpi_bad:
        KPUTS   "power: power= not understood\n"
        b       .Lpi_ret
.Lpi_off:
        KPUTS   "power: stop signal ignored (power=off)\n"
        b       .Lpi_ret

.Lpi_scan:                                      // the DSDT, then every SSDT
        ldr     w0, =0x50434146                 // "FACP"
        bl      acpi_find
        cbz     x0, 4f
        mov     x9, x0
        mov     x0, #0
        ldr     w10, [x9, #4]
        cmp     w10, #148
        b.lo    3f
        ldur    x0, [x9, #140]                  // X_DSDT
3:      cbnz    x0, 31f
        ldr     w0, [x9, #40]                   // DSDT
        cbz     x0, 4f
31:     bl      scan_table
        cbnz    x0, 7f
4:      LDG     x24, g_rsdp
        cbz     x24, .Lpi_nothing
        ldr     x24, [x24, #24]                 // XSDT
        cbz     x24, .Lpi_nothing
        ldr     w25, [x24, #4]
        add     x25, x24, x25
        add     x24, x24, #36
5:      add     x9, x24, #8
        cmp     x9, x25
        b.hi    .Lpi_nothing
        ldr     x0, [x24], #8
        cbz     x0, 5b
        ldr     w9, [x0]
        ldr     w10, =0x54445353                // "SSDT"
        cmp     w9, w10
        b.ne    5b
        bl      scan_table
        cbz     x0, 5b
7:      mov     x20, x0
        mov     x22, x1
        mov     x23, x2
        b       .Lpi_have
.Lpi_nothing:
        KPUTS   "power: no stop signal source in the ACPI tables\n"
        b       .Lpi_ret

.Lpi_have:
        cmp     x20, #KIND_GED
        b.ne    8f
        mov     x0, x22                         // the read clears: keep a stop
        bl      plat_probe32                    // that is already pending
        cbnz    x1, 81f
        mov     x24, x0
        KPUTS   "power: ACPI event register at 0x"
        mov     x0, x22
        bl      kputx
        KPUTS   "\n"
        tbz     w24, #1, .Lpi_arm
        STG     x22, g_power_base
        STG     x20, g_power_kind
        bl      power_hit
        b       .Lpi_ret
81:     KPUTS   "power: no event register at 0x"
        b       91f
8:      cmp     x23, #8
        b.hs    .Lpi_bad
        add     x0, x22, #0xFE0                 // PrimeCell part number 0x061
        bl      plat_probe32
        cbnz    x1, 9f
        and     w9, w0, #0xFF
        cmp     w9, #0x61
        b.ne    9f
        ldr     w9, [x22, #0xFE4]
        and     w9, w9, #0x0F
        cbz     w9, 10f
9:      KPUTS   "power: no PL061 at 0x"
91:     mov     x0, x22
        bl      kputx
        KPUTS   "\n"
        b       .Lpi_ret
10:     mov     w24, #1
        lsl     w24, w24, w23
        ldr     w9, [x22, #GPIOIE]              // no interrupt, input, both edges
        bic     w9, w9, w24
        str     w9, [x22, #GPIOIE]
        ldr     w9, [x22, #GPIODIR]
        bic     w9, w9, w24
        str     w9, [x22, #GPIODIR]
        ldr     w9, [x22, #GPIOIS]
        bic     w9, w9, w24
        str     w9, [x22, #GPIOIS]
        ldr     w9, [x22, #GPIOIBE]
        orr     w9, w9, w24
        str     w9, [x22, #GPIOIBE]
        str     w24, [x22, #GPIOIC]
        STG     x24, g_power_mask
        KPUTS   "power: PL061 at 0x"
        mov     x0, x22
        bl      kputx
        KPUTS   " pin "
        mov     x0, x23
        bl      kputu
        KPUTS   "\n"
.Lpi_arm:
        STG     x22, g_power_base
        STG     x20, g_power_kind
.Lpi_ret:
        LEAVE
        .size power_init, . - power_init
        .ltorg

// power_poll() -> x0 = 1 once a stop has been requested. Clobbers x0-x17.
        .type power_poll, %function
power_poll:
        LDG     x0, g_power_at
        cbnz    x0, 5f
        LDG     x9, g_power_kind
        cbz     x9, 6f
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      plat_clock_ns
        LDG     x9, g_power_last
        sub     x10, x0, x9
        ldr     x11, =POLL_NS
        cmp     x10, x11
        b.lo    3f
        STG     x0, g_power_last
        LDG     x10, g_power_base
        LDG     x9, g_power_kind
        cmp     x9, #KIND_GED
        b.ne    1f
        ldr     w11, [x10]                      // read clears
        tbz     w11, #1, 3f
        b       2f
1:      ldr     w11, [x10, #GPIORIS]
        LDG     x12, g_power_mask
        tst     w11, w12
        b.eq    3f
        str     w12, [x10, #GPIOIC]
2:      bl      power_hit
        mov     x0, #1
        b       4f
3:      mov     x0, #0
4:      ldp     x29, x30, [sp], #16
        ret
5:      mov     x0, #1
6:      ret
        .size power_poll, . - power_poll

power_hit:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      plat_clock_ns
        orr     x0, x0, #1
        STG     x0, g_power_at
        KPUTS   "power: stop requested\n"
        ldp     x29, x30, [sp], #16
        ret

// power_request(): a stop asked for by software (the HTTP route)
        .type power_request, %function
power_request:
        LDG     x0, g_power_at
        cbnz    x0, 1f
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      plat_clock_ns
        orr     x0, x0, #1
        STG     x0, g_power_at
        KPUTS   "power: off requested over HTTP\n"
        ldp     x29, x30, [sp], #16
1:      ret
        .size power_request, . - power_request

// power_expired() -> x0 = 1 if a stop was requested more than stop_ms ago
// Clobbers x9-x13.
        .type power_expired, %function
power_expired:
        LDG     x13, g_power_at
        cbz     x13, 1f
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      plat_clock_ns
        sub     x0, x0, x13
        LDG     x9, g_power_grace
        cmp     x0, x9
        cset    x0, hs
        ldp     x29, x30, [sp], #16
        ret
1:      mov     x0, #0
        ret
        .size power_expired, . - power_expired

// power_late() -> x0 = 1 if a stop was requested more than stop_ms + LATE_NS
// ago: a send that still waits for its client gives up. Clobbers x0-x17.
        .type power_late, %function
power_late:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      power_poll
        cbz     x0, 1f
        bl      plat_clock_ns
        LDG     x13, g_power_at
        sub     x0, x0, x13
        LDG     x9, g_power_grace
        ldr     x10, =LATE_NS
        add     x9, x9, x10
        cmp     x0, x9
        cset    x0, hs
1:      ldp     x29, x30, [sp], #16
        ret
        .size power_late, . - power_late

// power_off(): PSCI SYSTEM_OFF. Does not return.
        .type power_off, %function
power_off:
        KPUTS   "power: off\n"
        bl      plat_clock_ns                   // let the UART drain
        mov     x19, x0
1:      bl      plat_clock_ns
        sub     x0, x0, x19
        ldr     x9, =20000000
        cmp     x0, x9
        b.lo    1b
        ldr     x0, =0x84000008
        bl      psci_call
2:      wfi
        b       2b
        .size power_off, . - power_off
        .ltorg

        .section .rodata
s_hid_ged:      .ascii "ACPI0013"
s_hid_pl061:    .ascii "ARMH0061"
s_hex:          .ascii "0123456789ABCDEF"

        .bss
        .balign 8
g_power_kind:   .quad 0
g_power_base:   .quad 0
g_power_mask:   .quad 0
g_power_last:   .quad 0
g_power_grace:  .quad 0
g_power_at:     .quad 0                         // when the stop was requested (0: not)
g_power_cut:    .quad 0                         // 1: the stop cut a generation short
g_npins:        .quad 0
g_pins:         .skip 8 * MAX_PINS
g_mname:        .skip 8
