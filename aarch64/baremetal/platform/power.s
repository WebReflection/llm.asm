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
//          is "power down". Google Cloud's Arm DSDT has the same device at
//          the same address with the same bit for its power button.
//   PL061  ARM GPIO block "ARMH0061" with _AEI event pins: the base comes
//          from the Memory32Fixed descriptor after the _HID, the pins from
//          the GpioInt descriptors. Each pin's _Exx / _Lxx method is looked
//          up; the device it notifies with 0x80 decides what the pin is:
//          _HID PNP0C0C is the power button, PNP0C0E the sleep button. (An
//          AWS Graviton DSDT has both, on pins 3 and 4.) Without such a
//          device the first notifying pin, or a single pin, is the power
//          button. The pins latch both edges in the raw interrupt status;
//          their interrupts stay masked in the PL061.
//
// On Hyper-V (Azure) there is no power button in the ACPI tables: the host
// sends the request on its shutdown channel (hv_ic.s), which is then the
// source. A restart request arrives the same way and ends in a reset.
//
// Nothing here takes an interrupt: power_poll() reads the source at most
// every POLL_NS from the loops that already poll the network card and the
// console. LLM.CFG:
//
//   power=off | ged:HEXADDR | pl061:HEXADDR,PIN[,SLEEPPIN]   instead of the scan
//   sleep_button=off|reboot|ignore   what the sleep button does (default off)
//   stop_ms=N    how long a request in flight may keep running after the
//                request (default 2000)
//
// Both buttons ask for a power-off unless sleep_button=reboot. (EC2 presses the
// power button for a stop and for a reboot alike, and starts the instance
// again itself for a reboot; the sleep button is its hibernate request.) After
// either the TCP layer refuses new connections, the request in flight ends
// (cut short at stop_ms), and power_off() calls PSCI SYSTEM_OFF or
// SYSTEM_RESET, whatever onexit= says.
// ============================================================================

        .include "bm.inc"

        .equ    KIND_GED,       1
        .equ    KIND_PL061,     2
        .equ    KIND_HV,        3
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

        .equ    WHY_BUTTON,     1               // g_power_why
        .equ    WHY_SLEEP,      2
        .equ    WHY_HTTP_OFF,   3
        .equ    WHY_HTTP_RESET, 4
        .equ    WHY_HV_OFF,     5
        .equ    WHY_HV_RESET,   6

        .text
        .global power_init, power_poll, power_request, power_expired, power_late, power_off
        .global power_json, scan_table, g_power_at, g_power_cut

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

// pin_class(x0 = event pin, x1 = table, x2 = end) -> x0 = 0: no event method
// that notifies 0x80; 2: it notifies a PNP0C0C device (power button);
// 3: a PNP0C0E device (sleep button); 1: something else.
// x19 = table, x20 = end, x22 = name of the notified object
pin_class:
        ENTER
        mov     x19, x1
        mov     x20, x2
        cmp     x0, #255
        b.hi    .Lpc_0
        ADRL    x9, g_mname                     // "_Exx", then "_Lxx"
        mov     w10, #'_'
        strb    w10, [x9]
        mov     w10, #'E'
        strb    w10, [x9, #1]
        ADRL    x11, s_hex
        lsr     x12, x0, #4
        ldrb    w12, [x11, x12]
        strb    w12, [x9, #2]
        and     x12, x0, #15
        ldrb    w12, [x11, x12]
        strb    w12, [x9, #3]
1:      mov     x0, x19
        mov     x1, x20
        ADRL    x2, g_mname
        mov     x3, #4
        bl      memfind
        cbz     x0, 3f
        add     x9, x0, #4
        add     x10, x9, #40                    // the method's end: 14 PkgLength name
        ldurb   w11, [x0, #-2]
        ldurb   w12, [x0, #-1]
        cmp     w11, #0x14
        b.ne    11f
        cmp     w12, #0x40
        b.hs    12f
        sub     x10, x0, #1
        add     x10, x10, x12
        b       12f
11:     ldurb   w13, [x0, #-3]
        cmp     w13, #0x14
        b.ne    12f
        lsr     w13, w11, #6
        cmp     w13, #1
        b.ne    12f
        and     w11, w11, #15
        orr     w11, w11, w12, lsl #4
        sub     x10, x0, #2
        add     x10, x10, x11
12:     cmp     x10, x20
        csel    x10, x10, x20, lo
        mov     x11, #0                         // seen Notify: 86 name 0A 80
2:      add     x12, x9, #1
        cmp     x12, x10
        b.hs    3f
        ldrb    w13, [x9]
        cmp     w13, #0x86
        csinc   x11, x11, xzr, ne
        ldrh    w13, [x9]
        add     x9, x9, #1
        mov     w14, #0x800A
        cmp     w13, w14
        b.ne    2b
        cbz     x11, 2b
        ldur    w22, [x9, #-5]                  // last segment of the name
        b       4f
3:      ADRL    x9, g_mname
        ldrb    w10, [x9, #1]
        cmp     w10, #'L'
        b.eq    .Lpc_0
        mov     w10, #'L'
        strb    w10, [x9, #1]
        b       1b
        // Device (name): 5B 82 PkgLength name; its _HID within the next bytes
4:      mov     x23, x19
5:      add     x9, x23, #12
        cmp     x9, x20
        b.hs    .Lpc_1
        ldrh    w9, [x23]
        mov     w10, #0x825B
        cmp     w9, w10
        b.ne    6f
        ldrb    w9, [x23, #2]
        lsr     w9, w9, #6                      // extra PkgLength bytes
        add     x24, x23, x9
        ldur    w10, [x24, #3]
        cmp     w10, w22
        b.eq    7f
6:      add     x23, x23, #1
        b       5b
7:      add     x24, x24, #7
        add     x25, x24, #40
        cmp     x25, x20
        csel    x25, x25, x20, lo
        mov     x0, x24
        mov     x1, x25
        ADRL    x2, s_pnp
        mov     x3, #6
        bl      memfind
        cbz     x0, 8f
        ldrb    w9, [x0, #6]                    // "PNP0C0C" / "PNP0C0E"
        cmp     w9, #'C'
        b.eq    .Lpc_2
        cmp     w9, #'E'
        b.eq    .Lpc_3
8:      mov     x0, x24
        mov     x1, x25
        ADRL    x2, s_eisa
        mov     x3, #3
        bl      memfind
        cbz     x0, .Lpc_1
        ldrb    w9, [x0, #3]                    // EisaId: 41 D0 0C 0C / 0E
        cmp     w9, #0x0C
        b.eq    .Lpc_2
        cmp     w9, #0x0E
        b.eq    .Lpc_3
.Lpc_1: mov     x0, #1
        b       9f
.Lpc_2: mov     x0, #2
        b       9f
.Lpc_3: mov     x0, #3
        b       9f
.Lpc_0: mov     x0, #0
9:      LEAVE

// scan_table(x0 = ACPI table) -> x0 = KIND_* or 0, x1 = base, x2 = power
// button pin, x3 = sleep button pin (-1: none)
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
        mov     x2, #-1
        mov     x3, #-1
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
        sub     x22, x22, #24                   // room for a GpioInt up to its pin
        mov     x24, x21
1:      cmp     x24, x22                        // Memory32Fixed: 86 09 00 rw base length
        b.hi    .Lst_none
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
        b.hi    6f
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
        // what each pin is
        mov     x21, #-1                        // power button pin
        mov     x22, #-1                        // sleep button pin
        mov     x24, #-1                        // first pin that notifies something else
        mov     x27, #0
7:      cmp     x27, x26
        b.hs    10f
        ldr     x28, [x25, x27, lsl #3]
        mov     x0, x28
        mov     x1, x19
        mov     x2, x20
        bl      pin_class
        cmp     x0, #2
        b.ne    8f
        tbz     x21, #63, 9f
        mov     x21, x28
        b       9f
8:      cmp     x0, #3
        b.ne    81f
        tbz     x22, #63, 9f
        mov     x22, x28
        b       9f
81:     cbz     x0, 9f
        tbz     x24, #63, 9f
        mov     x24, x28
9:      add     x27, x27, #1
        b       7b
10:     tbz     x21, #63, 13f
        mov     x21, x24
        tbz     x21, #63, 13f
        tbz     x22, #63, 13f                   // only a sleep button
        cmp     x26, #1                         // no event method: a single pin is it
        b.ne    .Lst_many
        ldr     x21, [x25]
13:     mov     x0, #KIND_PL061
        mov     x1, x23
        mov     x2, x21
        mov     x3, x22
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
        KPUTS   " and no power button; set power=pl061:ADDR,PIN\n"
.Lst_none:
        mov     x0, #0
.Lst_ret:
        LEAVE

// power_init(): find the stop signal source and arm it
// x19 = g_cfg, x20 = kind, x22 = base, x23 = power pin, x26 = sleep pin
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
        cmp     x23, #8
        b.hs    .Lpi_bad
        mov     x26, #-1
        ldrb    w9, [x1]
        cmp     w9, #','
        b.ne    11f
        add     x0, x1, #1
        bl      k_atou
        mov     x26, x0
        cmp     x26, #8
        b.hs    .Lpi_bad
11:     mov     x20, #KIND_PL061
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

.Lpi_scan:
        bl      hv_detect                       // Hyper-V: its shutdown channel
        cbz     x0, 29f
        bl      hv_ic_init
        cbz     x0, 28f
        KPUTS   "power: no Hyper-V shutdown channel\n"
        b       .Lpi_ret
28:     KPUTS   "power: Hyper-V shutdown channel\n"
        mov     x20, #KIND_HV
        mov     x22, #0
        b       .Lpi_arm
29:                                             // the DSDT, then every SSDT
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
        mov     x26, x3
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
        mov     w0, #WHY_BUTTON
        bl      power_hit
        b       .Lpi_ret
81:     KPUTS   "power: no event register at 0x"
        b       91f
8:      add     x0, x22, #0xFE0                 // PrimeCell part number 0x061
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
10:     mov     x27, #0                         // sleep_button=: off (default), reboot, ignore
        ldr     x9, [x19, #CFG_SLEEP]
        cbz     x9, 12f
        ldrb    w9, [x9]
        cmp     w9, #'i'
        csinv   x26, x26, xzr, ne
        cmp     w9, #'r'
        cinc    x27, x27, eq
12:     STG     x27, g_sleep_reset
        mov     x24, #0                         // masks of the two pins
        mov     x25, #0
        mov     x9, #1
        cmp     x23, #8
        b.hs    13f
        lsl     x24, x9, x23
13:     cmp     x26, #8
        b.hs    14f
        lsl     x25, x9, x26
14:     orr     w28, w24, w25
        ldr     w9, [x22, #GPIOIE]              // no interrupt, input, both edges
        bic     w9, w9, w28
        str     w9, [x22, #GPIOIE]
        ldr     w9, [x22, #GPIODIR]
        bic     w9, w9, w28
        str     w9, [x22, #GPIODIR]
        ldr     w9, [x22, #GPIOIS]
        bic     w9, w9, w28
        str     w9, [x22, #GPIOIS]
        ldr     w9, [x22, #GPIOIBE]
        orr     w9, w9, w28
        str     w9, [x22, #GPIOIBE]
        str     w28, [x22, #GPIOIC]
        STG     x24, g_power_mask
        STG     x25, g_sleep_mask
        STG     x23, g_power_pin
        STG     x26, g_sleep_pin
        KPUTS   "power: PL061 at 0x"
        mov     x0, x22
        bl      kputx
        cbz     x24, 15f
        KPUTS   ", power button pin "
        mov     x0, x23
        bl      kputu
15:     cbz     x25, 17f
        KPUTS   ", sleep button pin "
        mov     x0, x26
        bl      kputu
        cbz     x27, 16f
        KPUTS   " (reboot)"
        b       17f
16:     KPUTS   " (power off)"
17:     KPUTS   "\n"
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
        cmp     x9, #KIND_HV
        b.ne    7f
        bl      hv_ic_poll                      // 1: shutdown, 2: restart
        cbz     x0, 3f
        add     w0, w0, #WHY_HV_OFF - 1
        b       21f
7:      cmp     x9, #KIND_GED
        b.ne    1f
        ldr     w11, [x10]                      // read clears
        tbnz    w11, #1, 2f
        cbz     w11, 3f
        // other events (Google's table: bit 2 the sleep button, bit 3 a
        // hardware error; QEMU's: memory and NVDIMM hot-plug): said, not acted on
        LDG     x9, g_power_other
        cmp     x9, #8
        b.hs    3f
        add     x9, x9, #1
        STG     x9, g_power_other
        str     x11, [sp, #-16]!
        KPUTS   "power: event register read "
        ldr     x0, [sp], #16
        bl      kputx
        KPUTS   ": not the power button, ignored\n"
        b       3f
1:      ldr     w11, [x10, #GPIORIS]
        LDG     x12, g_power_mask
        LDG     x14, g_sleep_mask
        orr     w15, w12, w14
        ands    w15, w11, w15
        b.eq    3f
        str     w15, [x10, #GPIOIC]
        tst     w11, w12                        // both at once: the power button
        mov     w0, #WHY_BUTTON
        mov     w1, #WHY_SLEEP
        csel    w0, w0, w1, ne
        b       21f
2:      mov     w0, #WHY_BUTTON
21:     bl      power_hit
        mov     x0, #1
        b       4f
3:      mov     x0, #0
4:      ldp     x29, x30, [sp], #16
        ret
5:      mov     x0, #1
6:      ret
        .size power_poll, . - power_poll

// power_hit(w0 = WHY_*): note the request and what will be done about it
power_hit:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     w19, w0
        STG     x19, g_power_why
        mov     x9, #0                          // reset instead of power off?
        cmp     w19, #WHY_HTTP_RESET
        ccmp    w19, #WHY_HV_RESET, #4, ne
        cinc    x9, x9, eq
        cmp     w19, #WHY_SLEEP
        b.ne    1f
        LDG     x9, g_sleep_reset
1:      STG     x9, g_power_reset
        bl      plat_clock_ns
        orr     x0, x0, #1
        STG     x0, g_power_at
        KPUTS   "power: "
        ADRL    x9, why_names
        ldr     x0, [x9, x19, lsl #3]
        bl      kputs
        LDG     x9, g_power_reset
        cbnz    x9, 2f
        KPUTS   ": stop requested\n"
        b       3f
2:      KPUTS   ": reboot requested\n"
3:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// power_request(w0 = 0: power off, 1: reboot): asked for by software (HTTP)
        .type power_request, %function
power_request:
        LDG     x9, g_power_at
        cbnz    x9, 1f
        cmp     w0, #0
        mov     w0, #WHY_HTTP_OFF
        cinc    w0, w0, ne
        b       power_hit
1:      ret
        .size power_request, . - power_request

// power_json(): append {"source":..,..} to the HTTP body buffer (http.s ob_*):
// the source, and the request if there has been one
        .type power_json, %function
power_json:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ADRL    x0, s_j_src
        bl      ob_s
        LDG     x9, g_power_kind
        ADRL    x10, kind_names
        ldr     x0, [x10, x9, lsl #3]
        bl      ob_s
        ADRL    x0, s_j_q
        bl      ob_s
        LDG     x9, g_power_kind
        cbz     x9, 4f
        cmp     x9, #KIND_HV                    // a channel, not an address
        b.eq    4f
        ADRL    x0, s_j_addr
        bl      ob_s
        LDG     x0, g_power_base
        bl      ob_u
        LDG     x9, g_power_mask
        cbz     x9, 1f
        ADRL    x0, s_j_pin
        bl      ob_s
        LDG     x0, g_power_pin
        bl      ob_u
1:      LDG     x9, g_sleep_mask
        cbz     x9, 4f
        ADRL    x0, s_j_sleep
        bl      ob_s
        LDG     x0, g_sleep_pin
        bl      ob_u
4:      ADRL    x0, s_j_stop
        bl      ob_s
        LDG     x0, g_power_grace
        ldr     x9, =1000000
        udiv    x0, x0, x9
        bl      ob_u
        ADRL    x0, s_j_req
        bl      ob_s
        LDG     x9, g_power_why
        ADRL    x10, why_names
        ldr     x0, [x10, x9, lsl #3]
        bl      ob_s
        ADRL    x0, s_j_act
        bl      ob_s
        ADRL    x0, s_a_none
        LDG     x9, g_power_at
        cbz     x9, 5f
        ADRL    x0, s_a_off
        LDG     x9, g_power_reset
        cbz     x9, 5f
        ADRL    x0, s_a_reset
5:      bl      ob_s
        ADRL    x0, s_j_end
        bl      ob_s
        ldp     x29, x30, [sp], #16
        ret
        .size power_json, . - power_json
        .ltorg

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

// power_off(): PSCI SYSTEM_OFF, or SYSTEM_RESET for a reboot request. Does
// not return.
        .type power_off, %function
power_off:
        LDG     x20, g_power_reset
        cbnz    x20, 1f
        KPUTS   "power: off\n"
        b       2f
1:      KPUTS   "power: reset\n"
2:      bl      plat_clock_ns                   // let the UART drain
        mov     x19, x0
3:      bl      plat_clock_ns
        sub     x0, x0, x19
        ldr     x9, =20000000
        cmp     x0, x9
        b.lo    3b
        ldr     x0, =0x84000008                 // SYSTEM_OFF
        cbz     x20, 4f
        ldr     x0, =0x84000009                 // SYSTEM_RESET
4:      bl      psci_call
5:      wfi
        b       5b
        .size power_off, . - power_off
        .ltorg

        .section .rodata
s_hid_ged:      .ascii "ACPI0013"
s_hid_pl061:    .ascii "ARMH0061"
s_hex:          .ascii "0123456789ABCDEF"
s_pnp:          .ascii "PNP0C0"
s_eisa:         .byte 0x41, 0xD0, 0x0C
s_k_none:       .asciz "none"
s_k_ged:        .asciz "ged"
s_k_pl061:      .asciz "pl061"
s_k_hv:         .asciz "hyperv"
s_w_none:       .asciz "none"
s_w_button:     .asciz "power button"
s_w_sleep:      .asciz "sleep button"
s_w_http:       .asciz "HTTP"
s_w_hv_off:     .asciz "Hyper-V shutdown"
s_w_hv_reset:   .asciz "Hyper-V restart"
s_a_none:       .asciz "none"
s_a_off:        .asciz "poweroff"
s_a_reset:      .asciz "reset"
s_j_src:        .asciz "{\"source\":\""
s_j_addr:       .asciz ",\"address\":"
s_j_pin:        .asciz ",\"power_button_pin\":"
s_j_sleep:      .asciz ",\"sleep_button_pin\":"
s_j_q:          .asciz "\""
s_j_stop:       .asciz ",\"stop_ms\":"
s_j_req:        .asciz ",\"request\":\""
s_j_act:        .asciz "\",\"action\":\""
s_j_end:        .asciz "\"}"

        .section .data
        .balign 8
kind_names:     .quad s_k_none, s_k_ged, s_k_pl061, s_k_hv
why_names:      .quad s_w_none, s_w_button, s_w_sleep, s_w_http, s_w_http, s_w_hv_off, s_w_hv_reset

        .bss
        .balign 8
g_power_kind:   .quad 0
g_power_base:   .quad 0
g_power_mask:   .quad 0                         // PL061: bit of the power button pin
g_sleep_mask:   .quad 0                         // and of the sleep button pin
g_power_pin:    .quad 0
g_sleep_pin:    .quad 0
g_sleep_reset:  .quad 0                         // 1: the sleep button reboots
g_power_why:    .quad 0                         // WHY_* of the request
g_power_reset:  .quad 0                         // 1: reset instead of power off
g_power_last:   .quad 0
g_power_other:  .quad 0                         // event register reads without the power bit, counted
g_power_grace:  .quad 0
g_power_at:     .quad 0                         // when the stop was requested (0: not)
g_power_cut:    .quad 0                         // 1: the stop cut a generation short
g_npins:        .quad 0
g_pins:         .skip 8 * MAX_PINS
g_mname:        .skip 8
