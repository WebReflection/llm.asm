// ============================================================================
// hv_mock.s -- off-hardware test of platform/vmbus.s, netvsc.s, hv_ic.s and
// the Hyper-V side of power.s
// (Linux user program, run under qemu-aarch64 or natively; driven by
// hv_test.py, which plays the Hyper-V host).
//
// The driver objects are linked unchanged. This file replaces the hypercall
// entry (hv_hvc of platform/hv_call.s) and the platform services under the
// drivers:
//
//   memory     plat_alloc hands out pages of a file mapped MAP_SHARED at
//              MEM_BASE (argv[1]). The Python side maps the same file, so a
//              guest physical address is MEM_BASE + file offset on both
//              sides, and the host model reads and writes the message page,
//              the ring buffers and the receive / send buffers in place.
//   hypercall  hv_hvc writes x0..x6 (56 bytes) to stdout and reads the
//              answer {x0, x1, x2} (24 bytes) from stdin.
//   ACPI       acpi_find returns a FADT with the hypervisor vendor identity
//              "MsHyperV" and a DSDT whose VMBUS device has interrupt 21.
//
// Between hypercalls the program asks the Python side what to do next with
// a call no hypervisor has (control 0xFFFF0001: x1 = result of the last
// command, x2 = a second value) and gets {command, a, b}:
//   0 exit   1 netvsc_probe (second value: the MAC)   2 netvsc_rx into a
//   buffer whose address is the second value   3 netvsc_tx(a, b)
//   4 hv_ic_init   5 hv_ic_poll   6 power_init   7 power_poll
//   8 power_off: its PSCI call ends the program; the function id is the
//     last "result" reported
//   9 power_json: the text it appends (through ob_s / ob_u) is at the
//     address in the second value, its length the result
// The console goes to stderr.
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .equ    SYS_openat,     56
        .equ    SYS_read,       63
        .equ    SYS_write,      64
        .equ    SYS_exit,       93
        .equ    SYS_mmap,       222
        .equ    MEM_BASE,       0x20000000
        .equ    MEM_SIZE,       16 * 1048576
        .equ    HEAP_START,     MEM_BASE + 0x10000      // below: the test's own scratch
        .equ    CALL_NEXT,      0xFFFF0001

        .text
        .global _start
        .global hv_hvc, acpi_find, plat_alloc, plat_clock_ns, cfg_num
        .global kputs, kputx, kputu, kputc, g_el2, g_cfg, g_nic_trace
        .global g_rsdp, plat_probe32, psci_call, ob_s, ob_u

// ---- the hypervisor ----------------------------------------------------------
hv_hvc: stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x0, x1, [sp, #16]
        stp     x2, x3, [sp, #32]
        stp     x4, x5, [sp, #48]
        str     x6, [sp, #64]
        mov     x0, #1
        add     x1, sp, #16
        mov     x2, #56
        mov     x8, #SYS_write
        svc     #0
        cmp     x0, #56
        b.ne    .Ldead
        mov     x9, #0                          // bytes of the answer read
1:      mov     x0, #0
        add     x1, sp, #16
        add     x1, x1, x9
        mov     x2, #24
        sub     x2, x2, x9
        mov     x8, #SYS_read
        svc     #0
        cmp     x0, #0
        b.le    .Ldead
        add     x9, x9, x0
        cmp     x9, #24
        b.lo    1b
        ldp     x0, x1, [sp, #16]
        ldr     x2, [sp, #32]
        ldp     x29, x30, [sp], #80
        ret
.Ldead: mov     x0, #4                          // the other side is gone
        mov     x8, #SYS_exit
        svc     #0

// ---- platform stubs ----------------------------------------------------------
plat_alloc:                                     // page aligned, from the shared file (zero)
        add     x0, x0, #0xFFF
        and     x0, x0, #~0xFFF
        LDG     x9, m_heap
        add     x10, x9, x0
        ldr     x11, =MEM_BASE + MEM_SIZE
        cmp     x10, x11
        b.hi    1f
        STG     x10, m_heap, x11
        mov     x0, x9
        ret
1:      mov     x0, #0
        ret
plat_clock_ns:                                  // 1 ms per call: timeouts end quickly
        LDG     x0, m_clock
        ldr     x9, =1000000
        add     x0, x0, x9
        STG     x0, m_clock, x9
        ret
        .ltorg
// acpi_find(w0 = signature) -> x0 = table or 0
acpi_find:
        ldr     w9, =0x50434146                 // "FACP"
        cmp     w0, w9
        mov     x0, #0
        b.ne    1f
        ADRL    x0, m_fadt
1:      ret
plat_probe32:                                   // no device memory here
        mov     x0, #0
        mov     x1, #1
        ret
psci_call:                                      // report the function, then stop
        mov     x1, x0
        ldr     x0, =CALL_NEXT
        mov     x2, #0
        bl      hv_hvc
        mov     x0, #0
        mov     x8, #SYS_exit
        svc     #0
        .ltorg
// ob_s(x0 = string), ob_u(x0 = number): what http.s offers power_json
ob_s:   LDG     x9, m_ob
        LDG     x10, m_ob_len
1:      ldrb    w11, [x0], #1
        cbz     w11, 2f
        strb    w11, [x9, x10]
        add     x10, x10, #1
        b       1b
2:      STG     x10, m_ob_len, x11
        ret
ob_u:   sub     sp, sp, #32
        add     x10, sp, #31
        strb    wzr, [x10]
        mov     x11, #10
1:      udiv    x12, x0, x11
        msub    x13, x12, x11, x0
        add     w13, w13, #'0'
        strb    w13, [x10, #-1]!
        mov     x0, x12
        cbnz    x0, 1b
        mov     x0, x10
        mov     x14, x30
        bl      ob_s
        mov     x30, x14
        add     sp, sp, #32
        ret
cfg_num:
        cbz     x0, 1f
        b       k_atou
1:      ret
kputs:  mov     x9, x0
        mov     x2, #0
1:      ldrb    w10, [x9, x2]
        cbz     w10, 2f
        add     x2, x2, #1
        b       1b
2:      mov     x1, x0
        mov     x0, #2
        mov     x8, #SYS_write
        svc     #0
        ret
kputu:  sub     sp, sp, #32                     // decimal
        add     x10, sp, #32
        mov     x11, #10
1:      udiv    x12, x0, x11
        msub    x13, x12, x11, x0
        add     w13, w13, #'0'
        strb    w13, [x10, #-1]!
        mov     x0, x12
        cbnz    x0, 1b
        add     x2, sp, #32
        sub     x2, x2, x10
        mov     x1, x10
        mov     x0, #2
        mov     x8, #SYS_write
        svc     #0
        add     sp, sp, #32
        ret
kputx:  sub     sp, sp, #16
        mov     w9, #60
        mov     x10, sp
1:      lsr     x11, x0, x9
        and     w11, w11, #15
        cmp     w11, #10
        add     w12, w11, #'0'
        add     w11, w11, #'a' - 10
        csel    w11, w12, w11, lo
        strb    w11, [x10], #1
        subs    w9, w9, #4
        b.pl    1b
        mov     x0, #2
        mov     x1, sp
        mov     x2, #16
        mov     x8, #SYS_write
        svc     #0
        add     sp, sp, #16
        ret
kputc:  sub     sp, sp, #16
        strb    w0, [sp]
        mov     x0, #2
        mov     x1, sp
        mov     x2, #1
        mov     x8, #SYS_write
        svc     #0
        add     sp, sp, #16
        ret

// ---- the test program --------------------------------------------------------
_start: ldr     x19, [sp]                       // argc
        ldr     x20, [sp, #16]                  // argv[1]: the memory file
        ldr     x21, [sp, #24]                  // argv[2]: trace= value, if any
        cmp     x19, #2
        b.lo    .Lbad
        mov     x0, #-100
        mov     x1, x20
        mov     x2, #2                          // O_RDWR
        mov     x3, #0
        mov     x8, #SYS_openat
        svc     #0
        tbnz    x0, #63, .Lbad
        mov     x4, x0
        ldr     x0, =MEM_BASE
        mov     x1, #MEM_SIZE
        mov     x2, #3                          // read | write
        mov     x3, #0x11                       // MAP_SHARED | MAP_FIXED
        mov     x5, #0
        mov     x8, #SYS_mmap
        svc     #0
        ldr     x9, =MEM_BASE
        cmp     x0, x9
        b.ne    .Lbad
        ldr     x9, =HEAP_START
        STG     x9, m_heap
        cmp     x19, #3
        b.lo    1f
        ADRL    x9, g_cfg
        str     x21, [x9, #CFG_TRACE]
1:      mov     x0, #4096
        bl      plat_alloc
        mov     x22, x0                         // receive buffer
        mov     x0, #4096
        bl      plat_alloc
        STG     x0, m_ob
        mov     x23, #0                         // result of the last command
        mov     x24, #0
.Lnext: ldr     x0, =CALL_NEXT
        mov     x1, x23
        mov     x2, x24
        bl      hv_hvc
        mov     x24, #0
        cbz     x0, .Lexit
        cmp     x0, #1
        b.eq    .Lprobe
        cmp     x0, #2
        b.eq    .Lrx
        cmp     x0, #3
        b.eq    .Ltx
        cmp     x0, #4
        b.eq    .Licinit
        cmp     x0, #5
        b.eq    .Licpoll
        cmp     x0, #6
        b.eq    .Lpinit
        cmp     x0, #7
        b.eq    .Lppoll
        cmp     x0, #8
        b.eq    .Lpoff
        cmp     x0, #9
        b.eq    .Lpjson
.Lbad:  mov     x0, #3
        b       .Lout
.Lprobe:
        bl      netvsc_probe
        mov     x23, x0
        ADRL    x9, netvsc_mac
        ldr     x24, [x9]
        b       .Lnext
.Lrx:   mov     x0, x22
        bl      netvsc_rx
        mov     x23, x0
        mov     x24, x22
        b       .Lnext
.Ltx:   mov     x0, x1
        mov     x1, x2
        bl      netvsc_tx
        mov     x23, x0
        b       .Lnext
.Licinit:
        bl      hv_ic_init
        mov     x23, x0
        b       .Lnext
.Licpoll:
        bl      hv_ic_poll
        mov     x23, x0
        b       .Lnext
.Lpinit:
        bl      power_init
        mov     x23, #0
        b       .Lnext
.Lppoll:
        bl      power_poll
        mov     x23, x0
        b       .Lnext
.Lpjson:
        STG     xzr, m_ob_len
        bl      power_json
        LDG     x23, m_ob_len
        LDG     x24, m_ob
        b       .Lnext
.Lpoff: bl      power_off
.Lexit: mov     x0, #0
.Lout:  mov     x8, #SYS_exit
        svc     #0
        .ltorg

        .data
        .balign 8
// FADT: only the fields vmbus.s reads
m_fadt: .ascii  "FACP"
        .long   276
        .skip   132
        .quad   m_dsdt                          // 140: X_DSDT
        .skip   120
        .ascii  "MsHyperV"                      // 268: hypervisor vendor identity
// DSDT: Device (VMB8) { _HID "VMBUS" ... _CRS { Interrupt (...) { 21 } } }
        .balign 8
m_dsdt: .ascii  "DSDT"
        .long   m_dsdt_end - m_dsdt
        .skip   28
        .byte   0x5B, 0x82, 0x30
        .ascii  "VMB8"
        .byte   0x08
        .ascii  "_HID"
        .byte   0x0D
        .asciz  "VMBUS"
        .byte   0x08
        .ascii  "_CRS"
        .byte   0x11, 0x0E, 0x0A, 0x0B
        .byte   0x89, 0x06, 0x00, 0x07, 0x01
        .long   21
        .byte   0x79, 0x00
        .skip   16
m_dsdt_end:

        .bss
        .balign 8
m_heap:         .quad 0
m_clock:        .quad 0
m_ob:           .quad 0
m_ob_len:       .quad 0
g_el2:          .quad 0
g_rsdp:         .quad 0
g_nic_trace:    .quad 0
g_cfg:          .skip 8 * CFG_COUNT
