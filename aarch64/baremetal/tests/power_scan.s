// ============================================================================
// power_scan.s -- platform/power.s's ACPI table scan as a Linux program:
// reads one ACPI table (header and AML) from stdin, calls scan_table and
// writes its four results (kind, base, power button pin, sleep button pin)
// as 64-bit words to stdout. Driven by power_test.py.
// ============================================================================

        .include "bm.inc"

        .text
        .global _start
        .global kputs, kputx, kputu, acpi_find, plat_clock_ns, plat_probe32, psci_call
        .global ob_s, ob_u, g_cfg, g_rsdp, hv_detect, hv_ic_init, hv_ic_poll

_start: ADRL    x19, table
        mov     x20, #0
1:      mov     x0, #0                          // read(0, ..)
        add     x1, x19, x20
        mov     x2, #65536
        sub     x2, x2, x20
        mov     x8, #63
        svc     #0
        cmp     x0, #0
        b.le    2f
        add     x20, x20, x0
        b       1b
2:      mov     x0, x19
        bl      scan_table
        ADRL    x9, result
        stp     x0, x1, [x9]
        stp     x2, x3, [x9, #16]
        mov     x0, #1                          // write(1, result, 32)
        mov     x1, x9
        mov     x2, #32
        mov     x8, #64
        svc     #0
        mov     x0, #0
        mov     x8, #93
        svc     #0

kputs:  mov     x9, x0                          // console -> stderr
        mov     x2, #0
1:      ldrb    w10, [x9, x2]
        cbz     w10, 2f
        add     x2, x2, #1
        b       1b
2:      mov     x1, x9
        mov     x0, #2
        mov     x8, #64
        svc     #0
        ret
kputx:
kputu:
acpi_find:
plat_clock_ns:
plat_probe32:
psci_call:
ob_s:
hv_detect:
hv_ic_init:
hv_ic_poll:
ob_u:   mov     x0, #0
        ret

        .bss
        .balign 8
g_cfg:  .skip   8 * CFG_COUNT
g_rsdp: .quad   0
result: .skip   32
table:  .skip   65536
