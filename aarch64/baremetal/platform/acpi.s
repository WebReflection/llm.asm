// ============================================================================
// acpi.s -- find ACPI tables through the RSDP that UEFI handed over.
// ACPI tables live in ACPI-reclaim memory, which stays mapped and untouched
// after ExitBootServices.
// ============================================================================

        .include "bm.inc"

        .text
        .global acpi_find

// acpi_find(w0 = signature, 4 ASCII bytes little-endian) -> x0 = table or 0
// Clobbers x9-x13.
        .type acpi_find, %function
acpi_find:
        LDG     x9, g_rsdp
        cbz     x9, 3f
        ldr     x9, [x9, #24]                   // XsdtAddress
        cbz     x9, 3f
        ldr     w10, [x9, #4]                   // table length
        add     x10, x9, x10                    // end
        add     x9, x9, #36                     // first entry
1:      add     x11, x9, #8
        cmp     x11, x10
        b.hi    3f
        ldr     x12, [x9], #8                   // (unaligned 64-bit pointers)
        cbz     x12, 1b
        ldr     w13, [x12]
        cmp     w13, w0
        b.ne    1b
        mov     x0, x12
        ret
3:      mov     x0, #0
        ret
        .size acpi_find, . - acpi_find
