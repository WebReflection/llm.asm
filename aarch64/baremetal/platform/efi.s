// ============================================================================
// efi.s -- UEFI application entry (boot services phase).
//
// efi_entry(ImageHandle, SystemTable):
//   1. apply the image's own R_AARCH64_RELATIVE relocations
//   2. read \LLM.CFG and the payload file it names from the boot volume
//      (Loaded Image -> Simple File System), so no disk driver is needed
//   3. note the wall-clock time and the ACPI RSDP
//   4. GetMemoryMap + ExitBootServices, then jump to kernel_main
// Nothing here knows what the payload file contains.
// ============================================================================

        .include "bm.inc"

        // EFI_SYSTEM_TABLE
        .equ    ST_CONOUT,      64
        .equ    ST_RUNTIME,     88
        .equ    ST_BOOT,        96
        .equ    ST_NTABLES,     104
        .equ    ST_TABLES,      112
        // EFI_BOOT_SERVICES
        .equ    BS_ALLOC_PAGES, 40
        .equ    BS_GET_MMAP,    56
        .equ    BS_HANDLE_PROT, 152
        .equ    BS_EXIT_BS,     232
        .equ    BS_WATCHDOG,    256
        // EFI_FILE_PROTOCOL
        .equ    F_OPEN,         8
        .equ    F_CLOSE,        16
        .equ    F_READ,         32
        .equ    F_GETPOS,       48
        .equ    F_SETPOS,       56
        .equ    READ_CHUNK,     0x800000        // 8 MiB per Read call
        .equ    MMAP_BUF_SIZE,  65536

        .text
        .global efi_entry
        .type efi_entry, %function
efi_entry:
        ENTER   32
        // ---- self-relocation: *(base + r_offset) = base + r_addend ----
        ADRL    x9, _image_base
        ADRL    x10, _rela
        ADRL    x11, _erela
1:      cmp     x10, x11
        b.hs    2f
        ldp     x12, x13, [x10]
        ldr     x14, [x10, #16]
        add     x10, x10, #24
        cmp     w13, #0x403                     // R_AARCH64_RELATIVE
        b.ne    1b
        add     x14, x14, x9
        str     x14, [x9, x12]
        b       1b
2:
        mrs     x9, cntvct_el0                  // boot time is counted from here
        STG     x9, g_boot_t0
        STG     x0, g_efi_image
        STG     x1, g_efi_systab
        mov     x19, x1
        ldr     x20, [x19, #ST_BOOT]

        ADRL    x0, s_banner
        bl      efi_puts

        // no watchdog reset while a large file loads
        mov     x0, #0
        mov     x1, #0
        mov     x2, #0
        mov     x3, #0
        ldr     x9, [x20, #BS_WATCHDOG]
        blr     x9

        // boot volume: image handle -> loaded image -> device -> file system
        LDG     x0, g_efi_image
        ADRL    x1, guid_loaded_image
        add     x2, x29, #96
        ldr     x9, [x20, #BS_HANDLE_PROT]
        blr     x9
        tbnz    x0, #63, .Lno_volume
        ldr     x9, [x29, #96]
        ldr     x0, [x9, #24]                   // DeviceHandle
        ADRL    x1, guid_sfs
        add     x2, x29, #96
        ldr     x9, [x20, #BS_HANDLE_PROT]
        blr     x9
        tbnz    x0, #63, .Lno_volume
        ldr     x0, [x29, #96]
        add     x1, x29, #104
        ldr     x9, [x0, #8]                    // OpenVolume
        blr     x9
        tbnz    x0, #63, .Lno_volume
        ldr     x21, [x29, #104]                // root directory
        STG     x21, g_efi_root

        // ---- configuration file (optional) ----
        ADRL    x0, s_cfg_name
        bl      efi_open
        cbz     x0, .Lcfg_done
        mov     x22, x0
        mov     x9, #CFG_BUF_SIZE - 1
        str     x9, [x29, #96]
        mov     x0, x22
        add     x1, x29, #96
        ADRL    x2, g_cfg_buf
        ldr     x9, [x22, #F_READ]
        blr     x9
        ldr     x23, [x29, #96]
        tbz     x0, #63, 3f
        mov     x23, #0
3:      mov     x0, x22
        ldr     x9, [x22, #F_CLOSE]
        blr     x9
        ADRL    x0, g_cfg_buf
        mov     x1, x23
        bl      cfg_parse
.Lcfg_done:
        bl      cfg_defaults

        // ---- payload file ----
        ADRL    x9, g_cfg
        ldr     x22, [x9, #CFG_MODEL]
        ADRL    x0, s_loading
        bl      efi_puts
        mov     x0, x22
        bl      efi_puts
        mov     x0, x22
        bl      efi_open
        cbnz    x0, 30f
        ADRL    x0, s_no_payload                // the engine decides if it needs one
        bl      efi_puts
        b       50f
30:     mov     x23, x0                         // file
        ADRL    x9, g_boot_t0
        mrs     x10, cntvct_el0
        ldr     x9, [x9]
        sub     x10, x10, x9
        mov     x9, #1000
        mul     x10, x10, x9
        mrs     x9, cntfrq_el0
        udiv    x10, x10, x9
        STG     x10, g_boot_load_ms
        // size: seek to the end, read the position, seek back
        mov     x1, #-1
        ldr     x9, [x23, #F_SETPOS]
        blr     x9
        mov     x0, x23
        add     x1, x29, #96
        ldr     x9, [x23, #F_GETPOS]
        blr     x9
        ldr     x24, [x29, #96]                 // size
        mov     x0, x23
        mov     x1, #0
        ldr     x9, [x23, #F_SETPOS]
        blr     x9
        cbz     x24, .Lno_model
        mov     x0, #0                          // AllocateAnyPages
        mov     x1, #2                          // EfiLoaderData
        add     x2, x24, #0xFFF
        lsr     x2, x2, #12
        add     x3, x29, #104
        ldr     x9, [x20, #BS_ALLOC_PAGES]
        blr     x9
        tbnz    x0, #63, .Lno_mem
        ldr     x25, [x29, #104]                // base
        mov     x26, #0                         // done
4:      cmp     x26, x24
        b.hs    5f
        sub     x9, x24, x26
        mov     x10, #READ_CHUNK
        cmp     x9, x10
        csel    x9, x9, x10, lo
        str     x9, [x29, #96]
        mov     x0, x23
        add     x1, x29, #96
        add     x2, x25, x26
        ldr     x9, [x23, #F_READ]
        blr     x9
        tbnz    x0, #63, .Lno_model
        ldr     x9, [x29, #96]
        cbz     x9, .Lno_model                  // short file
        add     x26, x26, x9
        ADRL    x0, s_dot
        bl      efi_puts
        b       4b
5:      mov     x0, x23
        ldr     x9, [x23, #F_CLOSE]
        blr     x9
        STG     x25, g_payload
        STG     x24, g_payload_len
        mov     w0, #BOOT_MODEL
        bl      boot_mark
        ADRL    x0, s_nl
        bl      efi_puts
50:

        // ---- does the firmware offer a network stack? (reported only) ----
        ADRL    x0, s_fw_net
        bl      efi_puts
        ADRL    x0, guid_snp
        bl      efi_has
        ADRL    x0, s_fw_tcp
        bl      efi_puts
        ADRL    x0, guid_tcp4_sb
        bl      efi_has
        ADRL    x0, s_nl
        bl      efi_puts

        // ---- wall clock (RuntimeServices->GetTime), best effort ----
        ldr     x9, [x19, #ST_RUNTIME]
        add     x0, x29, #96
        mov     x1, #0
        ldr     x9, [x9, #24]
        blr     x9
        tbnz    x0, #63, 6f
        add     x0, x29, #96
        bl      efi_time_to_unix
        STG     x0, g_epoch_base
        mrs     x9, cntvct_el0
        STG     x9, g_epoch_cnt
6:
        // ---- ACPI RSDP from the configuration tables ----
        ldr     x9, [x19, #ST_NTABLES]
        ldr     x10, [x19, #ST_TABLES]
        ADRL    x11, guid_acpi20
        ldp     x12, x13, [x11]
7:      cbz     x9, 8f
        ldp     x14, x15, [x10]
        cmp     x14, x12
        ccmp    x15, x13, #0, eq
        b.eq    71f
        add     x10, x10, #24
        sub     x9, x9, #1
        b       7b
71:     ldr     x14, [x10, #16]
        STG     x14, g_rsdp
8:
        // ---- what the ACPI tables say, printed while the firmware console
        // still works (the platform's own console depends on the SPCR) ----
        movz    w0, #0x5053
        movk    w0, #0x5243, lsl #16            // "SPCR"
        bl      acpi_find
        cbz     x0, 81f
        mov     x22, x0
        ADRL    x0, s_spcr
        bl      efi_puts
        ldrb    w0, [x22, #36]                  // interface type
        bl      efi_puthex
        ADRL    x0, s_spcr_gas
        bl      efi_puts
        ldr     w0, [x22, #40]                  // space id, bit width, bit offset, access size
        bl      efi_puthex
        ADRL    x0, s_addr
        bl      efi_puts
        ldr     x0, [x22, #44]
        bl      efi_puthex
        ADRL    x0, s_nl
        bl      efi_puts
81:     movz    w0, #0x434D
        movk    w0, #0x4746, lsl #16            // "MCFG"
        bl      acpi_find
        cbz     x0, 82f
        mov     x22, x0
        ADRL    x0, s_mcfg
        bl      efi_puts
        ldr     x0, [x22, #44]
        bl      efi_puthex
        ADRL    x0, s_buses
        bl      efi_puts
        ldrh    w0, [x22, #54]                  // first and last bus
        bl      efi_puthex
        ADRL    x0, s_nl
        bl      efi_puts
82:     movz    w0, #0x4F49
        movk    w0, #0x5452, lsl #16            // "IORT"
        bl      acpi_find
        cbz     x0, 83f
        ADRL    x0, s_iort
        bl      efi_puts
83:
        ADRL    x0, s_exit_bs
        bl      efi_puts

        // ---- memory map + ExitBootServices (retry once on a stale key) ----
        mov     w27, #2
9:      mov     x9, #MMAP_BUF_SIZE
        ADRL    x0, g_mmap_size
        str     x9, [x0]
        ADRL    x1, g_mmap_buf
        add     x2, x29, #96                    // map key
        ADRL    x3, g_mmap_desc_size
        add     x4, x29, #104                   // descriptor version
        ldr     x9, [x20, #BS_GET_MMAP]
        blr     x9
        tbnz    x0, #63, .Lno_map
        LDG     x0, g_efi_image
        ldr     x1, [x29, #96]
        ldr     x9, [x20, #BS_EXIT_BS]
        blr     x9
        tbz     x0, #63, 10f
        subs    w27, w27, #1
        b.ne    9b
        b       .Lno_map
10:     mov     w0, #BOOT_EBS
        bl      boot_mark
        b       kernel_main                     // boot services are gone

.Lno_volume:
        ADRL    x0, s_err_volume
        b       .Lfail
.Lno_model:
        ADRL    x0, s_err_model
        b       .Lfail
.Lno_mem:
        ADRL    x0, s_err_mem
        b       .Lfail
.Lno_map:
        ADRL    x0, s_err_map
.Lfail:
        bl      efi_puts
        mov     x0, #1
        orr     x0, x0, #(1 << 63)              // EFI_LOAD_ERROR
        LEAVE   32
        .size efi_entry, . - efi_entry

// ----------------------------------------------------------------------------
// efi_puts(x0 = NUL-terminated ASCII): ConOut->OutputString, "\n" as CR LF.
// ----------------------------------------------------------------------------
        .type efi_puts, %function
efi_puts:
        stp     x29, x30, [sp, #-176]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
1:      add     x9, x29, #32                    // up to 64 UTF-16 units + NUL
        mov     x10, #0
2:      ldrb    w11, [x19]
        cbz     w11, 3f
        cmp     x10, #62
        b.hs    3f
        add     x19, x19, #1
        cmp     w11, #'\n'
        b.ne    21f
        mov     w12, #'\r'
        strh    w12, [x9, x10, lsl #1]
        add     x10, x10, #1
21:     strh    w11, [x9, x10, lsl #1]
        add     x10, x10, #1
        b       2b
3:      strh    wzr, [x9, x10, lsl #1]
        cbz     x10, 4f
        LDG     x0, g_efi_systab
        ldr     x0, [x0, #ST_CONOUT]
        mov     x1, x9
        ldr     x9, [x0, #8]                    // OutputString
        blr     x9
        b       1b
4:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #176
        ret
        .size efi_puts, . - efi_puts

// efi_puthex(x0 = value): "0x" and the significant hex digits
efi_puthex:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        add     x9, x29, #16
        mov     w10, #'0'
        strb    w10, [x9], #1
        mov     w10, #'x'
        strb    w10, [x9], #1
        mov     w11, #60
        mov     w12, #0                         // a digit has been written
1:      lsr     x10, x0, x11
        and     w10, w10, #15
        orr     w12, w12, w10
        cbnz    w12, 2f
        cbnz    w11, 3f
2:      cmp     w10, #10
        add     w13, w10, #'0'
        add     w10, w10, #'a' - 10
        csel    w10, w13, w10, lo
        strb    w10, [x9], #1
3:      subs    w11, w11, #4
        b.pl    1b
        strb    wzr, [x9]
        add     x0, x29, #16
        bl      efi_puts
        ldp     x29, x30, [sp], #48
        ret

// efi_has(x0 = protocol GUID): print "yes" or "no" (LocateProtocol)
efi_has:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        mov     x1, #0
        add     x2, x29, #16
        LDG     x9, g_efi_systab
        ldr     x9, [x9, #ST_BOOT]
        ldr     x9, [x9, #320]                  // LocateProtocol
        blr     x9
        ADRL    x9, s_yes
        tbz     x0, #63, 1f
        ADRL    x9, s_no
1:      mov     x0, x9
        bl      efi_puts
        ldp     x29, x30, [sp], #32
        ret

// ----------------------------------------------------------------------------
// efi_open(x0 = ASCII file name in the volume root) -> x0 = file or 0
// ----------------------------------------------------------------------------
        .type efi_open, %function
efi_open:
        stp     x29, x30, [sp, #-304]!
        mov     x29, sp
        add     x9, x29, #32
        mov     w10, #'\\'
        strh    w10, [x9], #2
        mov     x11, #0
1:      ldrb    w10, [x0], #1
        strh    w10, [x9], #2
        cbz     w10, 2f
        add     x11, x11, #1
        cmp     x11, #120
        b.lo    1b
        strh    wzr, [x9]
2:      LDG     x0, g_efi_root
        add     x1, x29, #16
        add     x2, x29, #32
        mov     x3, #1                          // EFI_FILE_MODE_READ
        mov     x4, #0
        ldr     x9, [x0, #F_OPEN]
        blr     x9
        tbnz    x0, #63, 3f
        ldr     x0, [x29, #16]
        b       4f
3:      mov     x0, #0
4:      ldp     x29, x30, [sp], #304
        ret
        .size efi_open, . - efi_open

// ----------------------------------------------------------------------------
// efi_time_to_unix(x0 = EFI_TIME*) -> x0 = seconds since 1970 (UTC assumed
// when the time zone is unspecified). Days-from-civil algorithm.
// ----------------------------------------------------------------------------
        .type efi_time_to_unix, %function
efi_time_to_unix:
        ldrh    w1, [x0]                        // year
        ldrb    w2, [x0, #2]                    // month
        ldrb    w3, [x0, #3]                    // day
        cmp     w2, #2
        cset    w9, ls
        sub     x1, x1, x9                      // y -= (m <= 2)
        mov     x10, #400
        udiv    x11, x1, x10                    // era
        msub    x12, x11, x10, x1               // yoe
        mov     w13, #9
        mov     w14, #-3
        cmp     w2, #2
        csel    w13, w13, w14, ls
        add     w13, w2, w13                    // m + (m > 2 ? -3 : 9)
        mov     w14, #153
        mul     w13, w13, w14
        add     w13, w13, #2
        mov     w14, #5
        udiv    w13, w13, w14
        add     w13, w13, w3
        sub     w13, w13, #1                    // doy
        mov     x14, #365
        mul     x15, x12, x14
        add     x15, x15, x12, lsr #2
        mov     x14, #100
        udiv    x16, x12, x14
        sub     x15, x15, x16
        add     x15, x15, x13                   // doe
        ldr     x14, =146097
        mul     x11, x11, x14
        add     x11, x11, x15
        ldr     x14, =719468
        sub     x11, x11, x14                   // days since 1970-01-01
        ldr     x14, =86400
        mul     x11, x11, x14
        ldrb    w2, [x0, #4]
        ldrb    w3, [x0, #5]
        ldrb    w4, [x0, #6]
        mov     x14, #3600
        madd    x11, x2, x14, x11
        mov     x14, #60
        madd    x11, x3, x14, x11
        add     x0, x11, x4
        ret
        .size efi_time_to_unix, . - efi_time_to_unix
        .ltorg

        .section .rodata
        .balign 8
guid_loaded_image:
        .long   0x5B1B31A1
        .short  0x9562, 0x11D2
        .byte   0x8E, 0x3F, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B
guid_sfs:
        .long   0x964E5B22
        .short  0x6459, 0x11D2
        .byte   0x8E, 0x39, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B
guid_acpi20:
        .long   0x8868E871
        .short  0xE4F1, 0x11D3
        .byte   0xBC, 0x22, 0x00, 0x80, 0xC7, 0x3C, 0x88, 0x81
guid_snp:                                       // EFI_SIMPLE_NETWORK_PROTOCOL
        .long   0xA19832B9
        .short  0xAC25, 0x11D3
        .byte   0x9A, 0x2D, 0x00, 0x90, 0x27, 0x3F, 0xC1, 0x4D
guid_tcp4_sb:                                   // EFI_TCP4_SERVICE_BINDING_PROTOCOL
        .long   0x00720665
        .short  0x67EB, 0x4A99
        .byte   0xBA, 0xF7, 0xD3, 0xC3, 0x3A, 0x1C, 0x7C, 0xC9
s_spcr:         .asciz "acpi: SPCR interface type "
s_spcr_gas:     .asciz ", address space/width/offset/access "
s_addr:         .asciz ", address "
s_mcfg:         .asciz "acpi: MCFG ecam "
s_buses:        .asciz ", first/last bus "
s_iort:         .asciz "acpi: IORT present\n"
s_fw_net:       .asciz "firmware network protocols present: SNP "
s_fw_tcp:       .asciz ", TCP4 "
s_yes:          .asciz "yes"
s_no:           .asciz "no"
s_banner:       .asciz "\nllm.asm bare metal (UEFI, AArch64)\n"
s_cfg_name:     .asciz "LLM.CFG"
s_loading:      .asciz "loading "
s_dot:          .asciz "."
s_no_payload:   .asciz ": not found\n"
s_nl:           .asciz "\n"
s_exit_bs:      .asciz "leaving boot services\n"
s_err_volume:   .asciz "error: cannot open the boot volume\n"
s_err_model:    .asciz "\nerror: cannot read the payload file\n"
s_err_mem:      .asciz "\nerror: not enough memory for the payload file\n"
s_err_map:      .asciz "error: ExitBootServices failed\n"

        .bss
        .balign 16
        .global g_efi_image, g_efi_systab, g_efi_root, g_rsdp
        .global g_payload, g_payload_len, g_epoch_base, g_epoch_cnt
        .global g_mmap_buf, g_mmap_size, g_mmap_desc_size, g_cfg_buf
g_efi_image:    .quad 0
g_efi_systab:   .quad 0
g_efi_root:     .quad 0
g_rsdp:         .quad 0
g_payload:      .quad 0
g_payload_len:  .quad 0
g_epoch_base:   .quad 0
g_epoch_cnt:    .quad 0
g_mmap_size:    .quad 0
g_mmap_desc_size: .quad 0
g_cfg_buf:      .skip CFG_BUF_SIZE
g_mmap_buf:     .skip MMAP_BUF_SIZE
