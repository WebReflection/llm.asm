// ============================================================================
// gvnic_mock.s -- off-hardware test of platform/gvnic.s (Linux user program,
// run under qemu-aarch64 or natively; driven by gvnic_test.py).
//
// The driver object is linked unchanged. This file replaces its three MMIO
// entry points (gv_rd32, gv_wr32, gv_wr16) and the PCI / ACPI lookups of
// gvnic_probe with a model of the device: a configuration space with an
// MSI-X capability, the registers, the admin queue, and both queue formats
// (GQI and DQO) with either way of naming buffers (page list, address),
// following Linux's gve_register.h, gve_adminq.h, gve_desc.h and
// gve_desc_dqo.h. Everything the driver hands to the "device" is written to
// stdout as records {u32 type, u32 length, bytes} for the Python side to
// check field by field.
//
// The model is written from the same sources as the driver, so it shows that
// the driver does what those sources say, not that a real device agrees.
// Where iPXE's driver reports how the real device behaves, the model does the
// same: it refuses queue creation when fewer event counters were configured
// than it has, and it completes DQO transmits out of order with the other
// completion types mixed in.
//
//   argv[1]: a name of the table `modes` below
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .equ    SYS_write,      64
        .equ    SYS_exit,       93
        .equ    LOG_SIZE,       48 * 1048576
        .equ    HEAP_SIZE,      8 * 1048576
        .equ    REC_REG,        1               // u32 BAR (0 registers, 1 doorbells, 2 MSI-X table), offset, value, width
        .equ    REC_ADMIN,      2               // 64-byte admin command
        .equ    REC_PAGES,      3               // page list of the REGISTER command before it
        .equ    REC_TXD,        4               // 16-byte TX descriptor
        .equ    REC_TXDATA,     5               // the bytes it points at
        .equ    REC_RXRING,     6               // GQI: the data ring when the RX queue is created
        .equ    REC_RXD,        7               // DQO: 32-byte RX descriptor seen at the doorbell
        .equ    REC_RXFRAME,    8               // frame returned by gvnic_rx
        .equ    REC_RESULT,     9               // u32 what, u32 value
        .equ    REC_SENT,       10              // frame handed to gvnic_tx
        .equ    REC_INJECT,     11              // frame the device received from the wire
        .equ    REC_TXC,        12              // TX completion written: DQO u32 tag, u32 type; GQI u32 counter, 0
        .equ    REC_RXC,        13              // RX completion written: u32 tag (GQI: slot), u32 kind
        .equ    REC_DESC,       14              // device descriptor as answered
        .equ    REC_STATS,      15              // the driver's counters (gvnic_stat) at the end
        .equ    NSTATS,         14
        .equ    STAGE_MAX,      64
        .equ    IDX_IRQ0,       3               // doorbell indices the model hands out
        .equ    IDX_IRQ1,       5
        .equ    IDX_TX,         8
        .equ    IDX_RX,         9
        .equ    CNT_TX,         5               // event counter of the TX queue
        .equ    CNT_RX,         6
        .equ    NEVENTS,        32
        .equ    BAR_SIZE,       4096
        .equ    MSIX_OFFSET,    0x800
        .equ    MSIX_VECTORS,   17
        .equ    OK,             1
        .equ    E_PRECOND,      0xFFFFFFF5
        .equ    E_INTERNAL,     0xFFFFFFF6
        .equ    E_INVAL,        0xFFFFFFF7
        .equ    E_NOTFOUND,     0xFFFFFFF8
        .equ    E_RESOURCE,     0xFFFFFFFC
        .equ    E_UNIMPL,       0xFFFFFFFE
        // mode flags
        .equ    F_NOITS,        1               // no ITS in the MADT
        .equ    F_NOMSIX,       2               // no capability list
        .equ    F_REFUSE_GQI,   4               // TX queue creation fails in the GQI formats
        .equ    F_HOSTRESET,    8               // the host resets the device in mid-run
        .equ    F_STALE,        16              // the admin queue register is not 0 at probe
        .equ    F_FORCE,        32              // LLM.CFG gvnic=dqo-rda
        .equ    F_NODEV,        64              // no such PCI function
        .equ    F_BADOPTS,      128             // the option list overruns the descriptor
        .equ    F_REFUSE_ALL,   256             // TX queue creation always fails
        .equ    F_BADDB,        512             // a doorbell index outside the BAR
        .equ    F_EXTRAOPTS,    1024            // options the driver does not know
        .equ    F_BIGMSIX,      2048            // an MSI-X table larger than its BAR
        .equ    F_RETRY,        4096            // the stack reports no answer: every other format in turn
        .equ    F_STALE2,       8192            // commands already executed, the page register 0 all the same
        .equ    QPL_ENTRY,      16 + 64 * 8     // id, pages, copy of the list
        .equ    POSTED_MAX,     256

        .text
        .global _start
        .global gv_rd32, gv_wr32, gv_wr16
        .global plat_alloc, plat_clock_ns, kputs, kputx, kputu, kputc
        .global g_nic_trace, g_nic_mtu, g_cfg, ob_s, ob_u, ob_c
        .global pci_find, pci_bdf, pci_enable, pci_bar, pci_bar_size, smmu_bypass, acpi_find

// ---- log ---------------------------------------------------------------------
// rec(w0 = type, x1 = bytes, x2 = length). Clobbers x9-x12.
rec:    LDG     x9, m_logp
        stp     w0, w2, [x9], #8
1:      cbz     x2, 2f
        ldrb    w10, [x1], #1
        strb    w10, [x9], #1
        sub     x2, x2, #1
        b       1b
2:      STG     x9, m_logp, x10
        ret
// rec2(w0 = type, w1 = a, w2 = b): a two-word record. Clobbers x9, x10.
rec2:   LDG     x9, m_logp
        mov     w10, #8
        stp     w0, w10, [x9], #8
        stp     w1, w2, [x9], #8
        STG     x9, m_logp, x10
        ret
// rec4(w0 = type, w1..w4): a four-word record. Clobbers x9, x10.
rec4:   LDG     x9, m_logp
        mov     w10, #16
        stp     w0, w10, [x9], #8
        stp     w1, w2, [x9], #8
        stp     w3, w4, [x9], #8
        STG     x9, m_logp, x10
        ret

// ---- platform stubs ----------------------------------------------------------
plat_alloc:                                     // zeroed, page aligned, from .bss
        add     x0, x0, #0xFFF
        and     x0, x0, #~0xFFF
        LDG     x9, m_heap
        cbnz    x9, 1f
        ADRL    x9, m_heap_mem
        add     x9, x9, #0xFFF
        and     x9, x9, #~0xFFF
1:      add     x10, x9, x0
        STG     x10, m_heap, x11
        mov     x0, x9
        ret
plat_clock_ns:                                  // 1 ms per call: timeouts end quickly
        LDG     x0, m_clock
        ldr     x9, =1000000
        add     x0, x0, x9
        STG     x0, m_clock, x9
        ret
        .ltorg
kputs:  mov     x9, x0                          // console -> stderr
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
kputu:  b       kputx
kputc:  sub     sp, sp, #16
        strb    w0, [sp]
        mov     x0, #2
        mov     x1, sp
        mov     x2, #1
        mov     x8, #SYS_write
        svc     #0
        add     sp, sp, #16
        ret

// ---- PCI and ACPI as gvnic_probe sees them -------------------------------------
ob_s:                                           // HTTP body buffer: not in this test
ob_u:
ob_c:   ret
pci_find:                                       // (w0 = vendor, x1 = ids) -> configuration space
        LDG     x9, m_flags
        tst     x9, #F_NODEV
        b.ne    1f
        mov     w9, #0x1AE0
        cmp     w0, w9
        b.ne    1f
        ldrh    w9, [x1]
        cmp     w9, #0x42
        b.ne    1f
        ADRL    x0, m_pcicfg
        ret
1:      mov     x0, #0
        ret
pci_bdf:
        mov     x0, #0x28                       // 00:05.0
        ret
pci_enable:
        ldrh    w9, [x0, #4]
        mov     w10, #0x406
        orr     w9, w9, w10
        strh    w9, [x0, #4]
        ret
pci_bar:                                        // (x0, w1 = BAR): 0 registers, 2 doorbells, 4 MSI-X table
        mov     x9, x1
        mov     x0, #0
        cbnz    w9, 1f
        ADRL    x0, m_bar0
        ret
1:      cmp     w9, #2
        b.ne    2f
        ADRL    x0, m_bar2
        ret
2:      cmp     w9, #4
        b.ne    3f
        ADRL    x0, m_bar4
3:      ret
pci_bar_size:
        mov     x0, #BAR_SIZE
        ret
smmu_bypass:
        ret
acpi_find:                                      // only the MADT, and only with an ITS in it
        mov     w9, #0x5041
        movk    w9, #0x4349, lsl #16
        cmp     w0, w9
        b.ne    1f
        LDG     x9, m_flags
        tst     x9, #F_NOITS
        b.ne    1f
        ADRL    x0, m_madt
        ret
1:      mov     x0, #0
        ret

// which(x0 = address) -> w0 = BAR kind (0, 1, 2; 9 = none of them), w1 = offset
which:  ADRL    x9, m_bar0
        sub     x10, x0, x9
        cmp     x10, #BAR_SIZE
        b.hs    1f
        mov     w0, #0
        mov     w1, w10
        ret
1:      ADRL    x9, m_bar2
        sub     x10, x0, x9
        cmp     x10, #BAR_SIZE
        b.hs    2f
        mov     w0, #1
        mov     w1, w10
        ret
2:      ADRL    x9, m_bar4
        sub     x10, x0, x9
        cmp     x10, #BAR_SIZE
        b.hs    3f
        mov     w0, #2
        mov     w1, w10
        ret
3:      mov     w1, w0
        mov     w0, #9
        ret

// ---- registers -----------------------------------------------------------------
gv_rd32:
        stp     x29, x30, [sp, #-16]!
        bl      which
        ldp     x29, x30, [sp], #16
        cbnz    w0, 9f
        cmp     w1, #0x10                       // admin queue page
        b.ne    1f
        LDG     w0, m_pfn
        ret
1:      cmp     w1, #0x18                       // admin event counter
        b.ne    2f
        LDG     w0, m_evt
        rev     w0, w0
        ret
2:      cmp     w1, #0x00                       // device status: link up
        b.ne    3f
        mov     w0, #0x04000000
        ret
3:      cmp     w1, #0x08
        ccmp    w1, #0x0C, #4, ne
        b.ne    9f
        mov     w0, #0x10000000                 // 16 queues each way
        ret
9:      mov     w0, #0
        ret

gv_wr16:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     w19, w1
        bl      which
        mov     w2, w1
        mov     w1, w0
        mov     w3, w19
        mov     w4, #2
        mov     w0, #REC_REG
        bl      rec4
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

        .type gv_wr32, %function
gv_wr32:
        ENTER
        mov     w21, w1
        bl      which
        mov     w19, w0                         // BAR kind
        mov     w20, w1                         // offset
        mov     w0, #REC_REG
        mov     w1, w19
        mov     w2, w20
        mov     w3, w21
        mov     w4, #4
        bl      rec4
        cmp     w19, #1
        b.eq    .Ldoorbell
        cbnz    w19, .Lw_ret
        cmp     w20, #0x10
        b.ne    1f
        STG     w21, m_pfn
        cbnz    w21, .Lw_ret
        bl      mock_clear                      // writing 0 resets the device
        b       .Lw_ret
1:      cmp     w20, #0x14
        b.ne    .Lw_ret
        rev     w22, w21                        // commands issued
2:      LDG     w9, m_evt
        cmp     w9, w22
        b.hs    .Lw_ret                         // (a stale count above the doorbell: nothing runs)
        bl      mock_admin
        b       2b
.Ldoorbell:
        // DQO: completions are written out when the queue's interrupt is
        // asserted, which needs it re-armed (as iPXE found); or when enough
        // of them wait (128 bytes)
        cmp     w21, #0x19
        b.ne    2f
        cmp     w20, #IDX_IRQ0 * 4
        b.ne    1f
        mov     x9, #1
        STG     x9, m_armed0
        LDG     x9, m_hold
        cbnz    x9, .Lw_ret
        LDG     x9, m_ntxpend
        cbz     x9, .Lw_ret
        bl      mock_tx_flush
        b       .Lw_ret
1:      cmp     w20, #IDX_IRQ1 * 4
        b.ne    2f
        mov     x9, #1
        STG     x9, m_armed1
        bl      rx_flush
        b       .Lw_ret
2:      cmp     w20, #IDX_TX * 4
        b.ne    3f
        mov     w0, w21
        bl      mock_tx_doorbell
        b       .Lw_ret
3:      cmp     w20, #IDX_RX * 4
        b.ne    .Lw_ret
        mov     w0, w21
        bl      mock_rx_doorbell
.Lw_ret:
        LEAVE
        .size gv_wr32, . - gv_wr32

// mock_clear: the state a reset leaves
mock_clear:
        STG     xzr, m_evt
        STG     xzr, m_configured
        STG     xzr, m_nqpl
        STG     xzr, m_tx_created
        STG     xzr, m_rx_created
        STG     xzr, m_ntxpend
        STG     xzr, m_nposted
        STG     xzr, m_format
        STG     xzr, m_nstage
        STG     xzr, m_armed0
        STG     xzr, m_armed1
        ret

// find_qpl(w0 = id) -> x0 = entry or 0. Clobbers x9-x11.
find_qpl:
        LDG     x9, m_nqpl
        ADRL    x10, m_qpl
1:      cbz     x9, 2f
        ldr     x11, [x10]
        cmp     x11, w0, uxtw
        b.eq    3f
        add     x10, x10, #QPL_ENTRY
        sub     x9, x9, #1
        b       1b
2:      mov     x0, #0
        ret
3:      mov     x0, x10
        ret

// resolve(x0 = address or page list offset, x1 = page list entry or 0)
//   -> x0 = address, 0 if the offset is outside the list. Clobbers x9-x11.
resolve:
        cbz     x1, 2f
        lsr     x9, x0, #12
        ldr     x10, [x1, #8]
        cmp     x9, x10
        b.hs    1f
        add     x10, x1, #16
        ldr     x10, [x10, x9, lsl #3]
        rev     x10, x10
        and     x0, x0, #0xFFF
        add     x0, x10, x0
        ret
1:      mov     x0, #0
2:      ret

// ---- admin queue ---------------------------------------------------------------
// mock_admin: execute the command at index m_evt
        .type mock_admin, %function
mock_admin:
        ENTER
        LDG     w9, m_pfn
        rev     w9, w9
        lsl     x9, x9, #12                     // the page the driver named
        LDG     x10, m_evt
        and     x10, x10, #63
        add     x21, x9, x10, lsl #6            // the command
        mov     w0, #REC_ADMIN
        mov     x1, x21
        mov     x2, #64
        bl      rec
        ldrb    w22, [x21, #3]                  // opcode
        mov     w23, #OK
        LDG     x27, m_flags
        LDG     x28, m_format
        cmp     w22, #1
        b.eq    .La_describe
        cmp     w22, #2
        b.eq    .La_configure
        cmp     w22, #3
        b.eq    .La_register
        cmp     w22, #5
        b.eq    .La_tx
        cmp     w22, #6
        b.eq    .La_rx
        mov     w23, #E_UNIMPL
        b       .La_done

        // ---- describe: the descriptor and its options ----
.La_describe:
        ldr     w9, [x21, #16]
        rev     w9, w9
        cmp     w9, #1                          // descriptor version
        b.ne    .La_inval
        ldr     w9, [x21, #20]
        rev     w9, w9
        cmp     w9, #256
        b.lo    .La_inval
        ldr     x24, [x21, #8]
        rev     x24, x24
        mov     x0, x24
        mov     w1, #0
        mov     x2, #256
        bl      k_memset
        mov     x9, #0x400
        rev     x9, x9
        str     x9, [x24]                       // max_registered_pages
        LDG     w9, m_txn
        rev16   w9, w9
        strh    w9, [x24, #10]
        LDG     w9, m_rxn
        rev16   w9, w9
        strh    w9, [x24, #12]
        mov     w9, #0x0100
        strh    w9, [x24, #14]                  // default_num_queues 1
        mov     w9, #0xB405                     // MTU 1460
        strh    w9, [x24, #16]
        mov     w9, #NEVENTS << 8
        strh    w9, [x24, #18]
        mov     w9, #0x0002                     // pages per page list: 512
        strh    w9, [x24, #20]
        strh    w9, [x24, #22]
        ldr     w9, =0x800A0142                 // MAC 42:01:0a:80:00:02
        str     w9, [x24, #24]
        mov     w9, #0x0200
        strh    w9, [x24, #28]
        add     x25, x24, #40                   // next option
        mov     w26, #0                         // options written
        tst     x27, #F_EXTRAOPTS
        b.eq    1f
        mov     w0, #8                          // jumbo frames
        mov     w1, #8
        bl      .La_opt
1:      LDG     x20, m_opts
        mov     w19, #2
2:      lsr     x9, x20, x19
        tbz     x9, #0, 3f
        mov     w0, w19
        mov     w1, #4                          // GQI options: 4 bytes, DQO: 8
        cmp     w19, #4
        b.lo    21f
        mov     w1, #8
21:     bl      .La_opt
3:      add     w19, w19, #1
        cmp     w19, #8
        b.lo    2b
        tst     x27, #F_EXTRAOPTS
        b.eq    4f
        mov     w0, #78                         // an id past anything known, odd length
        mov     w1, #3
        bl      .La_opt
4:      sub     x9, x25, x24
        rev16   w9, w9
        strh    w9, [x24, #32]                  // total_length
        tst     x27, #F_BADOPTS
        b.eq    5f
        mov     w0, #4                          // claims more bytes than the descriptor has
        mov     w1, #0x4000
        bl      .La_opt
5:      rev16   w9, w26
        strh    w9, [x24, #30]                  // num_device_options
        mov     w0, #REC_DESC
        mov     x1, x24
        mov     x2, #256
        bl      rec
        b       .La_done
// .La_opt(w0 = id, w1 = length): header at x25, body zero; x25 and w26 move on
.La_opt:
        rev16   w9, w0
        strh    w9, [x25]
        rev16   w9, w1
        strh    w9, [x25, #2]
        str     wzr, [x25, #4]
        add     x25, x25, #8
        cmp     w1, #64
        b.hi    1f
        add     x25, x25, x1
1:      add     w26, w26, #1
        ret

        // ---- configure ----
.La_configure:
        ldrb    w24, [x21, #40]                 // queue format
        sub     w9, w24, #1
        cmp     w9, #4
        b.hs    .La_inval
        LDG     x10, m_opts
        cbnz    x10, 1f
        cmp     w24, #2                         // nothing offered: GQI-QPL only
        b.ne    .La_inval
        b       2f
1:      ADRL    x11, opt_of_format
        ldrb    w11, [x11, x9]
        lsr     x10, x10, x11
        tbz     x10, #0, .La_inval
2:      ldr     w9, [x21, #28]
        rev     w9, w9                          // notification blocks
        cmp     w9, #2
        b.lo    .La_inval
        ldr     w10, [x21, #32]
        rev     w10, w10                        // their stride
        cmp     w10, #4
        b.lo    .La_inval
        ldr     w11, [x21, #36]
        cbnz    w11, .La_inval                  // first MSI-X vector of the blocks
        ldr     x12, [x21, #16]
        rev     x12, x12
        cbz     x12, .La_inval
        mov     w13, #IDX_IRQ0 << 24
        str     w13, [x12]
        mov     w13, #IDX_IRQ1 << 24
        str     w13, [x12, x10]
        ldr     x12, [x21, #8]
        rev     x12, x12
        cbz     x12, .La_inval
        STG     x12, m_counters
        ldr     w12, [x21, #24]
        rev     w12, w12
        STG     x12, m_ncnt
        STG     x9, m_nirq
        STG     x24, m_format
        mov     x9, #1
        STG     x9, m_configured
        b       .La_done

        // ---- register a page list ----
.La_register:
        LDG     x9, m_configured
        cbz     x9, .La_precond
        tbnz    x28, #0, .La_inval              // formats 1 and 3 name buffers by address
        ldr     x9, [x21, #24]
        rev     x9, x9
        cmp     x9, #4096
        b.ne    .La_inval
        ldr     w24, [x21, #12]
        rev     w24, w24                        // pages
        cbz     w24, .La_inval
        cmp     w24, #64
        b.hi    .La_inval
        LDG     x25, m_nqpl
        cmp     x25, #2
        b.hs    .La_resource
        ldr     x26, [x21, #16]
        rev     x26, x26                        // the list
        mov     w0, #REC_PAGES
        mov     x1, x26
        lsl     x2, x24, #3
        bl      rec
        ADRL    x9, m_qpl
        mov     x10, #QPL_ENTRY
        madd    x9, x25, x10, x9
        ldr     w10, [x21, #8]
        rev     w10, w10
        stp     x10, x24, [x9]
        add     x0, x9, #16
        mov     x1, x26
        lsl     x2, x24, #3
        bl      k_memcpy
        add     x25, x25, #1
        STG     x25, m_nqpl
        b       .La_done

        // ---- create the TX queue ----
.La_tx: LDG     x9, m_configured
        cbz     x9, .La_precond
        LDG     x9, m_ncnt                      // as iPXE found: every counter must have been given
        cmp     x9, #NEVENTS
        b.lo    .La_precond
        tst     x27, #F_REFUSE_ALL
        b.ne    .La_internal
        tst     x27, #F_REFUSE_GQI
        b.eq    1f
        cmp     x28, #3
        b.lo    .La_internal
1:      ldrh    w24, [x21, #48]
        rev16   w24, w24                        // ring entries
        LDG     x9, m_txn
        cmp     x24, x9
        b.ne    .La_inval
        ldr     w0, [x21, #32]
        rev     w0, w0                          // page list id
        bl      .La_qpl
        STG     x0, m_txqpl
        ldr     w9, [x21, #36]
        rev     w9, w9
        LDG     x10, m_nirq
        cmp     x9, x10
        b.hs    .La_inval
        ldr     x25, [x21, #24]
        rev     x25, x25
        cbz     x25, .La_inval
        ldr     x26, [x21, #40]
        rev     x26, x26
        cmp     x28, #3
        b.lo    2f
        cbz     x26, .La_inval                  // DQO: a completion ring of the same size
        ldrh    w9, [x21, #50]
        rev16   w9, w9
        cmp     w9, w24
        b.ne    .La_inval
2:      STG     x25, m_txdesc
        STG     x26, m_txcmpl
        STG     xzr, m_tx_head
        STG     xzr, m_txc
        STG     xzr, m_ntxpend
        ldr     x9, [x21, #16]
        rev     x9, x9
        cbz     x9, .La_inval
        mov     w10, #IDX_TX << 24
        tst     x27, #F_BADDB
        b.eq    3f
        mov     w10, #0x00400000                // index 0x4000: past the BAR
3:      str     w10, [x9]
        mov     w10, #CNT_TX << 24
        str     w10, [x9, #4]
        mov     x9, #1
        STG     x9, m_tx_created
        b       .La_done
// .La_qpl(w0 = page list id) -> x0 = page list entry, 0 for the "address"
// id; leaves through .La_inval / .La_notfound when the id does not fit the format
.La_qpl:
        tbnz    x28, #0, 1f
        mov     x20, x30
        bl      find_qpl
        mov     x30, x20
        cbz     x0, .La_notfound
        ret
1:      cmn     w0, #1
        b.ne    .La_inval
        mov     x0, #0
        ret

        // ---- create the RX queue ----
.La_rx: LDG     x9, m_configured
        cbz     x9, .La_precond
        LDG     x9, m_ncnt
        cmp     x9, #NEVENTS
        b.lo    .La_precond
        ldrh    w24, [x21, #52]
        rev16   w24, w24
        LDG     x9, m_rxn
        cmp     x24, x9
        b.ne    .La_inval
        ldrh    w9, [x21, #54]
        cmp     w9, #0x0008                     // 2048-byte buffers
        b.ne    .La_inval
        ldr     w0, [x21, #48]
        rev     w0, w0
        bl      .La_qpl
        STG     x0, m_rxqpl
        ldr     w9, [x21, #20]
        rev     w9, w9
        LDG     x10, m_nirq
        cmp     x9, x10
        b.hs    .La_inval
        ldr     x25, [x21, #32]
        rev     x25, x25                        // ring the device writes
        ldr     x26, [x21, #40]
        rev     x26, x26                        // ring of buffers
        cbz     x25, .La_inval
        cbz     x26, .La_inval
        cmp     x28, #3
        b.lo    1f
        ldrh    w9, [x21, #56]
        rev16   w9, w9
        cmp     w9, w24
        b.ne    .La_inval
        b       2f
1:      mov     w0, #REC_RXRING
        mov     x1, x26
        lsl     x2, x24, #3
        bl      rec
2:      STG     x25, m_rxcmpl
        STG     x26, m_rxdesc
        STG     xzr, m_rx_head
        STG     xzr, m_rx_avail
        STG     xzr, m_rxc
        STG     xzr, m_rx_pidx
        STG     xzr, m_nposted
        mov     x9, #1
        STG     x9, m_seq
        ldr     x9, [x21, #24]
        rev     x9, x9
        cbz     x9, .La_inval
        mov     w10, #IDX_RX << 24
        str     w10, [x9]
        mov     w10, #CNT_RX << 24
        str     w10, [x9, #4]
        mov     x9, #1
        STG     x9, m_rx_created
        b       .La_done

.La_inval:
        mov     w23, #E_INVAL
        b       .La_done
.La_precond:
        mov     w23, #E_PRECOND
        b       .La_done
.La_internal:
        mov     w23, #E_INTERNAL
        b       .La_done
.La_notfound:
        mov     w23, #E_NOTFOUND
        b       .La_done
.La_resource:
        mov     w23, #E_RESOURCE
.La_done:
        rev     w9, w23
        str     w9, [x21, #4]
        LDG     x9, m_evt
        add     x9, x9, #1
        STG     x9, m_evt
        LEAVE
        .size mock_admin, . - mock_admin
        .ltorg

// ---- transmit ------------------------------------------------------------------
// mock_tx_doorbell(w0 = value written)
        .type mock_tx_doorbell, %function
mock_tx_doorbell:
        ENTER
        mov     w19, w0
        LDG     x9, m_tx_created
        cbz     x9, 9f
        LDG     x20, m_txn
        sub     x20, x20, #1                    // ring mask
        LDG     x21, m_tx_head
        LDG     x22, m_txdesc
        LDG     x28, m_format
        cmp     x28, #3
        b.hs    4f
        // GQI: the value is the number of descriptors written, big-endian
        rev     w19, w19
1:      cmp     w21, w19
        b.eq    3f
        and     x9, x21, x20
        add     x23, x22, x9, lsl #4
        mov     w0, #REC_TXD
        mov     x1, x23
        mov     x2, #16
        bl      rec
        ldr     x0, [x23, #8]
        rev     x0, x0
        LDG     x1, m_txqpl
        bl      resolve
        mov     x1, x0
        ldrh    w2, [x23, #6]
        rev16   w2, w2
        cbnz    x1, 2f
        mov     x2, #0
2:      mov     w0, #REC_TXDATA
        bl      rec
        add     x21, x21, #1
        b       1b
3:      STG     x21, m_tx_head
        LDG     x9, m_hold
        cbnz    x9, 9f
        bl      mock_tx_flush
        b       9f
        // DQO: the value is the ring index after the last descriptor
4:      and     x9, x21, x20
        cmp     w9, w19
        b.eq    6f
        add     x23, x22, x9, lsl #4
        mov     w0, #REC_TXD
        mov     x1, x23
        mov     x2, #16
        bl      rec
        ldr     x1, [x23]
        ldrh    w2, [x23, #14]
        and     w2, w2, #0x3FFF
        mov     w0, #REC_TXDATA
        bl      rec
        ldrh    w24, [x23, #12]                 // completion tag
        LDG     x10, m_ntxpend
        ADRL    x11, m_txpend
        strh    w24, [x11, x10, lsl #1]
        add     x10, x10, #1
        STG     x10, m_ntxpend
        add     x21, x21, #1
        LDG     x9, m_hold                      // held back: only the completions that
        cbz     x9, 4b                          // do not end a packet arrive meanwhile
        LDG     x9, m_noise
        cbz     x9, 4b
        mov     w0, #1
        mov     w1, w24
        bl      tx_cmpl
        mov     w0, #2
        orr     w1, w24, #0x8000
        bl      tx_cmpl
        mov     w0, #2                          // and one for the buffer's use before this
        sub     w1, w24, #0x40
        and     w1, w1, #0x7FFF
        bl      tx_cmpl
        b       4b
6:      STG     x21, m_tx_head
        LDG     x9, m_hold
        cbnz    x9, 9f
        LDG     x9, m_armed0                    // not re-armed: they wait, up to 16 of them
        cbnz    x9, 7f
        LDG     x9, m_ntxpend
        cmp     x9, #16
        b.lo    9f
7:      bl      mock_tx_flush
9:      LEAVE
        .size mock_tx_doorbell, . - mock_tx_doorbell

// mock_tx_flush: complete everything transmitted so far.
// GQI: the queue's event counter. DQO: one packet completion each (types 2
// and 3 in turn), in reverse order when m_reverse is set; with m_noise, the
// completions a driver must not take for the end of a packet in between.
        .type mock_tx_flush, %function
mock_tx_flush:
        ENTER
        LDG     x28, m_format
        cmp     x28, #3
        b.hs    1f
        LDG     x9, m_counters
        LDG     w1, m_tx_head
        rev     w10, w1
        str     w10, [x9, #CNT_TX * 4]
        mov     w0, #REC_TXC
        mov     w2, #0
        bl      rec2
        b       9f
1:      LDG     x19, m_ntxpend
        cbz     x19, 9f
        STG     xzr, m_armed0                   // the interrupt is asserted: masked until re-armed
        mov     x20, #0
2:      mov     x9, x20                         // which pending packet
        LDG     x10, m_reverse
        cbz     x10, 3f
        sub     x9, x19, x20
        sub     x9, x9, #1
3:      ADRL    x10, m_txpend
        ldrh    w21, [x10, x9, lsl #1]          // its tag
        LDG     x22, m_nproper
        LDG     x9, m_noise
        cbz     x9, 4f
        // packets the device never finishes: every 7th gets a miss
        // completion and nothing more, every 11th nothing at all; time then
        // passes (2 s, 6 s) and the driver must take the buffer back. A
        // completion for one of them arrives late, when the buffer may be
        // in another use.
        mov     x9, #7
        udiv    x10, x22, x9
        msub    x10, x10, x9, x22
        cmp     x10, #3
        b.ne    31f
        mov     w0, #1
        mov     w1, w21
        bl      tx_cmpl
        ldr     x23, =2000000000
        b       32f
31:     cmp     x10, #6
        b.ne    33f
        LDG     x9, m_late
        cbz     x9, 33f
        mov     w0, #3
        mov     w1, w9
        bl      tx_cmpl
        STG     xzr, m_late
33:     mov     x9, #11
        udiv    x10, x22, x9
        msub    x10, x10, x9, x22
        cmp     x10, #5
        b.ne    34f
        ldr     x23, =6000000000
32:     LDG     x9, m_clock
        add     x9, x9, x23
        STG     x9, m_clock
        STG     x21, m_late
        mov     w0, #REC_TXC
        mov     w1, w21
        mov     w2, #9                          // 9: the model will not complete this one
        bl      rec2
        b       5f
34:     mov     x9, #3
        udiv    x10, x22, x9
        msub    x10, x10, x9, x22
        cbnz    x10, 4f
        mov     w0, #4                          // descriptor completion
        LDG     w1, m_tx_head
        bl      tx_cmpl
        mov     w0, #1                          // miss completion for this packet
        mov     w1, w21
        bl      tx_cmpl
        mov     w0, #2                          // a tag that is no buffer
        mov     w1, #0x7FF
        bl      tx_cmpl
        mov     w0, #2                          // miss, marked in the tag
        orr     w1, w21, #0x8000
        bl      tx_cmpl
4:      and     w0, w22, #1
        add     w0, w0, #2                      // packet / re-injection
        mov     w1, w21
        bl      tx_cmpl
        LDG     x9, m_noise
        cbz     x9, 5f
        tst     x22, #3
        b.ne    5f
        mov     w0, #2                          // the same packet completed twice
        mov     w1, w21
        bl      tx_cmpl
5:      add     x22, x22, #1
        STG     x22, m_nproper
        add     x20, x20, #1
        cmp     x20, x19
        b.lo    2b
        STG     xzr, m_ntxpend
9:      LEAVE
        .size mock_tx_flush, . - mock_tx_flush

// tx_cmpl(w0 = type, w1 = tag): one DQO TX completion
tx_cmpl:
        stp     x29, x30, [sp, #-16]!
        LDG     x9, m_txc
        LDG     x10, m_txn
        sub     x11, x10, #1
        and     x11, x9, x11
        LDG     x12, m_txcmpl
        add     x12, x12, x11, lsl #3
        udiv    x13, x9, x10
        mvn     w13, w13
        and     w13, w13, #1                    // generation: 1 on the first pass
        lsl     w14, w0, #11
        orr     w14, w14, w13, lsl #15
        str     wzr, [x12, #4]
        strh    w1, [x12, #2]
        strh    w14, [x12]
        add     x9, x9, #1
        STG     x9, m_txc
        mov     w2, w0
        mov     w0, #REC_TXC
        bl      rec2
        ldp     x29, x30, [sp], #16
        ret

// ---- receive -------------------------------------------------------------------
// mock_rx_doorbell(w0 = value written)
        .type mock_rx_doorbell, %function
mock_rx_doorbell:
        ENTER
        mov     w19, w0
        LDG     x9, m_rx_created
        cbz     x9, 9f
        LDG     x28, m_format
        cmp     x28, #3
        b.hs    1f
        rev     w19, w19                        // GQI: slots the device may use
        STG     x19, m_rx_avail
        b       9f
1:      LDG     x20, m_rxn
        sub     x20, x20, #1
        LDG     x21, m_rx_pidx
        LDG     x22, m_rxdesc
2:      cmp     w21, w19
        b.eq    4f
        add     x23, x22, x21, lsl #5
        mov     w0, #REC_RXD
        mov     x1, x23
        mov     x2, #32
        bl      rec
        LDG     x9, m_nposted
        cmp     x9, #POSTED_MAX
        b.lo    3f
        mov     w0, #REC_RESULT
        mov     w1, #97                         // more buffers than the model keeps
        mov     w2, #0
        bl      rec2
        b       4f
3:      ADRL    x10, m_posted
        add     x10, x10, x9, lsl #4
        ldrh    w11, [x23]
        ldr     x12, [x23, #8]
        stp     x11, x12, [x10]
        add     x9, x9, #1
        STG     x9, m_nposted
        add     x21, x21, #1
        and     x21, x21, x20
        b       2b
4:      STG     x21, m_rx_pidx
9:      LEAVE
        .size mock_rx_doorbell, . - mock_rx_doorbell

// mock_inject(x0 = frame, x1 = length, w2 = kind): the wire delivers a frame.
//   0 as it should be          3 DQO: a completion naming no buffer
//   1 marked as an error         (GQI: as 1)
//   2 spread over two buffers  4 a length larger than a buffer
        .type mock_inject, %function
mock_inject:
        ENTER
        mov     x19, x0
        mov     x20, x1
        mov     w21, w2
        cbnz    w21, 1f
        mov     w0, #REC_INJECT
        mov     x1, x19
        mov     x2, x20
        bl      rec
1:      cmp     w21, #2
        b.ne    2f
        lsr     x22, x20, #1
        mov     x0, x19
        mov     x1, x22
        mov     w2, #5                          // first part: more follows
        bl      rx_put
        add     x0, x19, x22
        sub     x1, x20, x22
        mov     w2, #6                          // last part, no pad in front
        bl      rx_put
        b       9f
2:      mov     x0, x19
        mov     x1, x20
        mov     w2, w21
        bl      rx_put
9:      LEAVE
        .size mock_inject, . - mock_inject

// rx_put(x0 = bytes, x1 = length, w2 = kind: 0-4 as mock_inject, 5 = first
// part, 6 = last part): one buffer and its completion
        .type rx_put, %function
rx_put: ENTER
        mov     x19, x0
        mov     x20, x1
        mov     w21, w2
        LDG     x22, m_rxn
        LDG     x28, m_format
        cmp     x28, #3
        b.hs    .Lp_dqo
        // ---- GQI: the next slot, in order ----
        LDG     x23, m_rx_head
        LDG     x9, m_rx_avail
        cmp     w23, w9
        b.eq    .Lp_none
        sub     x9, x22, #1
        and     x24, x23, x9                    // slot
        LDG     x9, m_rxdesc
        ldr     x0, [x9, x24, lsl #3]
        rev     x0, x0
        LDG     x1, m_rxqpl
        bl      resolve
        cbz     x0, .Lp_none
        mov     x25, x20                        // length field
        cmp     w21, #6
        b.eq    1f
        mov     w9, #0xEEEE                     // the two pad bytes
        strh    w9, [x0], #2
        add     x25, x25, #2
1:      mov     x1, x19
        mov     x2, x20
        bl      k_memcpy
        cmp     w21, #4
        b.ne    2f
        mov     x25, #3000
2:      LDG     x9, m_rxcmpl
        add     x26, x9, x24, lsl #6
        mov     x0, x26
        mov     w1, #0
        mov     x2, #64
        bl      k_memset
        rev16   w9, w25
        strh    w9, [x26, #60]
        mov     w9, #0
        cmp     w21, #1
        ccmp    w21, #3, #4, ne
        b.ne    3f
        mov     w9, #0x08                       // error
3:      cmp     w21, #5
        b.ne    4f
        mov     w9, #0x20                       // continues
4:      strb    w9, [x26, #62]
        LDG     x10, m_seq
        dmb     ish
        strb    w10, [x26, #63]
        add     x10, x10, #1
        cmp     x10, #8
        mov     x11, #1
        csel    x10, x10, x11, lo
        STG     x10, m_seq
        add     x23, x23, #1
        STG     x23, m_rx_head
        mov     w0, #REC_RXC
        mov     w1, w24
        mov     w2, w21
        bl      rec2
        b       9f
        // ---- DQO: any buffer the driver has offered ----
.Lp_dqo:
        mov     w24, #0x155                     // kind 3: a tag that is no buffer
        cmp     w21, #3
        b.eq    3f
        LDG     x9, m_nposted
        cbz     x9, .Lp_none
        ADRL    x10, m_posted
        LDG     x11, m_inj
        add     x12, x11, #1
        STG     x12, m_inj
        tbz     x11, #0, 1f
        sub     x9, x9, #1                      // odd: the newest
        add     x12, x10, x9, lsl #4
        ldp     x24, x25, [x12]
        b       2f
1:      ldp     x24, x25, [x10]                 // even: the oldest; the rest move down
        sub     x9, x9, #1
        mov     x12, #0
11:     cmp     x12, x9
        b.hs    2f
        add     x13, x10, x12, lsl #4
        ldp     x14, x15, [x13, #16]
        stp     x14, x15, [x13]
        add     x12, x12, #1
        b       11b
2:      STG     x9, m_nposted
        mov     x0, x25
        mov     x1, x19
        mov     x2, x20
        bl      k_memcpy
3:      LDG     x23, m_nstage                   // the completion waits in the device
        cmp     x23, #STAGE_MAX
        b.hs    .Lp_none
        ADRL    x10, m_stage
        add     x26, x10, x23, lsl #5
        stp     xzr, xzr, [x26]
        stp     xzr, xzr, [x26, #16]
        mov     w9, #1                          // rxdid
        cmp     w21, #1
        b.ne    4f
        orr     w9, w9, #0x0400                 // rx_error
4:      strh    w9, [x26]
        mov     w9, #3                          // descriptor done, end of packet
        cmp     w21, #5
        b.ne    5f
        mov     w9, #1
5:      strb    w9, [x26, #8]
        strh    w24, [x26, #12]
        mov     x25, x20
        cmp     w21, #4
        b.ne    6f
        mov     x25, #3000
6:      strh    w25, [x26, #4]
        add     x23, x23, #1
        STG     x23, m_nstage
        mov     w0, #REC_RXC
        mov     w1, w24
        mov     w2, w21
        bl      rec2
        LDG     x9, m_armed1                    // written out if re-armed, or when four wait
        cbnz    x9, 7f
        cmp     x23, #4
        b.lo    9f
7:      bl      rx_flush
        b       9f
.Lp_none:
        mov     w0, #REC_RESULT
        mov     w1, #99                         // the driver had offered no buffer
        mov     w2, w21
        bl      rec2
9:      LEAVE
        .size rx_put, . - rx_put

// rx_flush: DQO: the waiting RX completions go to the ring, generation bit
// set; the interrupt is then masked until re-armed. Clobbers x9-x16.
rx_flush:
        LDG     x9, m_nstage
        cbz     x9, 3f
        STG     xzr, m_armed1
        ADRL    x10, m_stage
        LDG     x11, m_rxc
        LDG     x12, m_rxn
        LDG     x13, m_rxcmpl
1:      sub     x14, x12, #1
        and     x14, x11, x14
        add     x14, x13, x14, lsl #5
        ldp     x15, x16, [x10, #16]
        stp     x15, x16, [x14, #16]
        ldr     x15, [x10, #8]
        str     x15, [x14, #8]
        ldr     x15, [x10], #32
        udiv    x16, x11, x12
        mvn     w16, w16
        and     x16, x16, #1                    // generation
        orr     x15, x15, x16, lsl #46          // bit 14 of the word at +4
        dmb     ish
        str     x15, [x14]
        add     x11, x11, #1
        subs    x9, x9, #1
        b.ne    1b
        STG     x11, m_rxc
        STG     xzr, m_nstage
3:      ret

// ---- the test ----------------------------------------------------------------
// t_send(x23 = frame number, x24 = length, w25 = result id)
t_send: stp     x29, x30, [sp, #-16]!
        bl      make_frame
        mov     w0, #REC_SENT
        ADRL    x1, m_frame
        mov     x2, x24
        bl      rec
        ADRL    x0, m_frame
        mov     x1, x24
        bl      gvnic_tx
        mov     w2, w0
        mov     w0, #REC_RESULT
        mov     w1, w25
        bl      rec2
        ldp     x29, x30, [sp], #16
        ret
// t_recv(x23 = frame number, x24 = length): a good frame arrives; gvnic_rx
// must return it, and nothing after it
t_recv: stp     x29, x30, [sp, #-16]!
        add     x23, x23, #1000                 // a different pattern for the received frame
        bl      make_frame
        sub     x23, x23, #1000
        ADRL    x0, m_frame
        mov     x1, x24
        mov     w2, #0
        bl      mock_inject
        ADRL    x0, m_rxbuf
        bl      gvnic_rx
        mov     x2, x0
        mov     w0, #REC_RXFRAME
        ADRL    x1, m_rxbuf
        bl      rec
        ADRL    x0, m_rxbuf
        bl      gvnic_rx
        mov     w2, w0
        mov     w0, #REC_RESULT
        mov     w1, #3                          // 3: gvnic_rx with nothing pending
        bl      rec2
        ldp     x29, x30, [sp], #16
        ret
// t_bad(w2 = kind): a frame the driver must drop
t_bad:  stp     x29, x30, [sp, #-16]!
        ADRL    x0, m_junk
        mov     x1, #700
        bl      mock_inject
        ldp     x29, x30, [sp], #16
        ret
// t_traffic(x26 = frames, w25 = result id): frames of five lengths; with every
// third one, a frame arrives too
t_traffic:
        stp     x29, x30, [sp, #-16]!
        mov     x23, #0
1:      ADRL    x9, lengths
        mov     x10, #5
        udiv    x11, x23, x10
        msub    x11, x11, x10, x23
        ldrh    w24, [x9, x11, lsl #1]
        bl      t_send
        mov     x10, #3
        udiv    x11, x23, x10
        msub    x11, x11, x10, x23
        cbnz    x11, 2f
        bl      t_recv
2:      add     x23, x23, #1
        cmp     x23, x26
        b.lo    1b
        ldp     x29, x30, [sp], #16
        ret

_start: ldr     x19, [sp]                       // argc
        ldr     x20, [sp, #16]                  // argv[1]
        ADRL    x9, m_log
        STG     x9, m_logp
        cmp     x19, #2
        b.lo    .Lusage
        ADRL    x21, modes
1:      ldr     x1, [x21]
        cbz     x1, .Lusage
        mov     x0, x20
        bl      k_streq
        cbnz    x0, 2f
        add     x21, x21, #32
        b       1b
2:      ldr     w9, [x21, #8]
        STG     x9, m_opts
        ldrh    w9, [x21, #12]
        STG     x9, m_txn
        ldrh    w9, [x21, #14]
        STG     x9, m_rxn
        ldr     w27, [x21, #16]
        STG     x27, m_flags
        mov     x9, #1
        STG     x9, g_nic_trace
        mov     x9, #1500
        STG     x9, g_nic_mtu
        tst     x27, #F_STALE
        b.eq    3f
        ldr     w9, =0x45230100                 // someone else's admin queue, 7 commands in
        STG     w9, m_pfn
        mov     x9, #7
        STG     x9, m_evt
3:      tst     x27, #F_STALE2
        b.eq    31f
        mov     x9, #7
        STG     x9, m_evt
31:     tst     x27, #F_NOMSIX
        b.eq    4f
        ADRL    x9, m_pcicfg
        strh    wzr, [x9, #6]
4:      tst     x27, #F_BIGMSIX
        b.eq    41f
        ADRL    x9, m_pcicfg
        mov     w10, #0x47FF                    // 2048 vectors
        strh    w10, [x9, #0x52]
41:     tst     x27, #F_FORCE
        b.eq    5f
        ADRL    x9, g_cfg
        ADRL    x10, s_force
        str     x10, [x9, #CFG_GVNIC]
5:      bl      gvnic_probe
        mov     x22, x0
        mov     w0, #REC_RESULT
        mov     w1, #1                          // 1: gvnic_probe
        mov     w2, w22
        bl      rec2
        cbnz    x22, .Lout
        ADRL    x9, m_pcicfg
        ldrh    w2, [x9, #0x52]
        mov     w0, #REC_RESULT
        mov     w1, #10                         // 10: MSI-X message control afterwards
        bl      rec2
        LDG     x2, g_nic_mtu
        mov     w0, #REC_RESULT
        mov     w1, #11                         // 11: MTU the stack is told
        bl      rec2
        ADRL    x9, gvnic_mac
        ldr     w2, [x9]
        mov     w0, #REC_RESULT
        mov     w1, #12                         // 12, 13: MAC
        bl      rec2
        ADRL    x9, gvnic_mac
        ldrh    w2, [x9, #4]
        mov     w0, #REC_RESULT
        mov     w1, #13
        bl      rec2
        LDG     x9, m_flags
        tst     x9, #F_RETRY
        b.eq    52f
51:     bl      gvnic_retry
        mov     x22, x0
        mov     w0, #REC_RESULT
        mov     w1, #30                         // 30: gvnic_retry
        mov     w2, w22
        bl      rec2
        cbz     x22, 51b
52:
        // DQO with room in the completion ring: the other completion types too
        LDG     x9, m_format
        cmp     x9, #3
        b.lo    6f
        LDG     x9, m_txn
        cmp     x9, #512
        b.lo    6f
        mov     x9, #1
        STG     x9, m_noise
6:
        // ---- 300 frames out, 100 in ----
        mov     x26, #300
        mov     w25, #2                         // 2: gvnic_tx
        bl      t_traffic

        // ---- frames the driver must drop, each followed by a good one ----
        mov     x23, #5000
        mov     x24, #1200
        mov     w2, #1
        bl      t_bad
        bl      t_recv
        mov     w2, #2
        bl      t_bad
        add     x23, x23, #1
        bl      t_recv
        mov     w2, #3
        bl      t_bad
        add     x23, x23, #1
        bl      t_recv
        mov     w2, #4
        bl      t_bad
        add     x23, x23, #1
        bl      t_recv
        mov     w2, #2
        bl      t_bad
        mov     w2, #1
        bl      t_bad
        mov     w2, #3
        bl      t_bad
        add     x23, x23, #1
        mov     x24, #60
        bl      t_recv

        // ---- completions held back: the buffers run out, the next frames are
        // refused; released (DQO: newest first), frames go again ----
        mov     x9, #1
        STG     x9, m_hold
        LDG     x26, m_txn
        lsr     x26, x26, #1
        mov     x9, #32
        cmp     x26, x9
        csel    x26, x26, x9, lo                // buffers the driver can have in flight
        add     x26, x26, #8
        mov     x23, #0
7:      mov     x24, #64
        mov     w25, #4                         // 4: gvnic_tx while completions are held
        bl      t_send
        add     x23, x23, #1
        cmp     x23, x26
        b.lo    7b
        STG     xzr, m_hold
        mov     x9, #1
        STG     x9, m_reverse
        bl      mock_tx_flush
        STG     xzr, m_reverse
        mov     x23, #7000
        mov     x24, #64
        mov     w25, #5                         // 5: gvnic_tx after they are released
        bl      t_send
        mov     x26, #40
        mov     w25, #6                         // 6: and from then on
        bl      t_traffic

        // ---- the host resets the device; the driver notices and starts again ----
        LDG     x9, m_flags
        tst     x9, #F_HOSTRESET
        b.eq    .Lout
        STG     wzr, m_pfn
        bl      mock_clear
        mov     w0, #REC_RESULT
        mov     w1, #20                         // 20: reset by the host
        mov     w2, #0
        bl      rec2
        mov     x23, #0
8:      ADRL    x0, m_rxbuf
        bl      gvnic_rx
        LDG     x9, m_rx_created
        cbnz    x9, 9f
        add     x23, x23, #1
        cmp     x23, #4000
        b.lo    8b
9:      LDG     x2, m_rx_created
        mov     w0, #REC_RESULT
        mov     w1, #21                         // 21: queues exist again
        bl      rec2
        mov     x26, #90
        mov     w25, #22                        // 22: gvnic_tx after the restart
        bl      t_traffic

.Lout:  mov     w0, #REC_STATS
        ADRL    x1, gvnic_stat
        mov     x2, #8 * NSTATS
        bl      rec
        ADRL    x1, m_log
        LDG     x2, m_logp
        sub     x2, x2, x1
10:     cbz     x2, 11f
        mov     x0, #1
        mov     x8, #SYS_write
        svc     #0
        cmp     x0, #0
        b.le    11f
        add     x1, x1, x0
        sub     x2, x2, x0
        b       10b
11:     mov     x0, #0
        mov     x8, #SYS_exit
        svc     #0
.Lusage:
        mov     x0, #2
        mov     x8, #SYS_exit
        svc     #0
        .ltorg

// make_frame: m_frame[i] = (x23 * 7 + i * 13) & 0xFF for i < x24
make_frame:
        ADRL    x9, m_frame
        mov     x10, #0
        mov     x11, #7
        mul     x11, x23, x11
        mov     x12, #13
1:      cmp     x10, x24
        b.hs    2f
        madd    x13, x10, x12, x11
        strb    w13, [x9, x10]
        add     x10, x10, #1
        b       1b
2:      ret

        .section .rodata
        .balign 8
// name, options offered (bit = option id), TX ring, RX ring, flags
.macro  MODE name, opts, txn, rxn, flags
        .pushsection .rodata.str
.Lmn\@: .asciz  "\name"
        .popsection
        .quad   .Lmn\@
        .long   \opts
        .short  \txn, \rxn
        .long   \flags
        .long   0, 0, 0
.endm
modes:  MODE    "gqi-qpl",   0x08, 1024, 1024, 0
        MODE    "none",      0x00, 256, 512, 0
        MODE    "gqi-rda",   0x04, 1024, 1024, F_EXTRAOPTS
        MODE    "dqo-rda",   0x10, 512, 1024, F_EXTRAOPTS
        MODE    "dqo-qpl",   0x80, 512, 512, 0
        MODE    "all",       0x9C, 1024, 1024, 0
        MODE    "small-gqi", 0x08, 64, 64, 0
        MODE    "small-dqo", 0x10, 32, 64, 0
        MODE    "fallback",  0x18, 512, 512, F_REFUSE_GQI
        MODE    "forced",    0x9C, 512, 512, F_FORCE
        MODE    "retry",     0x9C, 512, 512, F_RETRY
        MODE    "retry-one", 0x08, 256, 256, F_RETRY
        MODE    "reset-gqi", 0x08, 256, 256, F_HOSTRESET
        MODE    "reset-dqo", 0x10, 512, 256, F_HOSTRESET
        MODE    "stale",     0x08, 256, 256, F_STALE
        MODE    "stale2",    0x10, 512, 512, F_STALE2
        MODE    "noits",     0x10, 512, 512, F_NOITS
        MODE    "nomsix",    0x10, 512, 512, F_NOMSIX
        MODE    "bigmsix",   0x10, 512, 512, F_BIGMSIX
        MODE    "badopts",   0x08, 256, 256, F_BADOPTS
        MODE    "nodev",     0x08, 256, 256, F_NODEV
        MODE    "refused",   0x9C, 256, 256, F_REFUSE_ALL
        MODE    "badring",   0x08, 1000, 256, 0
        MODE    "baddb",     0x08, 256, 256, F_BADDB
        .quad   0
opt_of_format:  .byte 2, 3, 4, 7                // CONFIGURE queue_format 1..4 -> option id
        .balign 2
lengths:        .short 54, 60, 97, 1024, 1514
s_force:        .asciz "dqo-rda"

        .data
        .balign 8
m_pcicfg:                                       // configuration space of the function
        .short  0x1AE0, 0x0042, 0x0000, 0x0010  // ids, command, status: capability list
        .byte   0x01, 0x00, 0x00, 0x02          // revision 1, class 0x0200
        .skip   0x34 - 12
        .byte   0x40
        .skip   0x40 - 0x35
        .byte   0x09, 0x50, 0x08, 0x00          // a vendor capability first
        .skip   0x50 - 0x44
        .byte   0x11, 0x00                      // MSI-X, last in the list
        .short  0x4000 | (MSIX_VECTORS - 1)     // function mask set
        .long   MSIX_OFFSET | 4                 // table: BAR 4
        .long   0xC00 | 4                       // pending bits
        .skip   256 - 0x5C
m_madt: .ascii  "APIC"                          // header, one GICC-sized entry, one ITS
        .long   44 + 80 + 20
        .skip   36
        .byte   0x0B, 80
        .skip   78
        .byte   0x0F, 20, 0, 0
        .long   0
        .quad   0x10080000
        .long   0

        .bss
        .balign 16
g_nic_trace:    .quad 0
g_nic_mtu:      .quad 0
g_cfg:          .skip 8 * CFG_COUNT
m_logp:         .quad 0
m_heap:         .quad 0
m_clock:        .quad 0
m_flags:        .quad 0
m_opts:         .quad 0
m_txn:          .quad 0
m_rxn:          .quad 0
m_pfn:          .quad 0                         // as written (big-endian)
m_evt:          .quad 0                         // admin commands executed
m_configured:   .quad 0
m_format:       .quad 0                         // queue_format of CONFIGURE: 1 GQI-RDA, 2 GQI-QPL, 3 DQO-RDA, 4 DQO-QPL
m_counters:     .quad 0
m_ncnt:         .quad 0
m_nirq:         .quad 0
m_nqpl:         .quad 0
m_txqpl:        .quad 0
m_rxqpl:        .quad 0
m_tx_created:   .quad 0
m_rx_created:   .quad 0
m_txdesc:       .quad 0
m_txcmpl:       .quad 0
m_tx_head:      .quad 0                         // TX descriptors taken
m_txc:          .quad 0                         // DQO TX completions written
m_ntxpend:      .quad 0
m_nproper:      .quad 0
m_hold:         .quad 0                         // TX completions held back
m_reverse:      .quad 0
m_noise:        .quad 0
m_rxdesc:       .quad 0
m_rxcmpl:       .quad 0
m_rx_head:      .quad 0                         // GQI: slots used
m_rx_avail:     .quad 0                         // GQI: slots offered
m_seq:          .quad 0
m_rxc:          .quad 0                         // DQO RX completions written
m_rx_pidx:      .quad 0                         // DQO: next descriptor to look at
m_nposted:      .quad 0
m_inj:          .quad 0
m_nstage:       .quad 0                         // DQO RX completions not yet written out
m_armed0:       .quad 0                         // TX, RX interrupt re-armed since it was last asserted
m_armed1:       .quad 0
m_late:         .quad 0                         // tag of a packet the model did not complete
m_stage:        .skip 32 * STAGE_MAX
m_txpend:       .skip 2 * 256
m_posted:       .skip 16 * POSTED_MAX           // tag, address
m_qpl:          .skip 2 * QPL_ENTRY
m_frame:        .skip 2048
m_rxbuf:        .skip 2048
m_junk:         .skip 2048
        .balign 4096
m_bar0:         .skip BAR_SIZE
m_bar2:         .skip BAR_SIZE
m_bar4:         .skip BAR_SIZE
m_heap_mem:     .skip HEAP_SIZE
m_log:          .skip LOG_SIZE
