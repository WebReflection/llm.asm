// ============================================================================
// gvnic.s -- Google Virtual NIC (gVNIC, PCI 1ae0:0042; Google Cloud), polled,
// one TX and one RX queue, no interrupts taken, no offloads, one buffer per
// frame.
//
// References (nothing here is taken from a run on Google hardware yet):
//   [reg]   Linux drivers/net/ethernet/google/gve/gve_register.h: registers
//   [adm]   Linux gve_adminq.h, gve_adminq.c: admin commands, device
//           descriptor and its option list, queue creation
//   [gqi]   Linux gve_desc.h: GQI descriptors
//   [dqo]   Linux gve_desc_dqo.h, gve_dqo.h, gve_rx_dqo.c: DQO descriptors,
//           interrupt doorbell values, RX doorbell rule
//   [ipxe]  iPXE src/drivers/net/gve.c and gve.h: bring-up order and reset
//           handling of a polled driver, and what its author found by
//           experiment on Google Cloud (quoted where it is relied on)
//   [doc]   Linux Documentation/networking/device_drivers/ethernet/google/gve.rst
//
// The device has two unrelated queue formats and two ways of naming buffers:
//   GQI  in-order queues, big-endian descriptors; TX completions are one
//        32-bit event counter, RX completions carry a sequence number 1..7
//   DQO  out-of-order queues, little-endian descriptors; a completion ring
//        with a generation bit for each direction, buffers named by a tag
//   QPL  buffers live in pages registered beforehand ("queue page list")
//   RDA  descriptors carry memory addresses
// The device descriptor lists which combinations it offers ([adm] option ids
// 2 GQI-RDA, 3 GQI-QPL, 4 DQO-RDA, 7 DQO-QPL; no option at all means the
// original GQI-QPL). No source read says which of them an Arm machine type
// offers; [ipxe] reports machine types that offer DQO-RDA only. All four are
// here. Order of preference, as [ipxe]: GQI-QPL, GQI-RDA, DQO-QPL, DQO-RDA.
// The GQI formats come first because a polled driver gets their completions
// without any interrupt machinery. A format that fails to start is followed
// by the next one offered (after a device reset), and so is one that starts
// but brings nothing back from the network (gvnic_retry, called by net.s when
// DHCP gets no answer). LLM.CFG gvnic= names one format and skips the choice.
//
// Buffers are a fixed set in every format (TX_FILL and RX_FILL of BUF_SIZE
// bytes, frames copied in and out), so the four formats differ only in the
// descriptors.
//
// DQO and interrupts ([ipxe] commits d2e1e591, 4f44f624): in DQO the device
// holds completions back until 128 bytes of them are waiting or the queue's
// interrupt is asserted, which delays single packets by many seconds.
// The answer there, repeated here: enable MSI-X with vectors that go nowhere,
// and re-arm both queue interrupts on every poll. The vectors point at the
// ITS translation register when the MADT has an ITS (nothing is enabled in
// it, so the message is dropped), else at a spare page.
//
// Reset by the host ([ipxe] gve_watchdog): the device can be reset under the
// driver at any time (live migration). Once a second the admin queue
// register is read; if it has gone back to zero the queues are built again.
//
// All device access goes through gv_rd32 / gv_wr32 / gv_wr16 (gvnic_mmio.s),
// which the off-hardware test replaces with a device model.
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        // [reg] BAR 0, big-endian
        .equ    R_DEVSTAT,      0x00
        .equ    R_DRVSTAT,      0x04
        .equ    R_MAX_TXQ,      0x08
        .equ    R_MAX_RXQ,      0x0C
        .equ    R_ADMIN_PFN,    0x10
        .equ    R_ADMIN_DB,     0x14
        .equ    R_ADMIN_EVT,    0x18
        .equ    R_ADMIN_HI,     0x20
        .equ    R_ADMIN_LO,     0x24
        .equ    R_ADMIN_LEN,    0x28            // 16 bits
        .equ    DRVSTAT_RUN,    1
        // [adm] opcodes (big-endian 32-bit word at offset 0 of a command)
        .equ    OP_DESCRIBE,    1
        .equ    OP_CONFIGURE,   2
        .equ    OP_REGISTER,    3
        .equ    OP_CREATE_TX,   5
        .equ    OP_CREATE_RX,   6
        .equ    ADMIN_OK,       1
        .equ    OPT_GQI_RDA,    2
        .equ    OPT_GQI_QPL,    3
        .equ    OPT_DQO_RDA,    4
        .equ    OPT_DQO_QPL,    7
        .equ    OPT_FORMATS,    (1 << OPT_GQI_RDA) | (1 << OPT_GQI_QPL) | (1 << OPT_DQO_RDA) | (1 << OPT_DQO_QPL)
        // operating mode, as [ipxe]: queue_format of CONFIGURE is mode + 1
        .equ    MODE_QPL,       1
        .equ    MODE_DQO,       2
        .equ    RAW_QPL_ID,     0xFFFFFFFF      // [adm] GVE_RAW_ADDRESSING_QPL_ID
        .equ    TX_QPL_ID,      0x18AE5458      // any id; these are the ones of [ipxe]
        .equ    RX_QPL_ID,      0x18AE5258
        .equ    TX_NTFY,        0               // notification block (and MSI-X vector) of each queue
        .equ    RX_NTFY,        1
        .equ    GQI_IRQ_MASK,   0x40000000      // [gqi] GVE_IRQ_MASK, big-endian doorbell
        .equ    DQO_IRQ_REARM,  0x19            // [dqo] GVE_ITR_ENABLE_BIT_DQO | GVE_ITR_NO_UPDATE_DQO
        .equ    GQI_RX_PAD,     2               // [gqi] GVE_RX_PAD
        // sizes
        .equ    BUF_SIZE,       2048            // [ipxe]: the size the first devices assume
        .equ    TX_FILL,        32              // buffers in flight at most (each a power of two, at most 64)
        .equ    RX_FILL,        64              // [ipxe]: fewer than 64 loses packets on some machine types
        .equ    MIN_RING,       16
        .equ    ADMIN_SLOTS,    64              // one page of 64-byte commands
        .equ    ADMIN_WAIT_NS,  2000000000
        .equ    RESET_WAIT_NS,  1000000000
        .equ    TX_WAIT_NS,     2000000         // how long gvnic_tx waits for a free buffer
        .equ    REARM_NS,       50000           // DQO: interrupts re-armed at most this often
        .equ    WATCH_NS,       1000000000
        .equ    MAX_RETRIES,    5

        // driver state (g_gv)
        .equ    G_CFG,          0               // register BAR
        .equ    G_DB,           8               // doorbell BAR and its size (0: not known)
        .equ    G_DBSIZE,       16
        .equ    G_ADMIN,        24
        .equ    G_APROD,        32              // commands issued
        .equ    G_SCRATCH,      40              // device descriptor / page list
        .equ    G_EVENTS,       48              // event counters, G_NEVENTS of them
        .equ    G_NEVENTS,      56
        .equ    G_IRQS,         64              // notification blocks, 64 bytes each
        .equ    G_IRQDB,        72              // their two doorbell addresses
        .equ    G_OPTS,         88              // option ids offered, one bit each
        .equ    G_MODE,         96
        .equ    G_UP,           104
        .equ    G_WD_AT,        112             // next reset check (ns)
        .equ    G_RETRIES,      120
        .equ    G_REARM_AT,     128
        .equ    G_TX_N,         136             // ring entries (power of two)
        .equ    G_TX_DESC,      144
        .equ    G_TX_CMPL,      152             // DQO completion ring
        .equ    G_TX_RES,       160             // queue resources: the device's choice of doorbell and counter
        .equ    G_TX_DBA,       168             // doorbell address
        .equ    G_TX_EVT,       176             // GQI: event counter address
        .equ    G_TX_BUFS,      184
        .equ    G_TX_PROD,      192
        .equ    G_TX_CONS,      200             // frames the device is done with
        .equ    G_TX_DONE,      208             // DQO: completions read
        .equ    G_TX_FILL,      216
        .equ    G_TX_BUSY,      224             // DQO: one bit per buffer the device holds
        .equ    G_RX_N,         232
        .equ    G_RX_DESC,      240             // buffers offered (GQI: data ring, DQO: buffer ring)
        .equ    G_RX_CMPL,      248             // written by the device (GQI: descriptor ring)
        .equ    G_RX_RES,       256
        .equ    G_RX_DBA,       264
        .equ    G_RX_BUFS,      272
        .equ    G_RX_PROD,      280
        .equ    G_RX_CONS,      288             // buffers returned
        .equ    G_RX_DONE,      296             // completions read
        .equ    G_RX_FILL,      304
        .equ    G_RX_BUSY,      312
        .equ    G_RX_SEQ,       320             // GQI: sequence number expected next
        .equ    G_RX_SKIP,      328             // rest of a frame spread over several buffers: dropped
        .equ    G_RX_DBV,       336             // DQO: last value written to the RX doorbell
        .equ    G_FORCE,        344             // gvnic= : mode + 1, or 0
        .equ    G_TX_QBASE,     352             // what a descriptor adds to buffer number * BUF_SIZE
        .equ    G_RX_QBASE,     360
        .equ    G_TX_TAGS,      368             // free buffer numbers, 64 bytes each
        .equ    G_RX_TAGS,      432
        .equ    G_RUNG,         496             // place of the running format in gv_order
        .equ    G_TX_MISS,      504             // DQO: buffers whose packet took the device's slow path
        .equ    G_TX_GEN,       512             // DQO: use count of each TX buffer (16 bits each), part of its tag
        .equ    G_TX_AT,        640             // when each TX buffer was last handed over (ns)
        .equ    G_SIZE,         1152
        // counters (gvnic_stat, 8 bytes each; never reset)
        .equ    ST_RX,          0               // frames handed to the stack
        .equ    ST_RX_ERROR,    1               // receive completions dropped: marked as an error
        .equ    ST_RX_MULTI,    2               //   part of a frame in several buffers
        .equ    ST_RX_LENGTH,   3               //   a length no buffer has
        .equ    ST_RX_UNKNOWN,  4               //   naming no buffer the device holds
        .equ    ST_TX,          5               // frames queued
        .equ    ST_TX_REFUSED,  6               // frames refused (no free buffer, card down)
        .equ    ST_TX_STALE,    7               // DQO TX completions for a buffer not in that use
        .equ    ST_TX_MISS,     8               // DQO miss completions
        .equ    ST_TX_REINJECT, 9               // buffers taken back 1 s after a miss with no end
        .equ    ST_TX_LOST,     10              // buffers taken back after 5 s without a completion
        .equ    ST_REARM,       11              // DQO interrupt re-arms
        .equ    ST_RESTART,     12              // restarts after a reset by the host
        .equ    ST_TX_OTHER,    13              // DQO TX completions of other types
        .equ    ST_COUNT,       14
        .equ    TX_REINJECT_NS, 1000000000      // [dqo] GVE_REINJECT_COMPL_TIMEOUT
        .equ    TX_LOST_NS,     5000000000

        .text
        .global gvnic_probe, gvnic_start, gvnic_tx, gvnic_rx, gvnic_retry, gvnic_json, gvnic_mac, g_gv
        .global gvnic_stat

// STAT n: count one. Clobbers x6, x7.
.macro  STAT n
        adrp    x7, gvnic_stat
        add     x7, x7, :lo12:gvnic_stat
        ldr     x6, [x7, #8 * \n]
        add     x6, x6, #1
        str     x6, [x7, #8 * \n]
.endm

// TRACE "text", reg: when trace=1, print "gvnic: text <hex>"
.macro  TRACE text, reg
        .pushsection .rodata
.Ltr\@: .asciz  "\text"
        .popsection
        mov     x1, \reg
        ADRL    x0, .Ltr\@
        bl      gv_trace
.endm
// SAY "text", reg: always printed
.macro  SAY text, reg
        .pushsection .rodata
.Lsy\@: .asciz  "\text"
        .popsection
        mov     x1, \reg
        ADRL    x0, .Lsy\@
        bl      gv_say
.endm

gv_trace:
        LDG     x9, g_nic_trace
        cbz     x9, 1f
        b       gv_say
1:      ret
// gv_say(x0 = text, x1 = value): "gvnic: text 0x..."
gv_say: stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, x1
        ADRL    x0, s_gvnic
        bl      kputs
        mov     x0, x19
        bl      kputs
        ADRL    x0, s_sp
        bl      kputs
        mov     x0, x20
        bl      kputx
        ADRL    x0, s_nl
        bl      kputs
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// gv_dump(x0 = label, x1 = 64 bytes): "gvnic: label" and the bytes in hex,
// 32 per line, in memory order
gv_dump:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        str     x22, [sp, #32]
        mov     x20, x0
        mov     x21, x1
        ADRL    x0, s_gvnic
        bl      kputs
        mov     x0, x20
        bl      kputs
        mov     x22, #0
1:      tst     x22, #31
        b.ne    2f
        ADRL    x0, s_nl_indent
        bl      kputs
2:      ldrb    w20, [x21, x22]
        lsr     w0, w20, #4
        bl      3f
        and     w0, w20, #15
        bl      3f
        add     x22, x22, #1
        cmp     x22, #64
        b.lo    1b
        ADRL    x0, s_nl
        bl      kputs
        ldp     x20, x21, [sp, #16]
        ldr     x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
3:      cmp     w0, #10
        add     w9, w0, #'0'
        add     w0, w0, #'a' - 10
        csel    w0, w9, w0, lo
        b       kputc

// ----------------------------------------------------------------------------
// Registers. x19 = g_gv in everything below that is not a NIC entry.
// gv_crd(w0 = register) -> w0;  gv_cwr(w0 = register, w1 = value)
// ----------------------------------------------------------------------------
gv_crd: stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ldr     x9, [x19, #G_CFG]
        add     x0, x9, w0, uxtw
        bl      gv_rd32
        rev     w0, w0
        ldp     x29, x30, [sp], #16
        ret
gv_cwr: stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ldr     x9, [x19, #G_CFG]
        add     x0, x9, w0, uxtw
        rev     w1, w1
        bl      gv_wr32
        ldp     x29, x30, [sp], #16
        ret

// gv_reset() -> 0, or 1 if the device did not finish in RESET_WAIT_NS.
// [ipxe] gve_reset: writing 0 to the admin queue page register resets the
// device; it reads 0 when that is done. A device that already reads 0 is
// left alone ("triggering a reset on an already-reset device seems to cause
// a delayed reset to be scheduled").
gv_reset:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x20, [sp, #16]
        mov     w0, #R_ADMIN_PFN
        bl      gv_crd
        cbz     w0, 8f
        mov     w0, #R_ADMIN_PFN
        mov     w1, #0
        bl      gv_cwr
        bl      plat_clock_ns
        ldr     x20, =RESET_WAIT_NS
        add     x20, x0, x20
1:      mov     w0, #R_ADMIN_PFN
        bl      gv_crd
        cbz     w0, 8f
        bl      plat_clock_ns
        cmp     x0, x20
        b.lo    1b
        mov     x0, #1
        b       9f
8:      mov     x0, #0
9:      ldr     x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// gv_admin_enable(): hand the (emptied) admin queue page to the device, in
// the register order of [ipxe] gve_admin_enable. [adm]: a revision 0 device
// reads only the page register, later ones the base and length registers.
gv_admin_enable:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x20, [sp, #16]
        str     xzr, [x19, #G_APROD]
        ldr     x20, [x19, #G_ADMIN]
        mov     x0, x20
        mov     w1, #0
        mov     x2, #4096
        bl      k_memset
        mov     w0, #R_ADMIN_PFN
        lsr     x1, x20, #12
        bl      gv_cwr
        mov     w0, #R_ADMIN_LO
        mov     w1, w20
        bl      gv_cwr
        mov     w0, #R_ADMIN_HI
        lsr     x1, x20, #32
        bl      gv_cwr
        ldr     x0, [x19, #G_CFG]
        add     x0, x0, #R_ADMIN_LEN
        mov     w1, #0x0010                     // 4096, big-endian
        bl      gv_wr16
        mov     w0, #R_DRVSTAT
        mov     w1, #DRVSTAT_RUN
        bl      gv_cwr
        ldr     x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ----------------------------------------------------------------------------
// Admin queue ([adm] union gve_adminq_command, [doc] "Admin Queue"): one page
// of 64-byte commands, all fields big-endian: u32 opcode, u32 status, then
// the command. The driver counts commands in the doorbell register; the
// device counts executed ones in the event counter register and writes each
// status in place.
//
// gv_cmd_new() -> x0 = the next slot, zeroed. Clobbers x9.
// ----------------------------------------------------------------------------
gv_cmd_new:
        ldr     x9, [x19, #G_APROD]
        and     x9, x9, #ADMIN_SLOTS - 1
        ldr     x0, [x19, #G_ADMIN]
        add     x0, x0, x9, lsl #6
        stp     xzr, xzr, [x0]
        stp     xzr, xzr, [x0, #16]
        stp     xzr, xzr, [x0, #32]
        stp     xzr, xzr, [x0, #48]
        ret

// gv_cmd_run(x0 = command) -> 0, or 1 (reason printed)
        .type gv_cmd_run, %function
gv_cmd_run:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        str     x22, [sp, #32]
        mov     x20, x0
        LDG     x9, g_nic_trace
        cbz     x9, 0f
        ADRL    x0, s_d_cmd
        mov     x1, x20
        bl      gv_dump
0:      ldr     x1, [x19, #G_APROD]
        add     x1, x1, #1
        str     x1, [x19, #G_APROD]
        dmb     ish
        mov     w0, #R_ADMIN_DB
        bl      gv_cwr
        bl      plat_clock_ns
        ldr     x22, =ADMIN_WAIT_NS
        add     x22, x0, x22
1:      mov     w0, #R_ADMIN_EVT
        bl      gv_crd
        ldr     w9, [x19, #G_APROD]
        cmp     w0, w9
        b.eq    2f
        mov     w0, #R_ADMIN_PFN                // a reset takes the queue away
        bl      gv_crd
        cbnz    w0, 11f
        SAY     "admin command lost: the device was reset; command", x20
        b       8f
11:     bl      plat_clock_ns
        cmp     x0, x22
        b.lo    1b
        mov     w0, #R_DEVSTAT
        bl      gv_crd
        mov     x1, x0
        ADRL    x0, s_admin_to
        bl      gv_say
        b       7f
2:      dmb     ish
        ldr     w21, [x20, #4]
        rev     w21, w21
        LDG     x9, g_nic_trace
        cbz     x9, 3f
        ADRL    x0, s_d_rsp
        mov     x1, x20
        bl      gv_dump
3:      cmp     w21, #ADMIN_OK
        b.ne    4f
        mov     x0, #0
        b       9f
4:      ADRL    x0, s_admin_bad                 // [adm] gve_adminq_statuses: 0xFFFFFFF0 aborted,
        mov     x1, x21                         // F1 exists, F2 cancelled, F3 data loss, F4 deadline,
        bl      gv_say                          // F5 failed precondition, F6 internal, F7 invalid
        LDG     x9, g_nic_trace                 // argument, F8 not found, F9 out of range, FA
        cbnz    x9, 8f                          // permission, FB unauthenticated, FC resources,
7:      ADRL    x0, s_d_cmd                     // FD unavailable, FE unimplemented, FF unknown
        mov     x1, x20
        bl      gv_dump
8:      mov     x0, #1
9:      ldp     x20, x21, [sp, #16]
        ldr     x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
        .size gv_cmd_run, . - gv_cmd_run
        .ltorg

// ----------------------------------------------------------------------------
// gv_describe() -> 0 / 1. [adm] DESCRIBE_DEVICE: u64 descriptor address,
// u32 version (1), u32 available length. The descriptor
// (gve_device_descriptor, 40 bytes): u64 max_registered_pages, u16 reserved,
// u16 tx_queue_entries +10, u16 rx_queue_entries +12, u16 default_num_queues,
// u16 mtu +16, u16 counters +18, u16 tx_pages_per_qpl, u16 rx_pages_per_qpl,
// u8 mac[6] +24, u16 num_device_options +30, u16 total_length +32, then the
// options: u16 id, u16 length, u32 required features, length bytes.
// ----------------------------------------------------------------------------
        .type gv_describe, %function
gv_describe:
        ENTER
        ldr     x21, [x19, #G_SCRATCH]
        mov     x0, x21
        mov     w1, #0
        mov     x2, #4096
        bl      k_memset
        bl      gv_cmd_new
        mov     w9, #OP_DESCRIBE << 24
        str     w9, [x0]
        rev     x9, x21
        str     x9, [x0, #8]
        mov     w9, #1 << 24
        str     w9, [x0, #16]
        mov     w9, #0x10 << 16                 // 4096
        str     w9, [x0, #20]
        bl      gv_cmd_run
        cbnz    x0, .Ld_fail
        ldr     x1, [x21]
        rev     x1, x1
        TRACE   "pages that may be registered", x1
        ldrh    w22, [x21, #10]
        rev16   w22, w22
        ldrh    w23, [x21, #12]
        rev16   w23, w23
        TRACE   "TX ring entries", x22
        TRACE   "RX ring entries", x23
        ldr     w1, [x21, #20]
        TRACE   "pages per queue page list, TX / RX (big-endian)", x1
        // each ring: a power of two of at least MIN_RING entries
        sub     w9, w22, #1
        tst     w22, w9
        ccmp    w22, #MIN_RING, #0, eq
        b.lo    .Ld_ring
        sub     w9, w23, #1
        tst     w23, w9
        ccmp    w23, #MIN_RING, #0, eq
        b.lo    .Ld_ring
        str     x22, [x19, #G_TX_N]
        str     x23, [x19, #G_RX_N]
        mov     w9, #TX_FILL                    // half a ring at most: a full DQO ring looks empty
        cmp     w9, w22, lsr #1
        lsr     w10, w22, #1
        csel    w9, w9, w10, lo
        str     x9, [x19, #G_TX_FILL]
        mov     w9, #RX_FILL
        cmp     w9, w23, lsr #1
        lsr     w10, w23, #1
        csel    w9, w9, w10, lo
        str     x9, [x19, #G_RX_FILL]
        ldrh    w24, [x21, #18]
        rev16   w24, w24
        TRACE   "event counters", x24
        cbnz    w24, 1f
        SAY     "FAILED: the device has no event counters", xzr
        b       .Ld_fail
1:      str     x24, [x19, #G_NEVENTS]
        ldrh    w25, [x21, #16]
        rev16   w25, w25
        TRACE   "MTU", x25
        cmp     w25, #576                       // the stack's frames fit 1500; less is taken over
        b.lo    2f
        mov     w9, #1500
        cmp     w25, w9
        csel    w25, w25, w9, lo
        STG     x25, g_nic_mtu
2:      ADRL    x9, gvnic_mac
        ldr     w10, [x21, #24]
        ldrh    w11, [x21, #28]
        str     w10, [x9]
        strh    w11, [x9, #4]
        // ---- options ----
        ldrh    w23, [x21, #30]
        rev16   w23, w23                        // how many
        ldrh    w24, [x21, #32]
        rev16   w24, w24                        // total length
        mov     w9, #4096
        cmp     w24, w9
        csel    w24, w24, w9, lo
        mov     x22, #40                        // offset of the next option
        mov     x25, #0                         // ids seen
3:      cbz     w23, 5f
        add     x9, x22, #8
        cmp     x9, x24
        b.hi    4f
        add     x10, x21, x22
        ldrh    w26, [x10]
        rev16   w26, w26                        // id
        ldrh    w27, [x10, #2]
        rev16   w27, w27                        // length
        add     x9, x9, x27
        cmp     x9, x24
        b.hi    4f
        mov     x22, x9
        TRACE   "option id", x26
        cmp     w26, #64
        b.hs    31f
        mov     x9, #1
        lsl     x9, x9, x26
        orr     x25, x25, x9
31:     sub     w23, w23, #1
        b       3b
4:      SAY     "option list runs past the descriptor; options read so far", x25
5:      str     x25, [x19, #G_OPTS]
        mov     x0, #0
        b       9f
.Ld_ring:
        orr     x1, x23, x22, lsl #32
        SAY     "FAILED: ring sizes are not powers of two of 16 or more: TX / RX", x1
.Ld_fail:
        mov     x0, #1
9:      LEAVE
        .size gv_describe, . - gv_describe

// gv_alloc() -> 0 / 1: everything sized by the descriptor, for either format
        .type gv_alloc, %function
gv_alloc:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        ldr     x0, [x19, #G_NEVENTS]
        lsl     x0, x0, #2
        bl      plat_alloc
        cbz     x0, 8f
        str     x0, [x19, #G_EVENTS]
        mov     x0, #4096
        bl      plat_alloc
        cbz     x0, 8f
        str     x0, [x19, #G_IRQS]
        mov     x0, #4096
        bl      plat_alloc
        cbz     x0, 8f
        str     x0, [x19, #G_TX_RES]
        mov     x0, #4096
        bl      plat_alloc
        cbz     x0, 8f
        str     x0, [x19, #G_RX_RES]
        ldr     x20, [x19, #G_TX_N]
        lsl     x0, x20, #4                     // 16-byte descriptors in both formats
        bl      plat_alloc
        cbz     x0, 8f
        str     x0, [x19, #G_TX_DESC]
        lsl     x0, x20, #3                     // DQO: 8-byte completions
        bl      plat_alloc
        cbz     x0, 8f
        str     x0, [x19, #G_TX_CMPL]
        ldr     x20, [x19, #G_RX_N]
        lsl     x0, x20, #5                     // GQI: 8-byte slots, DQO: 32-byte descriptors
        bl      plat_alloc
        cbz     x0, 8f
        str     x0, [x19, #G_RX_DESC]
        lsl     x0, x20, #6                     // GQI: 64-byte descriptors, DQO: 32-byte completions
        bl      plat_alloc
        cbz     x0, 8f
        str     x0, [x19, #G_RX_CMPL]
        mov     x0, #TX_FILL * BUF_SIZE
        bl      plat_alloc
        cbz     x0, 8f
        str     x0, [x19, #G_TX_BUFS]
        mov     x0, #RX_FILL * BUF_SIZE
        bl      plat_alloc
        cbz     x0, 8f
        str     x0, [x19, #G_RX_BUFS]
        mov     x0, #0
        b       9f
8:      SAY     "FAILED: out of memory", xzr
        mov     x0, #1
9:      ldp     x20, x21, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size gv_alloc, . - gv_alloc

// gv_dbaddr(w0 = doorbell index as the device wrote it, big-endian)
//   -> x0 = its address in the doorbell BAR, or 0 if it lies outside
gv_dbaddr:
        rev     w0, w0
        lsl     x0, x0, #2
        ldr     x9, [x19, #G_DBSIZE]
        cbz     x9, 1f
        add     x10, x0, #4
        cmp     x10, x9
        b.hi    2f
1:      ldr     x9, [x19, #G_DB]
        add     x0, x9, x0
        ret
2:      mov     x0, #0
        ret

// gv_register(w0 = page list id, x1 = first page, x2 = bytes) -> 0 / 1
// [adm] REGISTER_PAGE_LIST: u32 id, u32 pages, u64 address of the list of
// (big-endian) page addresses, u64 page size.
gv_register:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        str     x22, [sp, #32]
        mov     w20, w0
        lsr     x21, x2, #12                    // pages
        ldr     x22, [x19, #G_SCRATCH]
        mov     x9, #0
1:      rev     x10, x1
        str     x10, [x22, x9, lsl #3]
        add     x1, x1, #4096
        add     x9, x9, #1
        cmp     x9, x21
        b.lo    1b
        bl      gv_cmd_new
        mov     w9, #OP_REGISTER << 24
        str     w9, [x0]
        rev     w9, w20
        str     w9, [x0, #8]
        rev     w9, w21
        str     w9, [x0, #12]
        rev     x9, x22
        str     x9, [x0, #16]
        mov     x9, #4096
        rev     x9, x9
        str     x9, [x0, #24]
        bl      gv_cmd_run
        ldp     x20, x21, [sp, #16]
        ldr     x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// ----------------------------------------------------------------------------
// gv_up() -> 0 / 1: from an enabled admin queue to queues that carry frames,
// in the format G_MODE. Order of [ipxe] gve_start: configure, register the
// page lists, create TX, create RX.
// ----------------------------------------------------------------------------
        .type gv_up, %function
gv_up:  ENTER
        ldr     x20, [x19, #G_MODE]
        // ---- ring state back to the start ----
        str     xzr, [x19, #G_UP]
        add     x0, x19, #G_TX_PROD
        stp     xzr, xzr, [x0]                  // TX: prod, cons
        str     xzr, [x19, #G_TX_DONE]
        str     xzr, [x19, #G_TX_BUSY]
        str     xzr, [x19, #G_TX_MISS]
        add     x0, x19, #G_RX_PROD
        stp     xzr, xzr, [x0]
        str     xzr, [x19, #G_RX_DONE]
        str     xzr, [x19, #G_RX_BUSY]
        str     xzr, [x19, #G_RX_SKIP]
        str     xzr, [x19, #G_RX_DBV]
        mov     x9, #1                          // [gqi] gve_next_seqno: 1..7, never 0
        str     x9, [x19, #G_RX_SEQ]
        add     x9, x19, #G_TX_TAGS
        add     x10, x19, #G_RX_TAGS
        mov     x11, #0
1:      strb    w11, [x9, x11]
        strb    w11, [x10, x11]
        add     x11, x11, #1
        cmp     x11, #64
        b.lo    1b
        ldr     x21, [x19, #G_TX_N]
        ldr     x22, [x19, #G_RX_N]
        ldr     x0, [x19, #G_TX_DESC]
        mov     w1, #0
        lsl     x2, x21, #4
        bl      k_memset
        ldr     x0, [x19, #G_TX_CMPL]
        mov     w1, #0
        lsl     x2, x21, #3
        bl      k_memset
        ldr     x0, [x19, #G_RX_DESC]
        mov     w1, #0
        lsl     x2, x22, #5
        bl      k_memset
        ldr     x0, [x19, #G_RX_CMPL]
        mov     w1, #0
        lsl     x2, x22, #6
        bl      k_memset
        ldr     x0, [x19, #G_TX_RES]
        mov     w1, #0
        mov     x2, #64
        bl      k_memset
        ldr     x0, [x19, #G_RX_RES]
        mov     w1, #0
        mov     x2, #64
        bl      k_memset
        ldr     x0, [x19, #G_EVENTS]
        mov     w1, #0
        ldr     x2, [x19, #G_NEVENTS]
        lsl     x2, x2, #2
        bl      k_memset
        ldr     x0, [x19, #G_IRQS]
        mov     w1, #0
        mov     x2, #128
        bl      k_memset
        // GQI-QPL names a buffer by its offset in the page list, the other
        // three by its address ([ipxe] f5ca1de7: DQO-QPL too)
        mov     x9, #0
        mov     x10, #0
        cmp     x20, #MODE_QPL
        b.eq    2f
        ldr     x9, [x19, #G_TX_BUFS]
        ldr     x10, [x19, #G_RX_BUFS]
2:      str     x9, [x19, #G_TX_QBASE]
        str     x10, [x19, #G_RX_QBASE]
        tbnz    x20, #1, 4f
        // GQI: slot i of the data ring always holds buffer i mod fill; the
        // ring is written once ([ipxe] gve_create_queue)
        ldr     x9, [x19, #G_RX_DESC]
        ldr     x11, [x19, #G_RX_FILL]
        sub     x11, x11, #1
        mov     x12, #0
3:      and     x13, x12, x11
        add     x13, x10, x13, lsl #11
        rev     x13, x13
        str     x13, [x9, x12, lsl #3]
        add     x12, x12, #1
        cmp     x12, x22
        b.lo    3b
4:
        // ---- [adm] CONFIGURE_DEVICE_RESOURCES: u64 counter array, u64
        // notification blocks, u32 counters, u32 blocks, u32 block stride,
        // u32 first MSI-X vector of the blocks, u8 queue format ----
        bl      gv_cmd_new
        mov     w9, #OP_CONFIGURE << 24
        str     w9, [x0]
        ldr     x9, [x19, #G_EVENTS]
        rev     x9, x9
        str     x9, [x0, #8]
        ldr     x9, [x19, #G_IRQS]
        rev     x9, x9
        str     x9, [x0, #16]
        ldr     w9, [x19, #G_NEVENTS]
        rev     w9, w9
        str     w9, [x0, #24]
        mov     w9, #2 << 24
        str     w9, [x0, #28]
        mov     w9, #64 << 24
        str     w9, [x0, #32]
        add     w9, w20, #1
        strb    w9, [x0, #40]
        bl      gv_cmd_run
        cbnz    x0, .Lu_fail
        // each block's doorbell: GQI masks the interrupt for good; DQO
        // leaves it for the re-arm
        mov     x23, #0
5:      ldr     x9, [x19, #G_IRQS]
        lsl     x10, x23, #6
        ldr     w0, [x9, x10]
        bl      gv_dbaddr
        cbz     x0, .Lu_db
        add     x9, x19, #G_IRQDB
        str     x0, [x9, x23, lsl #3]
        TRACE   "notification block doorbell", x0
        add     x9, x19, #G_IRQDB
        ldr     x0, [x9, x23, lsl #3]
        mov     w1, #0
        tbnz    x20, #1, 6f
        mov     w1, #0x40                       // GQI_IRQ_MASK, big-endian
6:      bl      gv_wr32
        add     x23, x23, #1
        cmp     x23, #2
        b.lo    5b
        // ---- page lists ----
        tbz     x20, #0, 7f
        mov     w0, #TX_QPL_ID & 0xFFFF
        movk    w0, #TX_QPL_ID >> 16, lsl #16
        ldr     x1, [x19, #G_TX_BUFS]
        ldr     x2, [x19, #G_TX_FILL]
        lsl     x2, x2, #11
        bl      gv_register
        cbnz    x0, .Lu_fail
        mov     w0, #RX_QPL_ID & 0xFFFF
        movk    w0, #RX_QPL_ID >> 16, lsl #16
        ldr     x1, [x19, #G_RX_BUFS]
        ldr     x2, [x19, #G_RX_FILL]
        lsl     x2, x2, #11
        bl      gv_register
        cbnz    x0, .Lu_fail
7:
        // ---- [adm] CREATE_TX_QUEUE: u32 queue id, u32 reserved, u64 queue
        // resources, u64 descriptor ring, u32 page list id, u32 notification
        // block, u64 completion ring, u16 ring entries, u16 completion ring
        // entries (the last two and the completion ring: DQO only) ----
        bl      gv_cmd_new
        mov     w9, #OP_CREATE_TX << 24
        str     w9, [x0]
        ldr     x9, [x19, #G_TX_RES]
        rev     x9, x9
        str     x9, [x0, #16]
        ldr     x9, [x19, #G_TX_DESC]
        rev     x9, x9
        str     x9, [x0, #24]
        mov     w9, #RAW_QPL_ID
        tbz     x20, #0, 71f
        mov     w9, #TX_QPL_ID & 0xFFFF
        movk    w9, #TX_QPL_ID >> 16, lsl #16
        rev     w9, w9
71:     str     w9, [x0, #32]
        mov     w9, #TX_NTFY << 24
        str     w9, [x0, #36]
        rev16   w10, w21
        strh    w10, [x0, #48]
        tbz     x20, #1, 72f
        ldr     x9, [x19, #G_TX_CMPL]
        rev     x9, x9
        str     x9, [x0, #40]
        strh    w10, [x0, #50]
72:     bl      gv_cmd_run
        cbnz    x0, .Lu_fail
        ldr     x24, [x19, #G_TX_RES]           // [adm] gve_queue_resources: u32 doorbell index, u32 counter index
        ldr     w0, [x24]
        bl      gv_dbaddr
        cbz     x0, .Lu_db
        str     x0, [x19, #G_TX_DBA]
        TRACE   "TX doorbell", x0
        ldr     w9, [x24, #4]
        rev     w9, w9
        ldr     x10, [x19, #G_NEVENTS]
        cmp     x9, x10
        b.lo    73f
        SAY     "FAILED: TX event counter index beyond the counters:", x9
        b       .Lu_fail
73:     ldr     x10, [x19, #G_EVENTS]
        add     x10, x10, x9, lsl #2
        str     x10, [x19, #G_TX_EVT]
        TRACE   "TX event counter", x9
        // ---- [adm] CREATE_RX_QUEUE: u32 queue id, u32 index, u32 reserved,
        // u32 notification block, u64 queue resources, u64 ring the device
        // writes, u64 ring of offered buffers, u32 page list id, u16 ring
        // entries, u16 buffer size, u16 buffer ring entries (DQO only) ----
        bl      gv_cmd_new
        mov     w9, #OP_CREATE_RX << 24
        str     w9, [x0]
        mov     w9, #RX_NTFY << 24
        str     w9, [x0, #20]
        ldr     x9, [x19, #G_RX_RES]
        rev     x9, x9
        str     x9, [x0, #24]
        ldr     x9, [x19, #G_RX_CMPL]
        rev     x9, x9
        str     x9, [x0, #32]
        ldr     x9, [x19, #G_RX_DESC]
        rev     x9, x9
        str     x9, [x0, #40]
        mov     w9, #RAW_QPL_ID
        tbz     x20, #0, 74f
        mov     w9, #RX_QPL_ID & 0xFFFF
        movk    w9, #RX_QPL_ID >> 16, lsl #16
        rev     w9, w9
74:     str     w9, [x0, #48]
        rev16   w10, w22
        strh    w10, [x0, #52]
        mov     w9, #0x0008                     // 2048, big-endian
        strh    w9, [x0, #54]
        tbz     x20, #1, 75f
        strh    w10, [x0, #56]
75:     bl      gv_cmd_run
        cbnz    x0, .Lu_fail
        ldr     x24, [x19, #G_RX_RES]
        ldr     w0, [x24]
        bl      gv_dbaddr
        cbz     x0, .Lu_db
        str     x0, [x19, #G_RX_DBA]
        TRACE   "RX doorbell", x0
        bl      gv_refill
        tbz     x20, #1, 8f
        bl      gv_rearm
8:      bl      plat_clock_ns
        ldr     x9, =WATCH_NS
        add     x9, x0, x9
        str     x9, [x19, #G_WD_AT]
        str     xzr, [x19, #G_REARM_AT]
        mov     x9, #1
        str     x9, [x19, #G_UP]
        mov     x0, #0
        b       9f
.Lu_db: SAY     "FAILED: the device named a doorbell outside the doorbell BAR, whose size is", x9
.Lu_fail:
        mov     x0, #1
9:      LEAVE
        .size gv_up, . - gv_up
        .ltorg

// gv_rearm(): DQO, both queue interrupts ([dqo] gve_write_irq_doorbell_dqo;
// the doorbell is little-endian)
gv_rearm:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ldr     x0, [x19, #G_IRQDB]
        mov     w1, #DQO_IRQ_REARM
        bl      gv_wr32
        ldr     x0, [x19, #G_IRQDB + 8]
        mov     w1, #DQO_IRQ_REARM
        bl      gv_wr32
        ldp     x29, x30, [sp], #16
        ret

// ----------------------------------------------------------------------------
// gv_refill(): offer the device every free receive buffer.
// GQI ([ipxe] gve_refill_rx): the data ring never changes; the doorbell is
// the (big-endian) count of slots the device may use.
// DQO ([dqo] gve_rx_desc_dqo, 32 bytes): u16 buffer id, u16, u32, u64 buffer
// address, u64 header buffer address, u64. The doorbell is the ring index
// after the last descriptor. Linux moves it in steps of 32 and says the
// hardware requires steps of at least 8 (GVE_RX_BUF_THRESH_DQO); [ipxe] moves
// it by one. Here: multiples of 8.
// ----------------------------------------------------------------------------
gv_refill:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ldr     x9, [x19, #G_RX_PROD]
        ldr     x10, [x19, #G_RX_CONS]
        ldr     x11, [x19, #G_RX_FILL]
        ldr     x12, [x19, #G_MODE]
        tbnz    x12, #1, 2f
        add     x10, x10, x11
        cmp     x9, x10
        b.eq    9f
        str     x10, [x19, #G_RX_PROD]
        dmb     ish
        ldr     x0, [x19, #G_RX_DBA]
        rev     w1, w10
        bl      gv_wr32
        b       9f
2:      ldr     x13, [x19, #G_RX_N]
        sub     x13, x13, #1
        sub     x14, x11, #1
        ldr     x15, [x19, #G_RX_BUSY]
3:      sub     x16, x9, x10
        cmp     x16, x11
        b.hs    4f
        and     x16, x9, x14
        add     x17, x19, #G_RX_TAGS
        ldrb    w17, [x17, x16]                 // buffer number
        and     x16, x9, x13
        ldr     x0, [x19, #G_RX_DESC]
        add     x0, x0, x16, lsl #5
        stp     xzr, xzr, [x0]
        stp     xzr, xzr, [x0, #16]
        strh    w17, [x0]
        ldr     x16, [x19, #G_RX_QBASE]
        add     x16, x16, x17, lsl #11
        str     x16, [x0, #8]
        mov     x16, #1
        lsl     x16, x16, x17
        orr     x15, x15, x16
        add     x9, x9, #1
        b       3b
4:      str     x9, [x19, #G_RX_PROD]
        str     x15, [x19, #G_RX_BUSY]
        and     x9, x9, #~7
        ldr     x10, [x19, #G_RX_DBV]
        cmp     x9, x10
        b.eq    9f
        str     x9, [x19, #G_RX_DBV]
        dmb     ish
        ldr     x0, [x19, #G_RX_DBA]
        and     w1, w9, w13
        bl      gv_wr32
9:      ldp     x29, x30, [sp], #16
        ret

// ----------------------------------------------------------------------------
// gv_reap(): take back transmit buffers. Leaf; clobbers x9-x17.
// GQI ([ipxe] gve_poll_tx): the queue's event counter (big-endian) is the
// number of descriptors the device has finished, in order.
// DQO ([dqo] gve_tx_compl_desc, 8 bytes, little-endian): u16 {id:11, type:3,
// reserved:1, generation:1}, u16 completion tag, u32. Generation is flipped
// on each pass over the ring. Type 2 is a packet completion and 3 a
// re-injection completion (the packet is done in both); 1 (miss) and 4
// (descriptor) are not the end of a packet. A tag with bit 15 set marks a
// miss completion too ([dqo] GVE_ALT_MISS_COMPL_BIT).
// ----------------------------------------------------------------------------
gv_reap:
        ldr     x9, [x19, #G_MODE]
        tbnz    x9, #1, 2f
        ldr     x10, [x19, #G_TX_EVT]
        dmb     ish
        ldr     w10, [x10]
        rev     w10, w10
        ldr     x11, [x19, #G_TX_CONS]
        ldr     x12, [x19, #G_TX_PROD]
        sub     w13, w10, w11                   // newly finished
        sub     w14, w12, w11                   // in flight
        cmp     w13, w14
        b.hi    1f                              // more than was sent: not believed
        add     x11, x11, x13
        str     x11, [x19, #G_TX_CONS]
1:      ret
2:      ldr     x10, [x19, #G_TX_CMPL]
        ldr     x11, [x19, #G_TX_N]
        ldr     x12, [x19, #G_TX_DONE]
        ldr     x17, [x19, #G_TX_FILL]
3:      sub     x13, x11, #1
        and     x13, x12, x13
        add     x14, x10, x13, lsl #3
        dmb     ish
        ldrb    w15, [x14, #1]
        lsr     w16, w15, #7                    // generation
        tst     x12, x11
        cset    w9, ne                          // odd pass over the ring
        cmp     w16, w9
        b.eq    9f                              // not written yet
        dmb     ish
        add     x12, x12, #1
        ubfx    w15, w15, #3, #3                // type
        ldrh    w16, [x14, #2]                  // tag
        mov     w5, #0                          // 1: a miss, not the end of the packet
        cmp     w15, #1
        cset    w5, eq
        b.eq    4f
        sub     w9, w15, #2
        cmp     w9, #1
        b.ls    31f
        STAT    ST_TX_OTHER
        b       3b
31:     tbz     w16, #15, 4f
        cmp     w15, #2                         // a packet completion with the miss bit in the tag
        cset    w5, eq
        and     w16, w16, #0x7FFF
4:      and     x15, x16, #63                   // buffer number
        cmp     x15, x17
        b.hs    5f
        ldr     x9, [x19, #G_TX_BUSY]
        mov     x13, #1
        lsl     x13, x13, x15
        tst     x9, x13
        b.eq    5f                              // not one the device holds
        add     x14, x19, #G_TX_GEN
        ldrh    w14, [x14, x15, lsl #1]
        cmp     w14, w16, lsr #6
        b.ne    5f                              // an earlier use of the buffer
        ldr     x14, [x19, #G_TX_MISS]
        cbz     w5, 41f
        orr     x14, x14, x13
        str     x14, [x19, #G_TX_MISS]
        STAT    ST_TX_MISS
        b       3b
41:     bic     x14, x14, x13
        str     x14, [x19, #G_TX_MISS]
        bic     x9, x9, x13
        str     x9, [x19, #G_TX_BUSY]
        ldr     x9, [x19, #G_TX_CONS]
        sub     x13, x17, #1
        and     x13, x9, x13
        add     x14, x19, #G_TX_TAGS
        strb    w15, [x14, x13]                 // free again
        add     x9, x9, #1
        str     x9, [x19, #G_TX_CONS]
        b       3b
5:      STAT    ST_TX_STALE
        b       3b
9:      str     x12, [x19, #G_TX_DONE]
        ret

// gv_tx_expire(x0 = now): DQO. A buffer whose packet took the slow path and
// got no second completion within TX_REINJECT_NS (Linux waits that long too,
// [dqo] GVE_REINJECT_COMPL_TIMEOUT), or that got none at all within
// TX_LOST_NS, is taken back. Its use count is part of the tag, so a
// completion that still comes is told apart. Leaf; clobbers x6, x7, x9-x17.
gv_tx_expire:
        ldr     x17, [x19, #G_TX_FILL]
        mov     x15, #0
1:      cmp     x15, x17
        b.hs    9f
        ldr     x9, [x19, #G_TX_BUSY]
        mov     x13, #1
        lsl     x13, x13, x15
        tst     x9, x13
        b.eq    8f
        add     x14, x19, #G_TX_AT
        ldr     x14, [x14, x15, lsl #3]
        sub     x14, x0, x14                    // age
        ldr     x10, [x19, #G_TX_MISS]
        ldr     x11, =TX_LOST_NS
        cmp     x14, x11
        b.hs    3f
        tst     x10, x13
        b.eq    8f
        ldr     x11, =TX_REINJECT_NS
        cmp     x14, x11
        b.lo    8f
        STAT    ST_TX_REINJECT
        b       4f
3:      STAT    ST_TX_LOST
4:      bic     x10, x10, x13
        str     x10, [x19, #G_TX_MISS]
        bic     x9, x9, x13
        str     x9, [x19, #G_TX_BUSY]
        ldr     x9, [x19, #G_TX_CONS]
        sub     x13, x17, #1
        and     x13, x9, x13
        add     x14, x19, #G_TX_TAGS
        strb    w15, [x14, x13]
        add     x9, x9, #1
        str     x9, [x19, #G_TX_CONS]
8:      add     x15, x15, #1
        b       1b
9:      ret
        .ltorg

// ----------------------------------------------------------------------------
// gvnic_tx(x0 = frame, x1 = length) -> x0 = 0 queued, 1 dropped
// GQI ([gqi] gve_tx_pkt_desc, 16 bytes, big-endian): u8 type and flags (0:
// standard), u8 checksum offset, u8 L4 header offset, u8 descriptors in the
// packet, u16 packet length, u16 segment length, u64 segment address.
// Doorbell: descriptors written so far.
// DQO ([dqo] gve_tx_pkt_desc_dqo, 16 bytes, little-endian): u64 address,
// u8 {dtype:5 = 0x0c, end of packet:1, checksum offload:1, report event:1},
// u8, u16, u16 completion tag, u16 length. Doorbell: ring index after the
// last descriptor.
// ----------------------------------------------------------------------------
        .type gvnic_tx, %function
gvnic_tx:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADRL    x19, g_gv
        mov     x20, x0
        mov     x21, x1
        ldr     x9, [x19, #G_UP]
        cbz     x9, 8f
        cbz     x21, 8f
        cmp     x21, #BUF_SIZE
        b.hi    8f
        bl      gv_reap
        mov     x22, #0                         // deadline, once waiting
1:      ldr     x9, [x19, #G_TX_PROD]
        ldr     x10, [x19, #G_TX_CONS]
        sub     x9, x9, x10
        ldr     x11, [x19, #G_TX_FILL]
        cmp     x9, x11
        b.lo    3f
        // every buffer is with the device: give it TX_WAIT_NS
        bl      plat_clock_ns
        cbnz    x22, 2f
        ldr     x22, =TX_WAIT_NS
        add     x22, x0, x22
2:      cmp     x0, x22
        b.hs    8f
        ldr     x9, [x19, #G_MODE]
        tbz     x9, #1, 21f
        bl      gv_rearm
21:     bl      gv_reap
        b       1b
3:      ldr     x22, [x19, #G_TX_PROD]
        sub     x11, x11, #1
        and     x11, x22, x11
        add     x9, x19, #G_TX_TAGS
        ldrb    w23, [x9, x11]                  // buffer number
        ldr     x0, [x19, #G_TX_BUFS]
        add     x0, x0, x23, lsl #11
        mov     x1, x20
        mov     x2, x21
        bl      k_memcpy
        bl      plat_clock_ns
        add     x9, x19, #G_TX_AT
        str     x0, [x9, x23, lsl #3]
        STAT    ST_TX
        ldr     x9, [x19, #G_TX_N]
        sub     x24, x9, #1                     // ring mask
        and     x9, x22, x24
        ldr     x10, [x19, #G_TX_DESC]
        add     x10, x10, x9, lsl #4
        ldr     x11, [x19, #G_TX_QBASE]
        add     x11, x11, x23, lsl #11
        add     x22, x22, #1
        ldr     x9, [x19, #G_MODE]
        tbnz    x9, #1, 4f
        mov     w9, #0x01000000                 // standard descriptor, 1 in the packet
        str     w9, [x10]
        rev16   w9, w21
        strh    w9, [x10, #4]
        strh    w9, [x10, #6]
        rev     x11, x11
        str     x11, [x10, #8]
        rev     w1, w22
        b       5f
4:      str     x11, [x10]
        mov     w9, #0x2C                       // dtype 0x0c, end of packet
        str     w9, [x10, #8]
        add     x9, x19, #G_TX_GEN              // tag: buffer number, and which use of it
        ldrh    w12, [x9, x23, lsl #1]
        add     w12, w12, #1
        and     w12, w12, #0x1FF
        strh    w12, [x9, x23, lsl #1]
        orr     w12, w23, w12, lsl #6
        strh    w12, [x10, #12]
        strh    w21, [x10, #14]
        ldr     x9, [x19, #G_TX_BUSY]
        mov     x11, #1
        lsl     x11, x11, x23
        orr     x9, x9, x11
        str     x9, [x19, #G_TX_BUSY]
        and     w1, w22, w24
5:      str     x22, [x19, #G_TX_PROD]
        dmb     ish
        ldr     x0, [x19, #G_TX_DBA]
        bl      gv_wr32
        mov     x0, #0
        b       9f
8:      STAT    ST_TX_REFUSED
        mov     x0, #1
9:      ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret
        .size gvnic_tx, . - gvnic_tx
        .ltorg

// ----------------------------------------------------------------------------
// gvnic_rx(x0 = buffer) -> x0 = frame length, 0 if none.
// GQI ([gqi] gve_rx_desc, 64 bytes, big-endian, written by the device at the
// ring index of the buffer it used): u16 length at +60, u16 flags and
// sequence number at +62 (sequence in the low three bits: 1..7 in turn;
// bit 11 error, bit 13 the packet continues in the next buffer). The frame
// starts GQI_RX_PAD bytes into the buffer and the length counts the pad.
// DQO ([dqo] gve_rx_compl_desc_dqo, 32 bytes, little-endian): bit 2 of byte 1
// error, u16 at +4 {length:14, generation:1}, bit 1 of byte 8 end of packet,
// u16 buffer id at +12.
// A frame in more than one buffer does not fit the stack (it never asks for
// one: no jumbo MTU, no receive coalescing) and is dropped whole.
// ----------------------------------------------------------------------------
        .type gvnic_rx, %function
gvnic_rx:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     x25, [sp, #64]
        ADRL    x19, g_gv
        mov     x20, x0
        str     xzr, [sp, #72]                  // looked again after a re-arm
        ldr     x9, [x19, #G_UP]
        cbz     x9, .Lr_idle
        mov     w25, #64                        // completions looked at per call
.Lr_next:
        ldr     x9, [x19, #G_RX_N]
        ldr     x10, [x19, #G_RX_DONE]
        sub     x11, x9, #1
        and     x21, x10, x11                   // ring index
        ldr     x12, [x19, #G_RX_CMPL]
        ldr     x13, [x19, #G_MODE]
        tbnz    x13, #1, .Lr_dqo
        add     x12, x12, x21, lsl #6
        dmb     ish
        ldrb    w14, [x12, #63]
        and     w14, w14, #7
        ldr     x15, [x19, #G_RX_SEQ]
        cmp     w14, w15
        b.ne    .Lr_idle
        dmb     ish
        add     w15, w15, #1
        cmp     w15, #8
        mov     w14, #1
        csel    w15, w15, w14, lo
        str     x15, [x19, #G_RX_SEQ]
        ldrh    w22, [x12, #60]
        rev16   w22, w22                        // length with the pad
        ldrb    w23, [x12, #62]
        add     x10, x10, #1
        str     x10, [x19, #G_RX_DONE]
        str     x10, [x19, #G_RX_CONS]          // in order: the buffer is free again
        ldr     x14, [x19, #G_RX_FILL]
        sub     x14, x14, #1
        and     x24, x21, x14                   // buffer number
        ubfx    w14, w23, #5, #1                // continues
        ubfx    w15, w23, #3, #1                // error
        mov     x21, #GQI_RX_PAD
        b       .Lr_have
.Lr_dqo:
        add     x12, x12, x21, lsl #5
        dmb     ish
        ldrh    w22, [x12, #4]
        ubfx    w14, w22, #14, #1               // generation
        tst     x10, x9
        cset    w15, ne
        cmp     w14, w15
        b.eq    .Lr_idle
        dmb     ish
        add     x10, x10, #1
        str     x10, [x19, #G_RX_DONE]
        ldrh    w24, [x12, #12]                 // buffer number
        ldrb    w23, [x12, #1]
        ldrb    w16, [x12, #8]
        ldr     x14, [x19, #G_RX_FILL]
        cmp     x24, x14
        b.hs    .Lr_unknown                     // not a buffer of ours
        ldr     x9, [x19, #G_RX_BUSY]
        mov     x15, #1
        lsl     x15, x15, x24
        tst     x9, x15
        b.eq    .Lr_unknown                     // not one the device holds
        bic     x9, x9, x15
        str     x9, [x19, #G_RX_BUSY]
        ldr     x9, [x19, #G_RX_CONS]
        sub     x14, x14, #1
        and     x14, x9, x14
        add     x15, x19, #G_RX_TAGS
        strb    w24, [x15, x14]                 // free again (offered by the next refill)
        add     x9, x9, #1
        str     x9, [x19, #G_RX_CONS]
        and     w22, w22, #0x3FFF
        ubfx    w14, w16, #1, #1
        eor     w14, w14, #1                    // continues
        ubfx    w15, w23, #2, #1                // error
        mov     x21, #0
.Lr_have:
        // w22 = bytes in the buffer, x21 = where the frame starts in it,
        // x24 = buffer, w14 = more buffers follow, w15 = error
        ldr     x9, [x19, #G_RX_SKIP]
        str     x14, [x19, #G_RX_SKIP]
        mov     w0, #ST_RX_ERROR
        cbnz    w15, .Lr_note
        orr     w9, w9, w14
        mov     w0, #ST_RX_MULTI
        cbnz    w9, .Lr_note
        mov     w0, #ST_RX_LENGTH
        cmp     w22, #BUF_SIZE
        b.hi    .Lr_note
        cmp     x22, x21
        b.ls    .Lr_note
        sub     x22, x22, x21
        ldr     x1, [x19, #G_RX_BUFS]
        add     x1, x1, x24, lsl #11
        add     x1, x1, x21
        mov     x0, x20
        mov     x2, x22
        bl      k_memcpy
        bl      gv_refill
        STAT    ST_RX
        mov     x0, x22
        b       9f
.Lr_unknown:
        mov     w0, #ST_RX_UNKNOWN
        mov     x22, x24
.Lr_note:
        mov     x1, x22                         // bytes, or the buffer number
        bl      gv_note
.Lr_drop:
        subs    w25, w25, #1
        b.ne    .Lr_next
.Lr_idle:
        ldr     x9, [x19, #G_UP]
        cbz     x9, 1f
        bl      gv_refill
1:      bl      plat_clock_ns
        mov     x21, x0
        ldr     x9, [x19, #G_UP]
        cbz     x9, 2f
        ldr     x9, [x19, #G_MODE]
        tbz     x9, #1, 2f
        ldr     x9, [x19, #G_REARM_AT]
        cmp     x21, x9
        b.lo    2f
        ldr     x9, =REARM_NS
        add     x9, x21, x9
        str     x9, [x19, #G_REARM_AT]
        bl      gv_rearm
        STAT    ST_REARM
        ldr     x9, [sp, #72]                   // the device may write completions out as
        cbnz    x9, 2f                          // it is re-armed: look once more
        mov     x9, #1
        str     x9, [sp, #72]
        mov     w25, #64
        b       .Lr_next
2:      ldr     x9, [x19, #G_WD_AT]
        cmp     x21, x9
        b.lo    3f
        mov     x0, x21
        bl      gv_watch
3:      mov     x0, #0
9:      ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldr     x25, [sp, #64]
        ldp     x29, x30, [sp], #80
        ret
        .size gvnic_rx, . - gvnic_rx
        .ltorg

// ----------------------------------------------------------------------------
// gv_watch(x0 = now): once a second. A device whose admin queue register
// reads 0 has been reset by the host: everything is set up again, in the
// format that was running, up to MAX_RETRIES times.
// ----------------------------------------------------------------------------
        .type gv_watch, %function
gv_watch:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ldr     x9, =WATCH_NS
        add     x9, x0, x9
        str     x9, [x19, #G_WD_AT]
        ldr     x9, [x19, #G_UP]
        cbz     x9, 1f
        ldr     x9, [x19, #G_MODE]
        tbz     x9, #1, 0f
        str     x0, [sp, #-16]!
        bl      gv_reap                         // what has completed is not expired
        ldr     x0, [sp], #16
        bl      gv_tx_expire
0:      mov     w0, #R_ADMIN_PFN
        bl      gv_crd
        cbnz    w0, 9f
        str     xzr, [x19, #G_UP]
        str     xzr, [x19, #G_RETRIES]
        KPUTS   "gvnic: the device was reset by the host; starting it again\n"
1:      ldr     x9, [x19, #G_RETRIES]
        cmp     x9, #MAX_RETRIES
        b.hs    9f
        add     x9, x9, #1
        str     x9, [x19, #G_RETRIES]
        bl      gv_reset
        cbnz    x0, 2f
        bl      gv_admin_enable
        bl      gv_up
        cbnz    x0, 2f
        str     xzr, [x19, #G_RETRIES]
        STAT    ST_RESTART
        KPUTS   "gvnic: up again\n"
        b       9f
2:      ldr     x9, [x19, #G_RETRIES]
        cmp     x9, #MAX_RETRIES
        b.lo    9f
        KPUTS   "gvnic: not started again after 5 attempts; the network is down\n"
9:      ldp     x29, x30, [sp], #16
        ret
        .size gv_watch, . - gv_watch
        .ltorg

// gv_note(w0 = ST_RX_* counter, x1 = value): count a dropped receive
// completion; the first four of each kind are said on the console
gv_note:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     w19, w0
        mov     x20, x1
        ADRL    x9, gvnic_stat
        ldr     x10, [x9, x19, lsl #3]
        add     x10, x10, #1
        str     x10, [x9, x19, lsl #3]
        cmp     x10, #4
        b.hi    1f
        KPUTS   "gvnic: receive completion dropped: "
        ADRL    x9, gv_stat_names
        ldr     x0, [x9, x19, lsl #3]
        bl      kputs
        KPUTS   ", value "
        mov     x0, x20
        bl      kputx
        KPUTS   "\n"
1:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ----------------------------------------------------------------------------
// gvnic_json(): NIC interface entry: append ,"queue_format":"..",<counters>
// to the HTTP body buffer (ob_* of http.s), for /v1/internal/boot
// ----------------------------------------------------------------------------
        .type gvnic_json, %function
gvnic_json:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        ADRL    x19, g_gv
        ADRL    x0, s_j_format
        bl      ob_s
        ldr     x9, [x19, #G_MODE]
        ADRL    x10, gv_names
        ldr     x0, [x10, x9, lsl #3]
        bl      ob_s
        ADRL    x0, s_j_flight
        bl      ob_s
        ldr     x0, [x19, #G_TX_PROD]
        ldr     x9, [x19, #G_TX_CONS]
        sub     x0, x0, x9
        bl      ob_u
        ADRL    x0, s_j_rxout
        bl      ob_s
        ldr     x0, [x19, #G_RX_PROD]
        ldr     x9, [x19, #G_RX_CONS]
        sub     x0, x0, x9
        bl      ob_u
        mov     x20, #0
1:      ADRL    x0, s_j_comma
        bl      ob_s
        ADRL    x9, gv_stat_names
        ldr     x0, [x9, x20, lsl #3]
        bl      ob_s
        ADRL    x0, s_j_colon
        bl      ob_s
        ADRL    x9, gvnic_stat
        ldr     x0, [x9, x20, lsl #3]
        bl      ob_u
        add     x20, x20, #1
        cmp     x20, #ST_COUNT
        b.lo    1b
        ldp     x19, x20, [sp, #16]
        ldr     x21, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
        .size gvnic_json, . - gvnic_json

// ----------------------------------------------------------------------------
// gv_ladder(x0 = first rung of gv_order to try) -> 0 with queues running, 1
// if no format from that rung on is offered (the device is then left as it
// was) or none of them started. An attempt after the first resets the device.
// ----------------------------------------------------------------------------
        .type gv_ladder, %function
gv_ladder:
        ENTER
        mov     x25, x0                         // rung
        ADRL    x24, gv_order
        ldr     x26, [x19, #G_APROD]            // commands since the hand-over: a reset is due before more
5:      cmp     x25, #4
        b.lo    51f
        mov     x0, #1
        b       9f
51:     add     x9, x24, x25, lsl #1
        ldrb    w27, [x9]                       // option id
        ldrb    w28, [x9, #1]                   // mode
        ldr     x9, [x19, #G_FORCE]
        cbz     x9, 52f
        sub     x9, x9, #1
        cmp     x9, x28
        b.ne    7f
        b       6f
52:     ldr     x9, [x19, #G_OPTS]
        mov     x10, #OPT_FORMATS
        tst     x9, x10
        b.ne    53f
        cbnz    x25, 7f                         // nothing offered: the original format only
        b       6f
53:     lsr     x9, x9, x27
        tbz     x9, #0, 7f
6:      cmp     x26, #1                         // only DESCRIBE so far: nothing to undo
        b.ls    61f
        str     xzr, [x19, #G_UP]
        bl      gv_reset
        cbnz    x0, 62f
        bl      gv_admin_enable
61:     mov     x26, #2
        str     x28, [x19, #G_MODE]
        str     x25, [x19, #G_RUNG]
        TRACE   "queue format tried (0 GQI-RDA, 1 GQI-QPL, 2 DQO-RDA, 3 DQO-QPL)", x28
        bl      gv_up
        cbz     x0, 8f
        SAY     "queue format did not start (0 GQI-RDA, 1 GQI-QPL, 2 DQO-RDA, 3 DQO-QPL):", x28
        b       7f
62:     SAY     "FAILED: the device did not come out of reset", xzr
        mov     x0, #1
        b       9f
7:      add     x25, x25, #1
        b       5b
8:      KPUTS   "gvnic: up, queue format "
        ADRL    x9, gv_names
        ldr     x0, [x9, x28, lsl #3]
        bl      kputs
        KPUTS   ", MTU "
        LDG     x0, g_nic_mtu
        bl      kputu
        KPUTS   ", ring entries TX "
        ldr     x0, [x19, #G_TX_N]
        bl      kputu
        KPUTS   " RX "
        ldr     x0, [x19, #G_RX_N]
        bl      kputu
        KPUTS   "\n"
        mov     x0, #0
9:      LEAVE
        .size gv_ladder, . - gv_ladder

// ----------------------------------------------------------------------------
// gvnic_retry(): NIC interface entry, called when the card started and then
// nothing came back from the network. -> 0 if the next queue format the
// device offers is running instead, 1 if there is none (or gvnic= named one).
// ----------------------------------------------------------------------------
        .type gvnic_retry, %function
gvnic_retry:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        ADRL    x19, g_gv
        mov     x0, #1
        ldr     x9, [x19, #G_FORCE]
        cbnz    x9, 9f
        ldr     x9, [x19, #G_UP]
        cbz     x9, 9f
        KPUTS   "gvnic: nothing received in this queue format; trying the next one offered\n"
        ldr     x0, [x19, #G_RUNG]
        add     x0, x0, #1
        bl      gv_ladder
        cbz     x0, 9f
        ldr     x9, [x19, #G_UP]
        cbz     x9, 1f
        KPUTS   "gvnic: no other queue format is offered\n"
        b       2f                              // the one that was running stays
1:      KPUTS   "gvnic: FAILED: no other queue format started; the network is down\n"
2:      mov     x0, #1
9:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size gvnic_retry, . - gvnic_retry

// ----------------------------------------------------------------------------
// gvnic_start(x0 = register BAR, x1 = doorbell BAR, x2 = its size or 0)
//   -> 0 when the card can send and receive, 1 otherwise (reason printed)
// ----------------------------------------------------------------------------
        .type gvnic_start, %function
gvnic_start:
        ENTER
        ADRL    x19, g_gv
        mov     x20, x0
        mov     x21, x1
        mov     x22, x2
        mov     x0, x19
        mov     w1, #0
        mov     x2, #G_SIZE
        bl      k_memset
        str     x20, [x19, #G_CFG]
        str     x21, [x19, #G_DB]
        str     x22, [x19, #G_DBSIZE]
        mov     w0, #R_DEVSTAT
        bl      gv_crd
        TRACE   "device status", x0
        mov     w0, #R_MAX_TXQ
        bl      gv_crd
        TRACE   "TX queues offered", x0
        mov     w0, #R_MAX_RXQ
        bl      gv_crd
        TRACE   "RX queues offered", x0
        mov     w0, #R_ADMIN_PFN
        bl      gv_crd
        TRACE   "admin queue page register as found", x0

        // ---- gvnic= in LLM.CFG ----
        ADRL    x9, g_cfg
        ldr     x23, [x9, #CFG_GVNIC]
        cbz     x23, 2f
        ADRL    x24, gv_names
        mov     x25, #0
1:      ldr     x1, [x24, x25, lsl #3]
        mov     x0, x23
        bl      k_strcaseeq
        cbnz    x0, 11f
        add     x25, x25, #1
        cmp     x25, #4
        b.lo    1b
        KPUTS   "gvnic: gvnic= is none of gqi-rda, gqi-qpl, dqo-rda, dqo-qpl; ignored\n"
        b       2f
11:     add     x25, x25, #1
        str     x25, [x19, #G_FORCE]
2:
        mov     x0, #4096
        bl      plat_alloc
        cbz     x0, .Lnomem
        str     x0, [x19, #G_ADMIN]
        mov     x0, #4096
        bl      plat_alloc
        cbz     x0, .Lnomem
        str     x0, [x19, #G_SCRATCH]

        // ---- reset, admin queue, descriptor ([ipxe] gve_setup: several
        // tries, "the device may decide to add in a few spurious resets") ----
        mov     x23, #0
3:      bl      gv_reset
        cbnz    x0, 31f
        bl      gv_admin_enable
        bl      gv_describe
        cbz     x0, 4f
31:     add     x23, x23, #1
        cmp     x23, #3
        b.lo    3b
        mov     w0, #R_DEVSTAT
        bl      gv_crd
        SAY     "FAILED: no device description after 3 tries; device status", x0
        b       .Lfail
4:      ldr     x1, [x19, #G_OPTS]
        SAY     "options offered (bit 2 GQI-RDA, 3 GQI-QPL, 4 DQO-RDA, 7 DQO-QPL)", x1
        bl      gv_alloc
        cbnz    x0, .Lfail
        mov     x0, #0                          // the first format that starts
        bl      gv_ladder
        cbz     x0, 9f
        ldr     x1, [x19, #G_OPTS]
        SAY     "FAILED: no queue format started; options offered", x1
        b       .Lfail
.Lnomem:
        SAY     "FAILED: out of memory", xzr
.Lfail: str     xzr, [x19, #G_UP]
        mov     x0, #1
9:      LEAVE
        .size gvnic_start, . - gvnic_start
        .ltorg

// ----------------------------------------------------------------------------
// gv_its() -> x0 = address of the first ITS's translation register
// (GITS_TRANSLATER, 0x10040 into the ITS named by a MADT entry of type 15),
// or 0. Clobbers x9-x13.
// ----------------------------------------------------------------------------
gv_its: stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        movz    w0, #0x5041
        movk    w0, #0x4349, lsl #16            // "APIC"
        bl      acpi_find
        cbz     x0, 9f
        mov     x9, x0
        ldr     w10, [x9, #4]
        add     x10, x9, x10                    // end of the table
        add     x9, x9, #44                     // first entry
1:      add     x11, x9, #2
        cmp     x11, x10
        b.hi    8f
        ldrb    w12, [x9]
        ldrb    w13, [x9, #1]
        cmp     w13, #2
        b.lo    8f
        add     x11, x9, x13
        cmp     x11, x10
        b.hi    8f
        cmp     w12, #15
        b.ne    2f
        cmp     w13, #20
        b.lo    2f
        ldr     x0, [x9, #8]
        cbz     x0, 2f
        add     x0, x0, #0x10000
        add     x0, x0, #0x40
        b       9f
2:      mov     x9, x11
        b       1b
8:      mov     x0, #0
9:      ldp     x29, x30, [sp], #16
        ret

// ----------------------------------------------------------------------------
// gv_msix(x0 = configuration space): MSI-X on, every vector aimed at a
// harmless address, the two queue vectors unmasked. Nothing is taken as an
// interrupt; a DQO device writes its completions out when it asserts one
// (see the head of this file). Without the capability the driver goes on.
// ----------------------------------------------------------------------------
        .type gv_msix, %function
gv_msix:
        ENTER
        mov     x20, x0
        ldrh    w9, [x20, #6]
        tbz     w9, #4, .Lm_none                // no capability list
        ldrb    w21, [x20, #0x34]
        mov     w22, #48
1:      ands    w21, w21, #0xFC
        b.eq    .Lm_none
        add     x23, x20, x21
        ldrb    w9, [x23]
        cmp     w9, #0x11                       // MSI-X
        b.eq    2f
        ldrb    w21, [x23, #1]
        subs    w22, w22, #1
        b.ne    1b
        b       .Lm_none
2:      ldrh    w24, [x23, #2]                  // message control
        and     w25, w24, #0x7FF
        add     w25, w25, #1                    // vectors
        ldr     w9, [x23, #4]                   // table: BAR number and offset
        and     w28, w9, #7
        and     w26, w9, #0xFFFFFFF8
        mov     x0, x20
        mov     w1, w28
        bl      pci_bar_size
        cbz     x0, 21f                         // size not known: not checked
        add     x9, x26, x25, lsl #4
        cmp     x9, x0
        b.ls    21f
        SAY     "the MSI-X table does not fit its BAR; MSI-X left off. Vectors", x25
        b       9f
21:     mov     x0, x20
        mov     w1, w28
        bl      pci_bar
        cbnz    x0, 3f
        SAY     "the BAR of the MSI-X table is not assigned; MSI-X left off. Table word", x26
        b       9f
3:      add     x26, x0, x26
        bl      gv_its
        mov     x27, x0
        cbnz    x27, 4f
        mov     x0, #4096
        bl      plat_alloc
        mov     x27, x0
        cbz     x27, 9f
        SAY     "no ITS in the MADT: MSI-X messages go to a spare page at", x27
        b       5f
4:      SAY     "MSI-X messages go to the ITS translation register at", x27
5:      mov     x28, #0
6:      add     x21, x26, x28, lsl #4           // [PCI] table entry: address low, high, data, control
        mov     x0, x21
        mov     w1, w27
        bl      gv_wr32
        add     x0, x21, #4
        lsr     x1, x27, #32
        bl      gv_wr32
        add     x0, x21, #8
        mov     w1, w28
        bl      gv_wr32
        add     x0, x21, #12
        cmp     x28, #2                         // vectors 0 and 1: the TX and RX blocks
        cset    w1, hs                          // the others stay masked
        bl      gv_wr32
        add     x28, x28, #1
        cmp     x28, x25
        b.lo    6b
        bic     w24, w24, #0x4000               // function mask off
        orr     w24, w24, #0x8000               // MSI-X on
        strh    w24, [x23, #2]
        SAY     "MSI-X vectors", x25
        b       9f
.Lm_none:
        ldrh    w9, [x20, #6]
        SAY     "no MSI-X capability: DQO completions may arrive late. PCI status", x9
9:      LEAVE
        .size gv_msix, . - gv_msix

// ----------------------------------------------------------------------------
// gvnic_probe(): NIC interface entry. -> 0 if a gVNIC function is up, 1 if
// there is none, 2 if one was found and could not be started (the reason is
// on the console).
// ----------------------------------------------------------------------------
        .type gvnic_probe, %function
gvnic_probe:
        ENTER
        mov     w0, #0x1AE0
        ADRL    x1, gv_ids
        bl      pci_find
        cbnz    x0, 1f
        mov     x0, #1
        b       9f
1:      mov     x19, x0
        bl      pci_bdf
        mov     x20, x0
        SAY     "PCI function (bus/dev/fn)", x20
        ldrb    w1, [x19, #8]
        TRACE   "PCI revision", x1
        mov     x0, x19
        mov     w1, #0
        bl      pci_bar
        mov     x21, x0
        mov     x0, x19
        mov     w1, #2
        bl      pci_bar
        mov     x22, x0
        SAY     "register BAR", x21
        SAY     "doorbell BAR", x22
        cbz     x21, 2f
        cbnz    x22, 3f
2:      SAY     "FAILED: a BAR is not assigned", xzr
        mov     x0, #2
        b       9f
3:      mov     x0, x19
        mov     w1, #2
        bl      pci_bar_size
        mov     x23, x0
        TRACE   "doorbell BAR size", x23
        mov     x0, x19
        bl      pci_enable
        mov     x0, x20                         // DMA must reach our memory
        bl      smmu_bypass
        mov     x0, x19
        bl      gv_msix
        mov     x0, x21
        mov     x1, x22
        mov     x2, x23
        bl      gvnic_start
        cbz     x0, 9f
        mov     x0, #2
9:      LEAVE
        .size gvnic_probe, . - gvnic_probe

        .section .rodata
        .balign 8
gv_names:       .quad s_m0, s_m1, s_m2, s_m3    // by mode
gv_stat_names:  .quad s_st0, s_st1, s_st2, s_st3, s_st4, s_st5, s_st6, s_st7, s_st8, s_st9, s_st10, s_st11, s_st12, s_st13
gv_order:       .byte OPT_GQI_QPL, MODE_QPL, OPT_GQI_RDA, 0
                .byte OPT_DQO_QPL, MODE_DQO | MODE_QPL, OPT_DQO_RDA, MODE_DQO
        .balign 2
gv_ids:         .short 0x0042, 0
s_m0:           .asciz "GQI-RDA"
s_m1:           .asciz "GQI-QPL"
s_m2:           .asciz "DQO-RDA"
s_m3:           .asciz "DQO-QPL"
s_st0:          .asciz "rx_frames"
s_st1:          .asciz "rx_dropped_error"
s_st2:          .asciz "rx_dropped_several_buffers"
s_st3:          .asciz "rx_dropped_length"
s_st4:          .asciz "rx_dropped_unknown_buffer"
s_st5:          .asciz "tx_frames"
s_st6:          .asciz "tx_refused"
s_st7:          .asciz "tx_stale_completions"
s_st8:          .asciz "tx_miss_completions"
s_st9:          .asciz "tx_taken_back_after_miss"
s_st10:         .asciz "tx_taken_back_no_completion"
s_st11:         .asciz "interrupt_rearms"
s_st12:         .asciz "restarts_after_host_reset"
s_st13:         .asciz "tx_other_completions"
s_j_format:     .asciz ",\"queue_format\":\""
s_j_flight:     .asciz "\",\"tx_in_flight\":"
s_j_rxout:      .asciz ",\"rx_buffers_offered\":"
s_j_comma:      .asciz ",\""
s_j_colon:      .asciz "\":"
s_gvnic:        .asciz "gvnic: "
s_sp:           .asciz " "
s_nl:           .asciz "\n"
s_nl_indent:    .asciz "\n  "
s_admin_to:     .asciz "FAILED: admin command timed out, device status"
s_admin_bad:    .asciz "admin command refused, status"
s_d_cmd:        .asciz "admin command"
s_d_rsp:        .asciz "admin command as answered"

        .bss
        .balign 16
gvnic_mac:      .skip 8
gvnic_stat:     .skip 8 * ST_COUNT
g_gv:           .skip G_SIZE
