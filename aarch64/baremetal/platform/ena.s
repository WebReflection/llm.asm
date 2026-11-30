// ============================================================================
// ena.s -- Amazon ENA network card (AWS Nitro), polled, one TX and one RX
// queue, no interrupts, no offloads, 1500-byte MTU.
//
// References (nothing here is taken from a test on real hardware yet):
//   [regs]  Linux drivers/net/ethernet/amazon/ena/ena_regs_defs.h: register
//           offsets and bits
//   [admin] Linux ena_admin_defs.h: admin commands, feature descriptors,
//           host info, AENQ groups
//   [io]    Linux ena_eth_io_defs.h: TX / RX / completion descriptors
//   [ipxe]  iPXE src/drivers/net/ena.c: bring-up order of a polled driver
//           without interrupts, queue sizes of the admin queues, the minimal
//           low-latency-queue configuration, and the two EC2 quirks handled
//           in ena_probe (BARs the firmware leaves unassigned; an SMMU in
//           front of the device, smmu.s)
//
// Bring-up, in the order of [ipxe] ena_probe + ena_open:
//   reset; admin queue + admin completion queue (2 entries each, polled);
//   async event queue with every event group disabled (so there is no
//   keep-alive to answer and the device does not expect one from us);
//   host info; device attributes (MAC, feature bits);
//   low-latency TX queue if the device offers it and has the memory BAR,
//   otherwise TX descriptors in host memory; create TX CQ, TX SQ, RX CQ,
//   RX SQ; give the device the receive buffers.
//
// TX queue ladder: the first combination the device accepts is used, so one
// boot tries what would otherwise be one boot each:
//   LLQ, 32 entries -> LLQ, 256 -> host memory, 32 -> host memory, 256
// (LLQ rungs only when the device offers it). Every failed admin command is
// printed in full, 64 bytes of command and 64 of completion.
// First run on a c7g.xlarge: CREATE_SQ was refused with status 6 because
// sq_caps_2 carried placement 2. The LLQ placement policy is 3
// (ENA_ADMIN_PLACEMENT_POLICY_DEV; iPXE ORs "device memory" 2 onto "host
// memory" 1). The device model of the test had accepted 2.
//
// TX placement: Linux and iPXE both use the low-latency queue (LLQ) whenever
// the device advertises it and fall back to host memory otherwise; this
// driver does the same. The kernel documentation says LLQ is negotiated and
// that drivers fall back to regular mode; DPDK's ENA guide warns that
// turning LLQ off costs a great deal of performance on Nitro v4 and later.
// No document read for this driver says a device refuses host-memory TX.
//
// All register access goes through ena_rd32 / ena_wr32 / ena_llq_put
// (ena_mmio.s), which the off-hardware test replaces with a device model.
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        // [regs]
        .equ    R_VERSION,      0x00
        .equ    R_CTRL_VERSION, 0x04
        .equ    R_CAPS,         0x08
        .equ    R_AQ_BASE_LO,   0x10
        .equ    R_AQ_BASE_HI,   0x14
        .equ    R_AQ_CAPS,      0x18
        .equ    R_ACQ_BASE_LO,  0x20
        .equ    R_ACQ_BASE_HI,  0x24
        .equ    R_ACQ_CAPS,     0x28
        .equ    R_AQ_DB,        0x2C
        .equ    R_AENQ_CAPS,    0x34
        .equ    R_AENQ_BASE_LO, 0x38
        .equ    R_AENQ_BASE_HI, 0x3C
        .equ    R_INTR_MASK,    0x4C
        .equ    R_DEV_CTL,      0x54
        .equ    R_DEV_STS,      0x58
        .equ    STS_RESET_IN_PROGRESS, 0x8
        .equ    STS_FATAL_ERROR, 0x20
        // [admin] opcodes and feature ids
        .equ    OP_CREATE_SQ,   1
        .equ    OP_CREATE_CQ,   3
        .equ    OP_DESTROY_CQ,  4
        .equ    OP_GET_FEATURE, 8
        .equ    OP_SET_FEATURE, 9
        .equ    FEAT_DEVICE_ATTRIBUTES, 1
        .equ    FEAT_MAX_QUEUES_NUM, 2
        .equ    FEAT_LLQ,       4
        .equ    FEAT_MAX_QUEUES_EXT, 7
        .equ    FEAT_AENQ_CONFIG, 26
        .equ    FEAT_HOST_ATTR, 28
        .equ    SQ_TX,          0x20            // sq_identity: direction in bits 7:5
        .equ    SQ_RX,          0x40
        .equ    POLICY_HOST,    0x0101          // sq_caps_2 host memory, sq_caps_3 contiguous
        .equ    POLICY_DEVICE,  0x0103          // ENA_ADMIN_PLACEMENT_POLICY_DEV = 3 (LLQ), contiguous
        .equ    OS_TYPE,        5               // host info OS type and driver version
        .equ    DRIVER_VERSION, 2               // as [ipxe], the only polled, interrupt-free precedent
        .equ    SPEC_2_0,       0x0200
        // [io] flag byte (byte 3) of a submission descriptor, byte 3 of a completion
        .equ    D_PHASE,        0x01
        .equ    D_FIRST,        0x04
        .equ    D_LAST,         0x08
        .equ    D_CPL,          0x10
        .equ    D_META,         0x80            // byte 2 of a TX meta descriptor
        // sizes
        .equ    AQ_COUNT,       2
        .equ    TX_COUNT,       32              // first choice of TX ring size
        .equ    TX_MAX,         256             // largest the ladder tries
        .equ    RX_COUNT,       128
        .equ    BUF_SIZE,       2048
        .equ    LLQ_ENTRY,      128             // 2 descriptors + 96 bytes of packet
        .equ    LLQ_INLINE,     96
        .equ    ADMIN_WAIT_NS,  5000000000
        .equ    RESET_WAIT_NS,  5000000000

        // driver state (g_ena)
        .equ    E_AQ,           0
        .equ    E_ACQ,          8
        .equ    E_AQ_PROD,      16
        .equ    E_ACQ_CONS,     24
        .equ    E_ACQ_PHASE,    32
        .equ    E_FEATURES,     40
        .equ    E_LLQ,          48              // LLQ entries in device memory, or 0
        .equ    E_TX_SQ,        56              // TX descriptors (host mode) / one bounce entry (LLQ)
        .equ    E_TX_CQ,        64
        .equ    E_TX_DB,        72
        .equ    E_TX_PROD,      80
        .equ    E_TX_CONS,      88
        .equ    E_TX_SQ_PHASE,  96
        .equ    E_TX_CQ_PHASE,  104
        .equ    E_TX_CQ_MASK,   112
        .equ    E_TX_FILL,      120
        .equ    E_TX_BUFS,      128
        .equ    E_RX_SQ,        136
        .equ    E_RX_CQ,        144
        .equ    E_RX_DB,        152
        .equ    E_RX_PROD,      160
        .equ    E_RX_CONS,      168
        .equ    E_RX_SQ_PHASE,  176
        .equ    E_RX_CQ_PHASE,  184
        .equ    E_RX_CQ_MASK,   192
        .equ    E_RX_FILL,      200
        .equ    E_RX_BUFS,      208
        .equ    E_TX_N,         216             // TX ring size in use (power of two)
        .equ    E_TX_IDS,       224             // TX_MAX bytes
        .equ    E_RX_IDS,       480             // RX_COUNT * 2 bytes
        .equ    E_SIZE,         736

        .text
        .global ena_probe, ena_start, ena_tx, ena_rx, ena_mac, g_ena

// TRACE "text", reg: when trace=1, print "ena: text <hex>"
.macro  TRACE text, reg
        .pushsection .rodata
.Ltr\@: .asciz  "\text"
        .popsection
        mov     x1, \reg
        ADRL    x0, .Ltr\@
        bl      ena_trace
.endm
// FAIL "text", reg: always printed, then leave ena_start with 1
.macro  FAIL text, reg
        .pushsection .rodata
.Lfl\@: .asciz  "\text"
        .popsection
        mov     x1, \reg
        ADRL    x0, .Lfl\@
        b       .Lfail
.endm

ena_trace:
        LDG     x9, g_nic_trace
        cbz     x9, 1f
        b       ena_say
1:      ret
// ena_say(x0 = text, x1 = value): "ena: text 0x..."
ena_say:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, x1
        ADRL    x0, s_ena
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

// ----------------------------------------------------------------------------
// ena_probe(): NIC interface entry. -> 0 if an ENA function is up, 1 if
// there is none, 2 if one was found and could not be started (the reason is
// on the console).
// ----------------------------------------------------------------------------
        .type ena_probe, %function
ena_probe:
        ENTER
        mov     w0, #0x1D0F
        ADRL    x1, ena_ids
        bl      pci_find
        cbnz    x0, 1f
        mov     x0, #1
        b       9f
1:      mov     x19, x0
        bl      pci_bdf
        mov     x20, x0
        ADRL    x0, s_found
        mov     x1, x20
        bl      ena_say
        ldr     w1, [x19]
        TRACE   "vendor/device", x1
        mov     x0, x19
        bl      pci_enable
        mov     x0, x19                         // register BAR (BAR 0)
        mov     w1, #0
        mov     w2, #0
        bl      pci_bar_fix
        mov     x21, x0
        mov     x0, x19                         // on-device memory BAR (BAR 2), for LLQ
        mov     w1, #2
        mov     w2, #1
        bl      pci_bar_fix
        mov     x22, x0
        ADRL    x0, s_regs
        mov     x1, x21
        bl      ena_say
        ADRL    x0, s_mem
        mov     x1, x22
        bl      ena_say
        cbnz    x21, 2f
        ADRL    x0, s_nobar
        mov     x1, #0
        bl      ena_say
        mov     x0, #2
        b       9f
2:      mov     x0, x19
        bl      pci_enable
        mov     x0, x20                         // DMA must reach our memory
        bl      smmu_bypass
        mov     x0, x21
        mov     x1, x22
        mov     x2, x20
        bl      ena_start
        cbz     x0, 9f
        mov     x0, #2
9:      LEAVE
        .size ena_probe, . - ena_probe

// ----------------------------------------------------------------------------
// Admin queue. A command is 64 bytes, a completion 64 bytes ([admin]
// ena_admin_aq_entry / ena_admin_acq_entry): header {u8 id, u8, u8 opcode,
// u8 flags} / {u8 id, u8, u8 status, u8 flags, u16 ext status, u16 sq head}.
// Bit 0 of each flags byte is the phase bit that marks a slot as written.
//
// ena_cmd_new() -> x0 = next command slot, zeroed after the header, id set.
// x19 = g_ena in all of these.
// ----------------------------------------------------------------------------
ena_cmd_new:
        ldr     x9, [x19, #E_AQ_PROD]
        and     x10, x9, #AQ_COUNT - 1
        ldr     x0, [x19, #E_AQ]
        add     x0, x0, x10, lsl #6
        strb    w9, [x0]                        // command id = producer count
        strb    wzr, [x0, #1]
        strb    wzr, [x0, #2]
        str     wzr, [x0, #4]
        stp     xzr, xzr, [x0, #8]
        stp     xzr, xzr, [x0, #24]
        stp     xzr, xzr, [x0, #40]
        str     xzr, [x0, #56]
        add     x9, x9, #1
        str     x9, [x19, #E_AQ_PROD]
        ret

// ena_cmd_run(x0 = command) -> x0 = completion, or 0 (reason printed)
        .type ena_cmd_run, %function
ena_cmd_run:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        mov     x20, x0
        ldr     x9, [x19, #E_ACQ_CONS]
        and     x10, x9, #AQ_COUNT - 1
        ldr     x21, [x19, #E_ACQ]
        add     x21, x21, x10, lsl #6           // where the answer will appear
        ldrb    w9, [x20, #3]
        eor     w9, w9, #D_PHASE                // hand the slot to the device
        dmb     ish
        strb    w9, [x20, #3]
        dmb     ish
        LDG     x9, g_nic_trace
        cbz     x9, 0f
        ADRL    x0, s_d_cmd
        mov     x1, x20
        bl      ena_dump
0:      mov     w0, #R_AQ_DB
        ldr     x1, [x19, #E_AQ_PROD]
        bl      ena_wr32
        bl      plat_clock_ns
        ldr     x22, =ADMIN_WAIT_NS
        add     x22, x0, x22
1:      dmb     ish
        ldrb    w9, [x21, #3]
        ldr     x10, [x19, #E_ACQ_PHASE]
        eor     w9, w9, w10
        tbz     w9, #0, 2f
        bl      plat_clock_ns
        cmp     x0, x22
        b.lo    1b
        mov     w0, #R_DEV_STS
        bl      ena_rd32
        mov     x1, x0
        ADRL    x0, s_admin_to
        bl      ena_say
        mov     x0, #0
        b       9f
2:      ldr     x9, [x19, #E_ACQ_CONS]
        add     x9, x9, #1
        str     x9, [x19, #E_ACQ_CONS]
        tst     x9, #AQ_COUNT - 1
        b.ne    3f
        ldr     x10, [x19, #E_ACQ_PHASE]
        eor     x10, x10, #1
        str     x10, [x19, #E_ACQ_PHASE]
3:      LDG     x9, g_nic_trace
        cbz     x9, 30f
        ADRL    x0, s_d_rsp
        mov     x1, x21
        bl      ena_dump
30:     ldrb    w9, [x21]
        ldrb    w10, [x20]
        cmp     w9, w10
        b.ne    4f
        ldrb    w9, [x21, #2]
        cbnz    w9, 4f
        mov     x0, x21
        b       9f
4:      ldrb    w1, [x21, #2]                   // status: 1 no resources, 2 bad opcode,
        ADRL    x0, s_admin_bad                 // 3 unsupported opcode, 4 malformed, 5 illegal
        bl      ena_say                         // parameter (see extended status), 6 unknown, 7 busy
        LDG     x9, g_nic_trace
        cbnz    x9, 41f                         // (already dumped when tracing)
        ADRL    x0, s_d_cmd
        mov     x1, x20
        bl      ena_dump
        ADRL    x0, s_d_rsp
        mov     x1, x21
        bl      ena_dump
41:     mov     x0, #0
9:      ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
        .size ena_cmd_run, . - ena_cmd_run
        .ltorg

// ena_dump(x0 = label, x1 = 64 bytes): "ena: label" and the bytes in hex,
// 32 per line, in memory order
ena_dump:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        str     x22, [sp, #32]
        mov     x20, x0
        mov     x21, x1
        ADRL    x0, s_ena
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

// ena_page(x0 = bytes) -> zeroed, page-aligned block or 0
ena_page:
        b       plat_alloc

// ena_wait_reset(w0 = wanted value of the reset-in-progress bit) -> 0, or 1
// after RESET_WAIT_NS
ena_wait_reset:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        mov     w20, w0
        bl      plat_clock_ns
        ldr     x21, =RESET_WAIT_NS
        add     x21, x0, x21
1:      mov     w0, #R_DEV_STS
        bl      ena_rd32
        and     w9, w0, #STS_RESET_IN_PROGRESS
        cmp     w9, w20
        b.eq    2f
        bl      plat_clock_ns
        cmp     x0, x21
        b.lo    1b
        mov     x0, #1
        b       3f
2:      mov     x0, #0
3:      ldp     x20, x21, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .ltorg

// ----------------------------------------------------------------------------
// ena_start(x0 = register BAR, x1 = memory BAR or 0, x2 = PCI bus/dev/fn)
//   -> 0 when the card can send and receive, 1 otherwise (reason printed)
// ----------------------------------------------------------------------------
        .type ena_start, %function
ena_start:
        ENTER
        ADRL    x19, g_ena
        mov     x20, x0
        mov     x21, x1
        mov     x22, x2
        mov     x0, x19
        mov     w1, #0
        mov     x2, #E_SIZE
        bl      k_memset
        STG     x20, g_ena_regs
        STG     x21, g_ena_mem
        mov     w0, #R_VERSION
        bl      ena_rd32
        TRACE   "version register", x0
        mov     w0, #R_CTRL_VERSION
        bl      ena_rd32
        TRACE   "controller version", x0
        mov     w0, #R_CAPS
        bl      ena_rd32
        TRACE   "capabilities", x0
        mov     w0, #R_DEV_STS
        bl      ena_rd32
        TRACE   "device status", x0

        // ---- reset: set the bit, wait for "in progress", clear, wait for done ----
        mov     w0, #R_DEV_CTL
        mov     w1, #1
        bl      ena_wr32
        mov     w0, #STS_RESET_IN_PROGRESS
        bl      ena_wait_reset
        cbz     x0, 1f
        mov     w0, #R_DEV_STS
        bl      ena_rd32
        FAIL    "FAILED: reset did not start, device status", x0
1:      mov     w0, #R_DEV_CTL
        mov     w1, #0
        bl      ena_wr32
        mov     w0, #0
        bl      ena_wait_reset
        cbz     x0, 2f
        mov     w0, #R_DEV_STS
        bl      ena_rd32
        FAIL    "FAILED: reset did not finish, device status", x0
2:      mov     w0, #R_DEV_STS
        bl      ena_rd32
        TRACE   "reset done, device status", x0

        // ---- admin queues ----
        mov     x0, #4096
        bl      ena_page
        cbz     x0, .Lnomem
        str     x0, [x19, #E_ACQ]
        mov     x23, x0
        mov     x0, #4096
        bl      ena_page
        cbz     x0, .Lnomem
        str     x0, [x19, #E_AQ]
        mov     x24, x0
        mov     x9, #1
        str     x9, [x19, #E_ACQ_PHASE]
        mov     w0, #R_ACQ_BASE_LO
        mov     w1, w23
        bl      ena_wr32
        mov     w0, #R_ACQ_BASE_HI
        lsr     x1, x23, #32
        bl      ena_wr32
        mov     w0, #R_ACQ_CAPS
        ldr     w1, =(64 << 16) | AQ_COUNT
        bl      ena_wr32
        mov     w0, #R_AQ_BASE_LO
        mov     w1, w24
        bl      ena_wr32
        mov     w0, #R_AQ_BASE_HI
        lsr     x1, x24, #32
        bl      ena_wr32
        mov     w0, #R_AQ_CAPS
        ldr     w1, =(64 << 16) | AQ_COUNT
        bl      ena_wr32
        mov     w0, #R_INTR_MASK                // admin completions are polled
        mov     w1, #1
        bl      ena_wr32
        TRACE   "admin queue", x24
        TRACE   "admin completion queue", x23

        // ---- async event queue: present, every group disabled ----
        mov     x0, #4096
        bl      ena_page
        cbz     x0, .Lnomem
        mov     x23, x0
        mov     w0, #R_AENQ_BASE_LO
        mov     w1, w23
        bl      ena_wr32
        mov     w0, #R_AENQ_BASE_HI
        lsr     x1, x23, #32
        bl      ena_wr32
        mov     w0, #R_AENQ_CAPS
        ldr     w1, =(64 << 16) | AQ_COUNT
        bl      ena_wr32
        bl      ena_cmd_new                     // SET_FEATURE AENQ_CONFIG, enabled groups = 0
        mov     w9, #OP_SET_FEATURE
        strb    w9, [x0, #2]
        mov     w9, #FEAT_AENQ_CONFIG
        strb    w9, [x0, #17]
        bl      ena_cmd_run
        cbnz    x0, 3f
        FAIL    "FAILED: disabling async events", xzr
3:
        // ---- host info ([admin] ena_admin_host_info) ----
        mov     x0, #4096
        bl      ena_page
        cbz     x0, .Lnomem
        mov     x23, x0
        mov     w9, #OS_TYPE
        str     w9, [x23, #0]                   // os_type
        ADRL    x1, s_host_name
        add     x0, x23, #4                     // os_dist_str[128]
        mov     x2, #16
        bl      k_memcpy
        mov     w9, #DRIVER_VERSION
        str     w9, [x23, #172]                 // driver_version
        mov     w9, #SPEC_2_0
        strh    w9, [x23, #184]                 // ena_spec_version
        strh    w22, [x23, #186]                // bdf
        bl      plat_ncpus
        strh    w0, [x23, #188]                 // num_cpus
        bl      ena_cmd_new                     // SET_FEATURE HOST_ATTR_CONFIG
        mov     w9, #OP_SET_FEATURE
        strb    w9, [x0, #2]
        mov     w9, #FEAT_HOST_ATTR
        strb    w9, [x0, #17]
        str     x23, [x0, #20]                  // os_info_ba
        bl      ena_cmd_run
        cbnz    x0, 4f
        FAIL    "FAILED: host attributes", xzr
4:
        // ---- device attributes: MAC, feature bits ----
        bl      ena_cmd_new
        mov     w9, #OP_GET_FEATURE
        strb    w9, [x0, #2]
        mov     w9, #FEAT_DEVICE_ATTRIBUTES
        strb    w9, [x0, #17]
        bl      ena_cmd_run
        cbnz    x0, 5f
        FAIL    "FAILED: device attributes", xzr
5:      mov     x23, x0
        ldr     w9, [x23, #16]                  // supported_features
        str     x9, [x19, #E_FEATURES]
        ADRL    x10, ena_mac
        ldr     w11, [x23, #32]                 // mac_addr
        ldrh    w12, [x23, #36]
        str     w11, [x10]
        strh    w12, [x10, #4]
        TRACE   "supported features", x9
        ldr     w1, [x23, #40]
        TRACE   "maximum MTU", x1
        ldr     w1, [x23, #12]
        TRACE   "device version", x1

        // ---- queue limits: asked for and printed, not acted on (the ladder
        // below finds a size that works). [admin] MAX_QUEUES_EXT needs
        // feature_version 1 in the command; older devices have MAX_QUEUES_NUM.
        bl      ena_cmd_new
        mov     w9, #OP_GET_FEATURE
        strb    w9, [x0, #2]
        mov     w9, #FEAT_MAX_QUEUES_NUM
        ldr     x10, [x19, #E_FEATURES]
        tbz     x10, #FEAT_MAX_QUEUES_EXT, 51f
        mov     w9, #FEAT_MAX_QUEUES_EXT
        mov     w10, #1
        strb    w10, [x0, #18]                  // feature_version
51:     strb    w9, [x0, #17]
        bl      ena_cmd_run
        cbz     x0, 52f
        mov     x23, x0
        ldr     x1, [x23, #12]                  // ext layout: u8 version at +8, fields from +12
        TRACE   "queue limits: TX SQ / TX CQ count (ext layout)", x1
        ldr     x1, [x23, #28]
        TRACE   "queue limits: max TX SQ / TX CQ depth (ext layout)", x1
        ldr     x1, [x23, #36]
        TRACE   "queue limits: max RX SQ / RX CQ depth (ext layout)", x1
52:

        // ---- low-latency TX queue, if offered ----
        cbz     x21, .Lhost
        ldr     x9, [x19, #E_FEATURES]
        tbz     x9, #FEAT_LLQ, .Lhost
        bl      ena_cmd_new
        mov     w9, #OP_GET_FEATURE
        strb    w9, [x0, #2]
        mov     w9, #FEAT_LLQ
        strb    w9, [x0, #17]
        bl      ena_cmd_run
        cbz     x0, .Lhost
        mov     x23, x0                         // [admin] ena_admin_feature_llq_desc at +8
        ldr     x1, [x23, #8]
        TRACE   "LLQ queues / depth", x1
        ldr     x1, [x23, #16]
        TRACE   "LLQ header location / entry size (supported, enabled)", x1
        ldr     x1, [x23, #24]
        TRACE   "LLQ descriptors before header / stride (supported, enabled)", x1
        ldr     w1, [x23, #36]
        TRACE   "LLQ acceleration flags, max burst", x1
        ldr     w9, [x23, #8]                   // max_llq_num
        cbz     w9, .Lhost
        ldrh    w9, [x23, #16]                  // header location: inline (bit 0)
        tbz     w9, #0, .Lhost
        ldrh    w9, [x23, #20]                  // entry size: 128 bytes (bit 0)
        tbz     w9, #0, .Lhost
        ldrh    w9, [x23, #24]                  // descriptors before header: 2 (bit 1)
        tbz     w9, #1, .Lhost
        ldrh    w24, [x23, #28]                 // stride: lowest supported option
        neg     w9, w24
        and     w24, w24, w9
        ldrh    w25, [x23, #36]                 // acceleration modes: enable what is supported
        bl      ena_cmd_new
        mov     w9, #OP_SET_FEATURE
        strb    w9, [x0, #2]
        mov     w9, #FEAT_LLQ
        strb    w9, [x0, #17]
        mov     w9, #1
        strh    w9, [x0, #20 + 10]              // header_location_ctrl_enabled = inline
        strh    w9, [x0, #20 + 14]              // entry_size_ctrl_enabled = 128
        mov     w9, #2
        strh    w9, [x0, #20 + 18]              // desc_num_before_header_enabled = 2
        strh    w24, [x0, #20 + 22]             // descriptors_stride_ctrl_enabled
        strh    w25, [x0, #20 + 28]             // accel_mode enabled_flags
        bl      ena_cmd_run
        cbz     x0, .Lhost
        mov     x26, #1                         // LLQ configured
        b       .Lqueues
.Lhost: mov     x26, #0
.Lqueues:
        TRACE   "TX queue in device memory (LLQ)", x26

        // ---- TX queue pair: the ladder ----
        mov     x0, #4096                       // completion queue: up to 256 entries of 8 bytes
        bl      ena_page
        cbz     x0, .Lnomem
        str     x0, [x19, #E_TX_CQ]
        mov     x0, #4096                       // host-mode descriptors (256 * 16), or the LLQ bounce entry
        bl      ena_page
        cbz     x0, .Lnomem
        str     x0, [x19, #E_TX_SQ]
        mov     x0, #TX_MAX * BUF_SIZE
        bl      ena_page
        cbz     x0, .Lnomem
        str     x0, [x19, #E_TX_BUFS]
        mov     x27, #0                         // rung
.Lrung: cmp     x27, #4
        b.lo    6f
        FAIL    "FAILED: create TX queue: no placement / size was accepted", xzr
6:      mov     x24, #TX_COUNT                  // rungs 0, 2: 32 entries; 1, 3: 256
        tbz     x27, #0, 61f
        mov     x24, #TX_MAX
61:     lsr     x25, x27, #1                    // rungs 0, 1: LLQ; 2, 3: host memory
        eor     x25, x25, #1                    // 1 = LLQ
        cbnz    x26, 62f
        cbnz    x25, .Lrung_next                // no LLQ configured: skip its rungs
62:     TRACE   "TX queue attempt: LLQ", x25
        TRACE   "TX queue attempt: entries", x24
        ldr     x1, [x19, #E_TX_CQ]
        mov     w0, #2                          // entry size in 32-bit words
        mov     w2, w24
        bl      ena_create_cq
        cbz     x0, .Lrung_next
        ldrh    w23, [x0, #8]                   // cq_idx
        ldrh    w9, [x0, #10]                   // cq_actual_depth
        sub     w10, w9, #1
        str     x10, [x19, #E_TX_CQ_MASK]
        cmp     w9, w24
        csel    w9, w9, w24, lo
        str     x9, [x19, #E_TX_FILL]
        mov     w0, #SQ_TX
        mov     w2, #POLICY_DEVICE
        mov     x1, #0                          // no host address for an LLQ
        cbnz    x25, 7f
        mov     w2, #POLICY_HOST
        ldr     x1, [x19, #E_TX_SQ]
7:      mov     w3, w23
        mov     w4, w24
        bl      ena_create_sq
        cbnz    x0, 8f
        bl      ena_cmd_new                     // give the completion queue back
        mov     w9, #OP_DESTROY_CQ
        strb    w9, [x0, #2]
        strh    w23, [x0, #4]
        bl      ena_cmd_run
.Lrung_next:
        add     x27, x27, #1
        b       .Lrung
8:      ldr     w9, [x0, #12]                   // sq_doorbell_offset
        str     x9, [x19, #E_TX_DB]
        str     x24, [x19, #E_TX_N]
        mov     x26, x25                        // what is in use
        cbz     x25, 9f
        ldr     w9, [x0, #16]                   // llq_descriptors_offset
        add     x9, x21, x9
        str     x9, [x19, #E_LLQ]
9:      mov     x9, #1
        str     x9, [x19, #E_TX_CQ_PHASE]
        str     x9, [x19, #E_TX_SQ_PHASE]
        add     x9, x19, #E_TX_IDS
        mov     x10, #0
10:     strb    w10, [x9, x10]
        add     x10, x10, #1
        cmp     x10, x24
        b.lo    10b
        TRACE   "TX queue created: entries", x24
        TRACE   "TX queue created: LLQ", x26

        // ---- RX completion queue, RX submission queue ----
        mov     x0, #4096                       // 128 entries of 16 bytes
        bl      ena_page
        cbz     x0, .Lnomem
        str     x0, [x19, #E_RX_CQ]
        mov     x1, x0
        mov     w0, #4
        mov     w2, #RX_COUNT
        bl      ena_create_cq
        cbnz    x0, 11f
        FAIL    "FAILED: create RX completion queue", xzr
11:     ldrh    w23, [x0, #8]
        ldrh    w9, [x0, #10]
        sub     w10, w9, #1
        str     x10, [x19, #E_RX_CQ_MASK]
        mov     w10, #RX_COUNT
        cmp     w9, w10
        csel    w9, w9, w10, lo
        str     x9, [x19, #E_RX_FILL]
        mov     x9, #1
        str     x9, [x19, #E_RX_CQ_PHASE]
        str     x9, [x19, #E_RX_SQ_PHASE]
        mov     x0, #4096
        bl      ena_page
        cbz     x0, .Lnomem
        str     x0, [x19, #E_RX_SQ]
        mov     x1, x0
        mov     w0, #SQ_RX
        mov     w2, #POLICY_HOST
        mov     w3, w23
        mov     w4, #RX_COUNT
        bl      ena_create_sq
        cbnz    x0, 12f
        FAIL    "FAILED: create RX queue", xzr
12:     ldr     w9, [x0, #12]
        str     x9, [x19, #E_RX_DB]
        mov     x0, #RX_COUNT * BUF_SIZE
        bl      ena_page
        cbz     x0, .Lnomem
        str     x0, [x19, #E_RX_BUFS]
        add     x9, x19, #E_RX_IDS
        mov     x10, #0
13:     strh    w10, [x9, x10, lsl #1]
        add     x10, x10, #1
        cmp     x10, #RX_COUNT
        b.lo    13b
        bl      ena_refill
        // self-check summary, always printed
        ADRL    x0, s_up
        ldr     x1, [x19, #E_FEATURES]
        bl      ena_say
        ADRL    x0, s_llq
        mov     x1, x26
        bl      ena_say
        ADRL    x0, s_txn
        ldr     x1, [x19, #E_TX_N]
        bl      ena_say
        mov     w0, #R_DEV_STS
        bl      ena_rd32
        mov     x1, x0
        ADRL    x0, s_sts
        bl      ena_say
        mov     x0, #0
        b       .Lret
.Lnomem:
        ADRL    x0, s_nomem
        mov     x1, #0
.Lfail: bl      ena_say
        mov     x0, #1
.Lret:  LEAVE
        .size ena_start, . - ena_start
        .ltorg

// ena_create_cq(w0 = entry size in 32-bit words, x1 = memory, w2 = entries)
//   -> x0 = completion or 0.  [admin] ena_admin_aq_create_cq_cmd:
//   +4 cq_caps_1 (bit 5: interrupt mode), +5 cq_caps_2 (entry size in words),
//   +6 u16 cq_depth, +8 u32 msix_vector, +12 cq_ba
ena_create_cq:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        str     x22, [sp, #32]
        mov     w20, w0
        mov     x21, x1
        mov     w22, w2
        bl      ena_cmd_new
        mov     w9, #OP_CREATE_CQ
        strb    w9, [x0, #2]
        strb    w20, [x0, #5]
        strh    w22, [x0, #6]
        mov     w9, #-1                         // no MSI-X vector
        str     w9, [x0, #8]
        str     x21, [x0, #12]
        bl      ena_cmd_run
        ldp     x20, x21, [sp, #16]
        ldr     x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// ena_create_sq(w0 = direction, x1 = memory or 0, w2 = policy, w3 = cq id,
//               w4 = entries) -> x0 = completion or 0.
//   [admin] ena_admin_aq_create_sq_cmd: +4 sq_identity, +6 sq_caps_2,
//   +7 sq_caps_3, +8 u16 cq_idx, +10 u16 sq_depth, +12 sq_ba
ena_create_sq:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        str     x24, [sp, #48]
        mov     w20, w0
        mov     x21, x1
        mov     w22, w2
        mov     w23, w3
        mov     w24, w4
        bl      ena_cmd_new
        mov     w9, #OP_CREATE_SQ
        strb    w9, [x0, #2]
        strb    w20, [x0, #4]
        strh    w22, [x0, #6]
        strh    w23, [x0, #8]
        strh    w24, [x0, #10]
        str     x21, [x0, #12]
        bl      ena_cmd_run
        ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldr     x24, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret

// ----------------------------------------------------------------------------
// ena_refill: hand free receive buffers to the device.
// [io] ena_eth_io_rx_desc: u16 length, u8, u8 ctrl, u16 req_id, u16,
// u32 buff_addr_lo, u16 buff_addr_hi, u16. x19 = g_ena.
// ----------------------------------------------------------------------------
ena_refill:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     w15, #0                         // descriptors written
1:      ldr     x9, [x19, #E_RX_PROD]
        ldr     x10, [x19, #E_RX_CONS]
        sub     x11, x9, x10
        ldr     x12, [x19, #E_RX_FILL]
        cmp     x11, x12
        b.hs    3f
        and     x10, x9, #RX_COUNT - 1          // slot
        add     x11, x19, #E_RX_IDS
        ldrh    w12, [x11, x10, lsl #1]         // buffer id
        ldr     x13, [x19, #E_RX_SQ]
        add     x13, x13, x10, lsl #4
        ldr     x14, [x19, #E_RX_BUFS]
        add     x14, x14, x12, lsl #11
        mov     w11, #BUF_SIZE
        strh    w11, [x13, #0]
        strb    wzr, [x13, #2]
        strh    w12, [x13, #4]
        strh    wzr, [x13, #6]
        str     w14, [x13, #8]
        lsr     x14, x14, #32
        str     w14, [x13, #12]
        ldr     x11, [x19, #E_RX_SQ_PHASE]
        mov     w14, #(D_FIRST | D_LAST | D_CPL)
        orr     w14, w14, w11
        dmb     ish
        strb    w14, [x13, #3]
        add     x9, x9, #1
        str     x9, [x19, #E_RX_PROD]
        tst     x9, #RX_COUNT - 1
        b.ne    2f
        eor     x11, x11, #1
        str     x11, [x19, #E_RX_SQ_PHASE]
2:      add     w15, w15, #1
        b       1b
3:      cbz     w15, 4f
        dmb     ish
        ldr     x0, [x19, #E_RX_DB]
        ldr     x1, [x19, #E_RX_PROD]
        bl      ena_wr32
4:      ldp     x29, x30, [sp], #16
        ret

// ----------------------------------------------------------------------------
// ena_rx(x0 = buffer) -> x0 = frame length, 0 if none.
// [io] ena_eth_io_rx_cdesc_base: u32 status (bit 24 phase, 26 first, 27 last),
// u16 length, u16 req_id, ... (16 bytes)
// ----------------------------------------------------------------------------
        .type ena_rx, %function
ena_rx:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADRL    x19, g_ena
        mov     x20, x0
        mov     x21, #0
        ldr     x9, [x19, #E_RX_CONS]
        ldr     x10, [x19, #E_RX_PROD]
        cmp     x9, x10
        b.eq    9f
        ldr     x10, [x19, #E_RX_CQ_MASK]
        and     x11, x9, x10
        ldr     x12, [x19, #E_RX_CQ]
        add     x12, x12, x11, lsl #4
        dmb     ish
        ldrb    w13, [x12, #3]
        ldr     x14, [x19, #E_RX_CQ_PHASE]
        eor     w15, w13, w14
        tbnz    w15, #0, 9f                     // not written yet
        add     x9, x9, #1
        str     x9, [x19, #E_RX_CONS]
        tst     x9, x10
        b.ne    1f
        eor     x14, x14, #1
        str     x14, [x19, #E_RX_CQ_PHASE]
1:      ldrh    w22, [x12, #6]                  // buffer id
        and     w22, w22, #RX_COUNT - 1
        add     x14, x19, #E_RX_IDS
        and     x11, x11, #RX_COUNT - 1
        strh    w22, [x14, x11, lsl #1]         // the id is free again
        ldrh    w21, [x12, #4]                  // length
        and     w13, w13, #(D_FIRST | D_LAST)   // a frame in one buffer only
        cmp     w13, #(D_FIRST | D_LAST)
        b.ne    2f
        cmp     w21, #BUF_SIZE
        b.hi    2f
        mov     x0, x20
        ldr     x1, [x19, #E_RX_BUFS]
        add     x1, x1, x22, lsl #11
        mov     x2, x21
        bl      k_memcpy
        b       3f
2:      mov     x21, #0                         // split or oversized: dropped
3:      bl      ena_refill
9:      mov     x0, x21
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
        .size ena_rx, . - ena_rx

// ----------------------------------------------------------------------------
// ena_tx(x0 = frame, x1 = length) -> x0 = 0 queued, 1 dropped (queue full).
// [io] ena_eth_io_tx_desc: u32 len_ctrl (15:0 length, 24 phase, 26 first,
// 27 last, 28 completion wanted), u32 meta_ctrl (4 DF, 31:22 request id),
// u32 buff_addr_lo, u32 (15:0 buff_addr_hi, 31:24 header_length).
// Host mode: one descriptor. LLQ: a 128-byte entry {meta descriptor,
// descriptor, first 96 bytes of the frame} written to device memory; the
// descriptor covers what is left of the frame ([ipxe] ena_transmit).
// ----------------------------------------------------------------------------
        .type ena_tx, %function
ena_tx:
        ENTER
        ADRL    x19, g_ena
        mov     x20, x0
        mov     x21, x1
        cmp     x21, #BUF_SIZE
        b.hi    .Ltx_drop
        bl      ena_tx_done
        ldr     x22, [x19, #E_TX_PROD]
        ldr     x9, [x19, #E_TX_CONS]
        sub     x9, x22, x9
        ldr     x10, [x19, #E_TX_FILL]
        cmp     x9, x10
        b.hs    .Ltx_drop
        ldr     x9, [x19, #E_TX_N]
        sub     x9, x9, #1
        and     x23, x22, x9                    // slot
        add     x9, x19, #E_TX_IDS
        ldrb    w24, [x9, x23]                  // buffer id
        ldr     x25, [x19, #E_TX_BUFS]
        add     x25, x25, x24, lsl #11
        mov     x0, x25
        mov     x1, x20
        mov     x2, x21
        bl      k_memcpy
        ldr     x26, [x19, #E_TX_SQ_PHASE]
        ldr     x27, [x19, #E_LLQ]
        ldr     x28, [x19, #E_TX_SQ]
        cbnz    x27, .Ltx_llq
        add     x28, x28, x23, lsl #4           // host memory: descriptor in the ring
        mov     x0, x28
        mov     x1, x25
        mov     x2, x21
        mov     w3, #(D_FIRST | D_LAST | D_CPL)
        orr     w3, w3, w26
        mov     w4, w24
        mov     w5, #0
        bl      ena_tx_desc
        b       .Ltx_ring
.Ltx_llq:
        stp     xzr, xzr, [x28]                 // meta descriptor: no information
        mov     w9, #D_META
        strb    w9, [x28, #2]
        mov     w9, #D_FIRST
        orr     w9, w9, w26
        strb    w9, [x28, #3]
        mov     x9, #LLQ_INLINE
        cmp     x21, x9
        csel    x20, x21, x9, lo                // bytes carried in the entry
        add     x0, x28, #32
        mov     x1, x25
        mov     x2, x20
        bl      k_memcpy
        add     x0, x28, #16
        add     x1, x25, x20
        sub     x2, x21, x20
        mov     w3, #(D_LAST | D_CPL)
        orr     w3, w3, w26
        mov     w4, w24
        mov     w5, w20
        bl      ena_tx_desc
        add     x0, x27, x23, lsl #7            // entry in device memory
        mov     x1, x28
        bl      ena_llq_put
.Ltx_ring:
        add     x22, x22, #1
        str     x22, [x19, #E_TX_PROD]
        ldr     x9, [x19, #E_TX_N]
        sub     x9, x9, #1
        tst     x22, x9
        b.ne    1f
        eor     x26, x26, #1
        str     x26, [x19, #E_TX_SQ_PHASE]
1:      dmb     ish
        ldr     x0, [x19, #E_TX_DB]
        mov     x1, x22
        bl      ena_wr32
        mov     x0, #0
        b       .Ltx_ret
.Ltx_drop:
        mov     x0, #1
.Ltx_ret:
        LEAVE
        .size ena_tx, . - ena_tx

// ena_tx_desc(x0 = descriptor, x1 = data address, x2 = length, w3 = flag
// byte, w4 = request id, w5 = header_length). The flag byte is written last.
ena_tx_desc:
        strh    w2, [x0, #0]
        strb    wzr, [x0, #2]
        lsl     w9, w4, #22                     // req_id_lo
        orr     w9, w9, #(1 << 4)               // DF, as the stack sets it in every IPv4 header
        str     w9, [x0, #4]
        str     w1, [x0, #8]
        lsr     x9, x1, #32
        and     w9, w9, #0xFFFF
        orr     w9, w9, w5, lsl #24
        str     w9, [x0, #12]
        dmb     ish
        strb    w3, [x0, #3]
        dmb     ish
        ret

// ena_tx_done: collect TX completions ([io] ena_eth_io_tx_cdesc: u16 req_id,
// u8 status, u8 flags (bit 0 phase), u16 sub_qid, u16 sq_head_idx).
ena_tx_done:
1:      ldr     x9, [x19, #E_TX_CONS]
        ldr     x10, [x19, #E_TX_PROD]
        cmp     x9, x10
        b.eq    3f
        ldr     x10, [x19, #E_TX_CQ_MASK]
        and     x11, x9, x10
        ldr     x12, [x19, #E_TX_CQ]
        add     x12, x12, x11, lsl #3
        dmb     ish
        ldrb    w13, [x12, #3]
        ldr     x14, [x19, #E_TX_CQ_PHASE]
        eor     w13, w13, w14
        tbnz    w13, #0, 3f
        add     x9, x9, #1
        str     x9, [x19, #E_TX_CONS]
        tst     x9, x10
        b.ne    2f
        eor     x14, x14, #1
        str     x14, [x19, #E_TX_CQ_PHASE]
2:      ldrh    w13, [x12]                      // request id = buffer id
        ldr     x15, [x19, #E_TX_N]
        sub     x15, x15, #1
        and     w13, w13, w15
        add     x14, x19, #E_TX_IDS
        and     x11, x11, x15
        strb    w13, [x14, x11]
        b       1b
3:      ret

        .section .rodata
        .balign 2
ena_ids:        .short 0xEC20, 0xEC21, 0        // ENA VF, ENA VF with LLQ
s_ena:          .asciz "ena: "
s_sp:           .asciz " "
s_nl:           .asciz "\n"
s_found:        .asciz "PCI function (bus/dev/fn)"
s_regs:         .asciz "register BAR"
s_mem:          .asciz "memory BAR (LLQ)"
s_nobar:        .asciz "FAILED: no register BAR and no bridge window to place it in"
s_admin_to:     .asciz "FAILED: admin command timed out, device status"
s_admin_bad:    .asciz "admin command refused, status"
s_nomem:        .asciz "FAILED: out of memory"
s_up:           .asciz "up, link assumed up (no link query without events), features"
s_llq:          .asciz "TX in device memory (LLQ)"
s_txn:          .asciz "TX ring entries"
s_d_cmd:        .asciz "admin command"
s_d_rsp:        .asciz "admin completion"
s_nl_indent:    .asciz "\n  "
s_sts:          .asciz "device status"
s_host_name:    .ascii "llm.asm\0\0\0\0\0\0\0\0\0"

        .bss
        .balign 16
ena_mac:        .skip 8
g_ena:          .skip E_SIZE
