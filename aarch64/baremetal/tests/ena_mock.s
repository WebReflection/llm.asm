// ============================================================================
// ena_mock.s -- off-hardware test of platform/ena.s (Linux user program, run
// under qemu-aarch64 or natively; driven by ena_test.py).
//
// The driver object is linked unchanged. This file replaces its three MMIO
// entry points (ena_rd32, ena_wr32, ena_llq_put) with a small model of the
// device: it answers admin commands, completes transmitted packets and
// delivers received ones, following the descriptor formats of Linux's
// ena_admin_defs.h / ena_eth_io_defs.h. Everything the driver hands to the
// "device" is written to stdout as records {u32 type, u32 length, bytes}
// for the Python side to check field by field.
//
// The model refuses a CREATE_SQ the way the real device was seen to (first
// EC2 run: placement 2 in sq_caps_2 -> status 6), and checks the other fields
// a queue creation depends on. An earlier version accepted any placement
// value, which is how that bug passed this test.
//
//   argv[1]: host      the device offers no LLQ
//            llq       it does (answers as a c7g.xlarge did)
//            llq256    LLQ, but TX queues under 256 entries are refused
//            llqhost   LLQ offered, every LLQ queue refused: host memory
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .equ    SYS_write,      64
        .equ    SYS_exit,       93
        .equ    LOG_SIZE,       16 * 1048576
        .equ    HEAP_SIZE,      2 * 1048576
        .equ    REC_REG,        1               // register write: u32 offset, u32 value
        .equ    REC_ADMIN,      2               // 64-byte admin command
        .equ    REC_TX,         3               // host mode: 16-byte descriptor, then the data it points at
        .equ    REC_LLQ,        4               // 128-byte entry, then the data its descriptor points at
        .equ    REC_RXDESC,     5               // 16-byte RX descriptor
        .equ    REC_RXFRAME,    6               // frame returned by ena_rx
        .equ    REC_RESULT,     7               // u32 what, u32 value
        .equ    REC_SENT,       8               // frame handed to ena_tx
        .equ    REC_INJECT,     9               // frame the device received from the wire
        .equ    DB_TX,          0x200
        .equ    DB_RX,          0x204
        .equ    LLQ_OFFSET,     0x1000

        .text
        .global _start
        .global ena_rd32, ena_wr32, ena_llq_put, g_ena_regs, g_ena_mem
        .global plat_alloc, plat_clock_ns, plat_ncpus, kputs, kputx, kputu, kputc, g_nic_trace
        .global pci_find, pci_bdf, pci_enable, pci_bar_fix, smmu_bypass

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
// rec2(w0 = type, w1 = a, w2 = b): a two-word record
rec2:   LDG     x9, m_logp
        mov     w10, #8
        stp     w0, w10, [x9], #8
        stp     w1, w2, [x9], #8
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
plat_ncpus:
        mov     x0, #4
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
pci_find:
        mov     x0, #0
        ret
pci_bdf:
pci_enable:
pci_bar_fix:
smmu_bypass:
        ret

// ---- device model ------------------------------------------------------------
ena_rd32:
        cmp     w0, #0x58                       // device status
        b.ne    1f
        LDG     w0, m_sts
        ret
1:      cmp     w0, #0x00
        b.ne    2f
        mov     w0, #0x0200                     // version 2.0
        ret
2:      mov     w0, #0
        ret

// ena_llq_put(x0 = device memory, x1 = entry): keep it for the TX doorbell
ena_llq_put:
        mov     x9, #16
1:      ldr     x10, [x1], #8
        str     x10, [x0], #8
        subs    x9, x9, #1
        b.ne    1b
        ret

        .type ena_wr32, %function
ena_wr32:
        ENTER
        mov     w19, w0
        mov     w20, w1
        mov     w0, #REC_REG
        mov     w1, w19
        mov     w2, w20
        bl      rec2
        cmp     w19, #0x54                      // device control: reset
        b.ne    1f
        mov     w9, #0x09                       // ready + reset in progress
        tbnz    w20, #0, 0f
        mov     w9, #0x01
0:      STG     w9, m_sts
        b       .Lw_ret
1:      ADRL    x21, m_aq
        cmp     w19, #0x10
        b.ne    2f
        str     w20, [x21, #0]
        b       .Lw_ret
2:      cmp     w19, #0x14
        b.ne    3f
        str     w20, [x21, #4]
        b       .Lw_ret
3:      cmp     w19, #0x20
        b.ne    4f
        str     w20, [x21, #8]
        b       .Lw_ret
4:      cmp     w19, #0x24
        b.ne    5f
        str     w20, [x21, #12]
        b       .Lw_ret
5:      cmp     w19, #0x2C
        b.eq    .Ladmin
        cmp     w19, #DB_TX
        b.eq    .Ltx
        cmp     w19, #DB_RX
        b.ne    .Lw_ret
        // ---- RX doorbell: log the descriptors posted since the last one ----
        LDG     x22, m_rx_posted
6:      cmp     w22, w20
        b.eq    7f
        LDG     x9, m_rxsq
        and     x10, x22, #127
        add     x1, x9, x10, lsl #4
        mov     w0, #REC_RXDESC
        mov     x2, #16
        bl      rec
        add     x22, x22, #1
        b       6b
7:      STG     x22, m_rx_posted
        b       .Lw_ret

        // ---- TX doorbell ----
.Ltx:   LDG     x22, m_tx_head
8:      cmp     w22, w20
        b.eq    11f
        LDG     x9, m_txn
        sub     x9, x9, #1
        and     x23, x22, x9
        LDG     x9, m_txpol
        cmp     x9, #3
        b.ne    9f
        ADRL    x24, m_devmem                   // LLQ entry in "device memory"
        add     x24, x24, #LLQ_OFFSET
        add     x24, x24, x23, lsl #7
        mov     w0, #REC_LLQ
        mov     x1, x24
        mov     x2, #128
        bl      rec
        add     x24, x24, #16                   // its buffer descriptor
        b       10f
9:      LDG     x24, m_txsq
        add     x24, x24, x23, lsl #4
        mov     w0, #REC_TX
        mov     x1, x24
        mov     x2, #16
        bl      rec
10:     ldr     w9, [x24, #8]                   // the data the descriptor points at
        ldrh    w10, [x24, #12]
        orr     x1, x9, x10, lsl #32
        ldrh    w2, [x24]
        mov     w0, #REC_TX
        bl      rec
        ldr     w25, [x24, #4]
        lsr     w25, w25, #22                   // request id
        ADRL    x9, m_pending                   // completion owed
        strh    w25, [x9, x23, lsl #1]
        add     x22, x22, #1
        b       8b
11:     STG     x22, m_tx_head
        LDG     x9, m_mode
        tbnz    x9, #1, .Lw_ret                 // completions held back
        bl      mock_complete_tx
        b       .Lw_ret

        // ---- admin doorbell: answer every new command ----
.Ladmin:
        LDG     x22, m_aq_head
12:     cmp     w22, w20
        b.eq    .Ladmin_done
        ldr     x9, [x21, #0]                   // admin queue
        and     x10, x22, #1
        add     x23, x9, x10, lsl #6            // command
        mov     w0, #REC_ADMIN
        mov     x1, x23
        mov     x2, #64
        bl      rec
        ldr     x9, [x21, #8]                   // completion queue
        LDG     x24, m_acq_tail
        and     x10, x24, #1
        add     x25, x9, x10, lsl #6            // completion
        stp     xzr, xzr, [x25]
        stp     xzr, xzr, [x25, #16]
        stp     xzr, xzr, [x25, #32]
        stp     xzr, xzr, [x25, #48]
        ldrb    w9, [x23]
        strb    w9, [x25]                       // same command id
        ldrb    w26, [x23, #2]                  // opcode
        ldrb    w27, [x23, #17]                 // feature id
        cmp     w26, #8                         // GET_FEATURE
        b.ne    15f
        cmp     w27, #1
        b.ne    13f
        ldr     w9, =0x142059E6                 // device attributes (features of a c7g.xlarge, less LLQ)
        LDG     x10, m_mode
        tbz     x10, #0, 121f
        orr     w9, w9, #0x10                   // LLQ offered
121:    str     w9, [x25, #16]
        ldr     w9, =0x33221102
        str     w9, [x25, #32]                  // MAC 02:11:22:33:44:55
        mov     w9, #0x5544
        strh    w9, [x25, #36]
        mov     w9, #9216
        str     w9, [x25, #40]
        b       19f
13:     cmp     w27, #7                         // MAX_QUEUES_EXT: needs feature_version 1
        b.ne    14f
        ldrb    w9, [x23, #18]
        cmp     w9, #1
        b.ne    .Lrefuse
        mov     w9, #1
        strb    w9, [x25, #8]                   // version
        mov     w9, #4
        str     w9, [x25, #12]
        str     w9, [x25, #16]
        str     w9, [x25, #20]
        str     w9, [x25, #24]
        mov     w9, #1024
        str     w9, [x25, #28]
        str     w9, [x25, #32]
        str     w9, [x25, #36]
        str     w9, [x25, #40]
        b       19f
14:     cmp     w27, #4                         // LLQ, as the c7g.xlarge answered
        b.ne    19f
        mov     w9, #4
        str     w9, [x25, #8]                   // max_llq_num
        mov     w9, #1024
        str     w9, [x25, #12]                  // max_llq_depth
        mov     w9, #1
        strh    w9, [x25, #16]                  // header location: inline
        strh    w9, [x25, #18]
        mov     w9, #5
        strh    w9, [x25, #20]                  // entry size: 128 | 256
        mov     w9, #1
        strh    w9, [x25, #22]
        mov     w9, #2
        strh    w9, [x25, #24]                  // descriptors before header: 2
        strh    w9, [x25, #26]
        strh    w9, [x25, #28]                  // stride: multiple descriptors per entry
        strh    w9, [x25, #30]
        mov     w9, #3
        strh    w9, [x25, #36]                  // acceleration flags
        mov     w9, #0x200
        strh    w9, [x25, #38]                  // max burst
        b       19f
15:     cmp     w26, #3                         // CREATE_CQ: ids count up from 0
        b.ne    16f
        LDG     x9, m_ncq
        strh    w9, [x25, #8]                   // cq_idx
        ldrh    w10, [x23, #6]
        strh    w10, [x25, #10]                 // actual depth = requested
        ldr     x11, [x23, #12]
        ldrb    w13, [x23, #5]                  // entry size in words: 2 = TX, 4 = RX
        ADRL    x12, m_txcq
        cmp     w13, #2
        b.eq    151f
        ADRL    x12, m_rxcq
151:    stp     x11, x9, [x12]                  // base, id
        add     x9, x9, #1
        STG     x9, m_ncq
        b       19f
16:     cmp     w26, #1                         // CREATE_SQ
        b.ne    19f
        ldrb    w9, [x23, #4]                   // sq_identity: direction in bits 7:5
        ldrb    w10, [x23, #6]                  // sq_caps_2: placement in bits 3:0
        ldr     x11, [x23, #12]                 // sq_ba
        ldrh    w12, [x23, #10]                 // sq_depth
        ldrh    w13, [x23, #8]                  // cq_idx
        ldrb    w14, [x23, #7]                  // sq_caps_3: bit 0 contiguous
        tbz     w14, #0, .Lrefuse
        sub     w15, w12, #1                    // depth: a power of two, at most 1024
        tst     w12, w15
        b.ne    .Lrefuse
        cbz     w12, .Lrefuse
        cmp     w12, #1024
        b.hi    .Lrefuse
        cmp     w9, #0x20
        b.ne    17f
        LDG     x15, m_txcq + 8                 // must name the TX completion queue
        cmp     x13, x15
        b.ne    .Lrefuse
        LDG     x15, m_mode
        cmp     w10, #3                         // device memory (LLQ)
        b.ne    161f
        tbz     x15, #0, .Lrefuse               // not offered
        tbnz    x15, #3, .Lrefuse               // this device refuses LLQ queues
        cbnz    x11, .Lrefuse                   // no host address with an LLQ
        tbz     x15, #2, 162f
        cmp     w12, #256
        b.lo    .Lrefuse
        b       162f
161:    cmp     w10, #1                         // host memory
        b.ne    .Lrefuse                        // (2 is what the first EC2 run sent)
        cbz     x11, .Lrefuse
162:    STG     x11, m_txsq
        STG     x12, m_txn
        STG     x10, m_txpol
        mov     w9, #DB_TX
        str     w9, [x25, #12]
        mov     w9, #LLQ_OFFSET
        str     w9, [x25, #16]
        b       19f
17:     cmp     w9, #0x40
        b.ne    .Lrefuse
        cmp     w10, #1
        b.ne    .Lrefuse
        cbz     x11, .Lrefuse
        LDG     x15, m_rxcq + 8
        cmp     x13, x15
        b.ne    .Lrefuse
        STG     x11, m_rxsq
        mov     w9, #1
        strh    w9, [x25, #8]
        mov     w9, #DB_RX
        str     w9, [x25, #12]
        b       19f
.Lrefuse:
        mov     w9, #6                          // ENA_ADMIN_UNKNOWN_ERROR, as seen
        strb    w9, [x25, #2]
19:     // phase: 1 for the first pass over the two slots, then alternating
        lsr     x9, x24, #1
        mvn     w9, w9
        and     w9, w9, #1
        strb    w9, [x25, #3]
        add     x24, x24, #1
        STG     x24, m_acq_tail
        add     x22, x22, #1
        b       12b
.Ladmin_done:
        STG     x22, m_aq_head
.Lw_ret:
        LEAVE
        .size ena_wr32, . - ena_wr32
        .ltorg

// mock_complete_tx: one completion for every transmitted packet not yet completed
mock_complete_tx:
        LDG     x9, m_tx_done
        LDG     x10, m_tx_head
        LDG     x11, m_txcq
        ADRL    x12, m_pending
1:      cmp     x9, x10
        b.eq    2f
        LDG     x16, m_txn
        sub     x13, x16, #1
        and     x13, x9, x13
        ldrh    w14, [x12, x13, lsl #1]
        add     x15, x11, x13, lsl #3
        strh    w14, [x15]                      // req_id
        strb    wzr, [x15, #2]
        udiv    x14, x9, x16                    // phase flips every pass over the ring
        mvn     w14, w14
        and     w14, w14, #1
        strb    w14, [x15, #3]
        add     x9, x9, #1
        b       1b
2:      STG     x9, m_tx_done, x13
        ret

// mock_inject(x0 = frame, x1 = length): the wire delivers one frame
mock_inject:
        ENTER
        mov     x19, x0
        mov     x20, x1
        mov     w0, #REC_INJECT
        mov     x1, x19
        mov     x2, x20
        bl      rec
        LDG     x21, m_rx_head
        LDG     x9, m_rxsq
        and     x10, x21, #127
        add     x22, x9, x10, lsl #4            // next posted descriptor
        ldr     w9, [x22, #8]
        ldrh    w10, [x22, #12]
        orr     x0, x9, x10, lsl #32
        mov     x1, x19
        mov     x2, x20
        bl      k_memcpy
        LDG     x9, m_rxcq
        and     x10, x21, #127
        add     x23, x9, x10, lsl #4
        stp     xzr, xzr, [x23]
        strh    w20, [x23, #4]                  // length
        ldrh    w9, [x22, #4]
        strh    w9, [x23, #6]                   // req_id
        lsr     x9, x21, #7                     // phase flips every 128
        mvn     w9, w9
        and     w9, w9, #1
        orr     w9, w9, #0x0C                   // first | last
        strb    w9, [x23, #3]
        add     x21, x21, #1
        STG     x21, m_rx_head
        LEAVE

// ---- the test ----------------------------------------------------------------
_start: ldr     x19, [sp]                       // argc
        ldr     x20, [sp, #16]                  // argv[1]
        ADRL    x9, m_log
        STG     x9, m_logp
        mov     x21, #0
        cmp     x19, #2
        b.lo    1f
        ldrb    w9, [x20]
        cmp     w9, #'l'
        cset    x21, eq
        ldrb    w9, [x20, #3]                   // llq256 / llqhost
        cmp     w9, #'2'
        b.ne    0f
        orr     x21, x21, #4
0:      cmp     w9, #'h'
        b.ne    1f
        orr     x21, x21, #8
1:      STG     x21, m_mode
        mov     w9, #1
        STG     w9, m_sts
        STG     x9, g_nic_trace
        mov     x0, #0x10000
        ADRL    x1, m_devmem
        mov     x2, #0x0500
        bl      ena_start
        mov     x22, x0
        mov     w0, #REC_RESULT
        mov     w1, #1                          // 1: ena_start
        mov     w2, w22
        bl      rec2
        cbnz    x22, .Lout
        ADRL    x9, ena_mac
        ldr     w1, [x9]
        ldrh    w2, [x9, #4]
        mov     w0, #REC_RESULT
        bl      rec2

        // 200 frames of five lengths; every third one, a frame arrives too
        mov     x23, #0
2:      ADRL    x9, lengths
        mov     x10, #5
        udiv    x11, x23, x10
        msub    x11, x11, x10, x23
        ldrh    w24, [x9, x11, lsl #1]          // length
        bl      make_frame                      // m_frame = pattern(x23), x24 bytes
        mov     w0, #REC_SENT
        ADRL    x1, m_frame
        mov     x2, x24
        bl      rec
        ADRL    x0, m_frame
        mov     x1, x24
        bl      ena_tx
        mov     w2, w0
        mov     w0, #REC_RESULT
        mov     w1, #2                          // 2: ena_tx
        bl      rec2
        mov     x10, #3
        udiv    x11, x23, x10
        msub    x11, x11, x10, x23
        cbnz    x11, 3f
        add     x23, x23, #1000                 // a different pattern for the received frame
        bl      make_frame
        sub     x23, x23, #1000
        ADRL    x0, m_frame
        mov     x1, x24
        bl      mock_inject
        ADRL    x0, m_rxbuf
        bl      ena_rx
        mov     x2, x0
        mov     w0, #REC_RXFRAME
        ADRL    x1, m_rxbuf
        bl      rec
        ADRL    x0, m_rxbuf                     // nothing more waiting
        bl      ena_rx
        mov     w2, w0
        mov     w0, #REC_RESULT
        mov     w1, #3                          // 3: ena_rx with nothing pending
        bl      rec2
3:      add     x23, x23, #1
        cmp     x23, #200
        b.lo    2b

        // completions held back: 32 frames fit, the next ones are refused
        LDG     x9, m_mode
        orr     x9, x9, #2
        STG     x9, m_mode
        mov     x23, #0
4:      mov     x24, #64
        bl      make_frame
        ADRL    x0, m_frame
        mov     x1, x24
        bl      ena_tx
        mov     w2, w0
        mov     w0, #REC_RESULT
        mov     w1, #4                          // 4: ena_tx while completions are held
        bl      rec2
        add     x23, x23, #1
        LDG     x9, m_txn
        add     x9, x9, #8
        cmp     x23, x9
        b.lo    4b
        LDG     x9, m_mode
        and     x9, x9, #1
        STG     x9, m_mode
        bl      mock_complete_tx
        mov     x24, #64
        bl      make_frame
        ADRL    x0, m_frame
        mov     x1, x24
        bl      ena_tx
        mov     w2, w0
        mov     w0, #REC_RESULT
        mov     w1, #5                          // 5: ena_tx after they are released
        bl      rec2
.Lout:  ADRL    x1, m_log
        LDG     x2, m_logp
        sub     x2, x2, x1
5:      cbz     x2, 6f
        mov     x0, #1
        mov     x8, #SYS_write
        svc     #0
        cmp     x0, #0
        b.le    6f
        add     x1, x1, x0
        sub     x2, x2, x0
        b       5b
6:      mov     x0, #0
        mov     x8, #SYS_exit
        svc     #0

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
        .balign 2
lengths:        .short 60, 96, 97, 128, 1514

        .bss
        .balign 16
g_ena_regs:     .quad 0
g_ena_mem:      .quad 0
g_nic_trace:    .quad 0
m_logp:         .quad 0
m_heap:         .quad 0
m_clock:        .quad 0
m_mode:         .quad 0                         // bit 0 LLQ offered, 1 hold TX completions, 2 LLQ needs 256 entries, 3 LLQ refused
m_sts:          .quad 0
m_aq:           .skip 16                        // admin queue base, completion queue base
m_aq_head:      .quad 0
m_acq_tail:     .quad 0
m_ncq:          .quad 0
m_txcq:         .skip 16                        // base, id
m_rxcq:         .skip 16
m_txn:          .quad 0                         // TX ring entries the driver chose
m_txpol:        .quad 0                         // and its placement
m_txsq:         .quad 0
m_rxsq:         .quad 0
m_tx_head:      .quad 0
m_tx_done:      .quad 0
m_rx_posted:    .quad 0
m_rx_head:      .quad 0
m_pending:      .skip 2 * 256
m_frame:        .skip 2048
m_rxbuf:        .skip 2048
m_devmem:       .skip LLQ_OFFSET + 256 * 128
m_heap_mem:     .skip HEAP_SIZE
m_log:          .skip LOG_SIZE
