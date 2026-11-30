// ============================================================================
// virtio_net.s -- virtio network card, modern PCI transport (virtio 1.x),
// split virtqueues, polled. This is the card of QEMU and of most KVM hosts.
//
// Negotiated features: VERSION_1 and MAC only. No checksum or segmentation
// offload and no mergeable buffers, so each received frame is one buffer with
// a 12-byte virtio_net_hdr in front, and the stack computes all checksums.
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .equ    QSIZE,          128             // descriptors per queue (power of two)
        .equ    BUF_SIZE,       2048
        .equ    HDR,            12              // virtio_net_hdr (version 1)
        // common configuration
        .equ    C_DFSEL,        0x00
        .equ    C_DF,           0x04
        .equ    C_GFSEL,        0x08
        .equ    C_GF,           0x0C
        .equ    C_STATUS,       0x14
        .equ    C_QSEL,         0x16
        .equ    C_QSIZE,        0x18
        .equ    C_QENABLE,      0x1C
        .equ    C_QNOTIFY,      0x1E
        .equ    C_QDESC,        0x20
        .equ    C_QAVAIL,       0x28
        .equ    C_QUSED,        0x30
        // queue record
        .equ    Q_DESC,         0
        .equ    Q_AVAIL,        8
        .equ    Q_USED,         16
        .equ    Q_BUFS,         24
        .equ    Q_NOTIFY,       32
        .equ    Q_LAST,         40              // used entries consumed
        .equ    Q_AIDX,         48              // avail index
        .equ    Q_SIZE,         56

        .text
        .global virtio_net_probe, virtio_net_tx, virtio_net_rx, virtio_net_mac

        .type virtio_net_probe, %function
virtio_net_probe:
        ENTER
        mov     w0, #0x1AF4
        ADRL    x1, vn_ids
        bl      pci_find
        cbz     x0, .Lno
        mov     x19, x0
        bl      pci_enable
        mov     x0, x19                         // DMA must reach our memory
        bl      pci_bdf
        bl      smmu_bypass
        ldrh    w9, [x19, #6]
        tbz     w9, #4, .Lno                    // no capability list
        ldrb    w20, [x19, #0x34]
        mov     x21, #0                         // common
        mov     x22, #0                         // notify
        mov     x23, #0                         // device
        mov     w24, #0                         // notify multiplier
1:      ands    w20, w20, #0xFC
        b.eq    3f
        add     x25, x19, x20
        ldrb    w9, [x25]
        cmp     w9, #0x09                       // vendor specific
        b.ne    2f
        mov     x0, x19
        ldrb    w1, [x25, #4]
        bl      pci_bar
        cbz     x0, 2f
        ldr     w9, [x25, #8]
        add     x0, x0, x9
        ldrb    w9, [x25, #3]                   // cfg_type
        cmp     w9, #1
        csel    x21, x0, x21, eq
        cmp     w9, #4
        csel    x23, x0, x23, eq
        cmp     w9, #2
        b.ne    2f
        mov     x22, x0
        ldr     w24, [x25, #16]
2:      ldrb    w20, [x25, #1]
        b       1b
3:      cbz     x21, .Lno
        cbz     x22, .Lno
        cbz     x23, .Lno

        strb    wzr, [x21, #C_STATUS]           // reset
4:      ldrb    w9, [x21, #C_STATUS]
        cbnz    w9, 4b
        mov     w9, #1                          // ACKNOWLEDGE
        strb    w9, [x21, #C_STATUS]
        mov     w9, #3                          // + DRIVER
        strb    w9, [x21, #C_STATUS]
        mov     w9, #1                          // features 32..63: VERSION_1 (bit 32)
        str     w9, [x21, #C_DFSEL]
        ldr     w10, [x21, #C_DF]
        tbz     w10, #0, .Lno
        str     wzr, [x21, #C_GFSEL]
        mov     w9, #(1 << 5)                   // MAC
        str     w9, [x21, #C_GF]
        mov     w9, #1
        str     w9, [x21, #C_GFSEL]
        str     w9, [x21, #C_GF]
        mov     w9, #11                         // + FEATURES_OK
        strb    w9, [x21, #C_STATUS]
        ldrb    w9, [x21, #C_STATUS]
        tbz     w9, #3, .Lno

        ldr     w9, [x23]                       // MAC from the device configuration
        ldrh    w10, [x23, #4]
        ADRL    x11, virtio_net_mac
        str     w9, [x11]
        strh    w10, [x11, #4]

        mov     w0, #0                          // queue 0: receive
        ADRL    x1, g_rxq
        bl      vn_queue
        cbnz    x0, .Lno
        mov     w0, #1                          // queue 1: transmit
        ADRL    x1, g_txq
        bl      vn_queue
        cbnz    x0, .Lno

        // every receive buffer goes to the device
        ADRL    x25, g_rxq
        ldp     x9, x10, [x25, #Q_DESC]
        ldr     x11, [x25, #Q_BUFS]
        mov     x12, #0
5:      add     x13, x9, x12, lsl #4
        add     x14, x11, x12, lsl #11
        str     x14, [x13]
        mov     w14, #BUF_SIZE
        str     w14, [x13, #8]
        mov     w14, #2                         // device writes
        strh    w14, [x13, #12]
        add     x14, x10, #4
        strh    w12, [x14, x12, lsl #1]
        add     x12, x12, #1
        cmp     x12, #QSIZE
        b.lo    5b
        mov     w12, #QSIZE
        str     x12, [x25, #Q_AIDX]
        dmb     ish
        strh    w12, [x10, #2]
        // transmit: buffer i belongs to descriptor i; all free
        ADRL    x26, g_txq
        ldr     x9, [x26, #Q_DESC]
        ldr     x11, [x26, #Q_BUFS]
        ADRL    x15, g_tx_free
        mov     x12, #0
6:      add     x13, x9, x12, lsl #4
        add     x14, x11, x12, lsl #11
        str     x14, [x13]
        strh    w12, [x15, x12, lsl #1]
        add     x12, x12, #1
        cmp     x12, #QSIZE
        b.lo    6b
        mov     x12, #QSIZE
        STG     x12, g_tx_nfree

        mov     w9, #15                         // + DRIVER_OK
        strb    w9, [x21, #C_STATUS]
        dmb     ish
        ldr     x9, [x25, #Q_NOTIFY]
        strh    wzr, [x9]
        mov     x0, #0
        b       9f
.Lno:   mov     x0, #1
9:      LEAVE

// vn_queue(w0 = index, x1 = record): rings and buffers for one queue
// x21 = common configuration, x22 = notify base, w24 = notify multiplier
vn_queue:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x25, [sp, #32]
        mov     w19, w0
        mov     x20, x1
        strh    w19, [x21, #C_QSEL]
        ldrh    w9, [x21, #C_QSIZE]
        cmp     w9, #QSIZE
        b.lo    8f
        mov     w9, #QSIZE
        strh    w9, [x21, #C_QSIZE]
        mov     x0, #16384                      // descriptors, avail, used: one page each is plenty
        bl      plat_alloc
        cbz     x0, 8f
        mov     x25, x0
        str     x25, [x20, #Q_DESC]
        add     x9, x25, #4096
        str     x9, [x20, #Q_AVAIL]
        add     x10, x25, #8192
        str     x10, [x20, #Q_USED]
        mov     w11, #1                         // no interrupts wanted
        strh    w11, [x9]
        mov     x0, #QSIZE * BUF_SIZE
        bl      plat_alloc
        cbz     x0, 8f
        str     x0, [x20, #Q_BUFS]
        str     x25, [x21, #C_QDESC]
        ldr     x9, [x20, #Q_AVAIL]
        str     x9, [x21, #C_QAVAIL]
        ldr     x9, [x20, #Q_USED]
        str     x9, [x21, #C_QUSED]
        ldrh    w9, [x21, #C_QNOTIFY]
        mul     w9, w9, w24
        add     x9, x22, x9
        str     x9, [x20, #Q_NOTIFY]
        mov     w9, #1
        strh    w9, [x21, #C_QENABLE]
        mov     x0, #0
        b       9f
8:      mov     x0, #1
9:      ldp     x19, x20, [sp, #16]
        ldr     x25, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
        .size virtio_net_probe, . - virtio_net_probe

// ----------------------------------------------------------------------------
// virtio_net_rx(x0 = buffer) -> x0 = frame length, 0 if none
// ----------------------------------------------------------------------------
        .type virtio_net_rx, %function
virtio_net_rx:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        ADRL    x19, g_rxq
        ldr     x9, [x19, #Q_USED]
        ldr     x10, [x19, #Q_LAST]
        dmb     ish
        ldrh    w11, [x9, #2]
        cmp     w11, w10, uxth
        b.ne    1f
        mov     x0, #0
        b       9f
1:      and     x12, x10, #QSIZE - 1
        add     x12, x9, x12, lsl #3
        ldr     w20, [x12, #4]                  // descriptor id
        ldr     w21, [x12, #8]                  // bytes written
        add     x10, x10, #1
        str     x10, [x19, #Q_LAST]
        and     w20, w20, #QSIZE - 1
        subs    w21, w21, #HDR
        b.ls    2f
        cmp     w21, #BUF_SIZE - HDR
        b.hi    2f
        ldr     x1, [x19, #Q_BUFS]
        add     x1, x1, x20, lsl #11
        add     x1, x1, #HDR
        mov     x2, x21
        bl      k_memcpy
        b       3f
2:      mov     w21, #0                         // runt or oversize: dropped
3:      // hand the buffer back
        ldr     x9, [x19, #Q_AVAIL]
        ldr     x10, [x19, #Q_AIDX]
        and     x11, x10, #QSIZE - 1
        add     x12, x9, #4
        strh    w20, [x12, x11, lsl #1]
        add     x10, x10, #1
        str     x10, [x19, #Q_AIDX]
        dmb     ish
        strh    w10, [x9, #2]
        dmb     ish
        ldr     x11, [x19, #Q_USED]
        ldrh    w11, [x11]
        tbnz    w11, #0, 4f                     // device asked not to be notified
        ldr     x9, [x19, #Q_NOTIFY]
        strh    wzr, [x9]
4:      mov     x0, x21
        cbz     x0, virtio_net_rx_again
9:      ldp     x19, x20, [sp, #16]
        ldr     x21, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
virtio_net_rx_again:                            // a dropped frame: report "none" this time
        mov     x0, #0
        b       9b
        .size virtio_net_rx, . - virtio_net_rx

// ----------------------------------------------------------------------------
// virtio_net_tx(x0 = frame, x1 = length) -> x0 = 0 queued, 1 dropped
// ----------------------------------------------------------------------------
        .type virtio_net_tx, %function
virtio_net_tx:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x20, x0
        mov     x21, x1
        cmp     x21, #BUF_SIZE - HDR
        b.hi    8f
        ADRL    x19, g_txq
        mov     w22, #20000                     // wait this many polls for a free buffer
1:      // take back what the device has sent
        ldr     x9, [x19, #Q_USED]
        ldr     x10, [x19, #Q_LAST]
        ADRL    x13, g_tx_free
        LDG     x14, g_tx_nfree
2:      dmb     ish
        ldrh    w11, [x9, #2]
        cmp     w11, w10, uxth
        b.eq    3f
        and     x12, x10, #QSIZE - 1
        add     x12, x9, x12, lsl #3
        ldr     w12, [x12, #4]
        strh    w12, [x13, x14, lsl #1]
        add     x14, x14, #1
        add     x10, x10, #1
        b       2b
3:      str     x10, [x19, #Q_LAST]
        STG     x14, g_tx_nfree
        cbnz    x14, 4f
        isb
        subs    w22, w22, #1
        b.ne    1b
        b       8f
4:      sub     x14, x14, #1
        STG     x14, g_tx_nfree
        ldrh    w22, [x13, x14, lsl #1]         // descriptor id
        and     w22, w22, #QSIZE - 1
        ldr     x0, [x19, #Q_BUFS]
        add     x0, x0, x22, lsl #11
        stp     xzr, xzr, [x0]                  // virtio_net_hdr: nothing offloaded
        add     x0, x0, #HDR
        mov     x1, x20
        mov     x2, x21
        bl      k_memcpy
        ldr     x9, [x19, #Q_DESC]
        add     x9, x9, x22, lsl #4
        add     w10, w21, #HDR
        str     w10, [x9, #8]
        str     wzr, [x9, #12]                  // flags 0, next 0
        ldr     x9, [x19, #Q_AVAIL]
        ldr     x10, [x19, #Q_AIDX]
        and     x11, x10, #QSIZE - 1
        add     x12, x9, #4
        strh    w22, [x12, x11, lsl #1]
        add     x10, x10, #1
        str     x10, [x19, #Q_AIDX]
        dmb     ish
        strh    w10, [x9, #2]
        dmb     ish
        ldr     x11, [x19, #Q_USED]
        ldrh    w11, [x11]
        tbnz    w11, #0, 5f
        ldr     x9, [x19, #Q_NOTIFY]
        mov     w10, #1
        strh    w10, [x9]
5:      mov     x0, #0
        b       9f
8:      mov     x0, #1
9:      ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
        .size virtio_net_tx, . - virtio_net_tx

        .section .rodata
        .balign 2
vn_ids: .short  0x1041, 0x1000, 0               // modern, transitional

        .bss
        .balign 8
virtio_net_mac: .skip 8
g_rxq:          .skip Q_SIZE
g_txq:          .skip Q_SIZE
g_tx_nfree:     .quad 0
g_tx_free:      .skip 2 * QSIZE
