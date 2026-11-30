// ============================================================================
// netvsc.s -- Hyper-V synthetic network card (the NIC of an Azure VM): NVSP
// and RNDIS over a VMBus channel, polled.
//
// Written from
//   [linux] drivers/net/hyperv/{hyperv_net.h,netvsc.c,rndis_filter.c},
//           include/linux/rndis.h (v6.6)
//
// Three layers:
//   VMBus   one channel (vmbus.s), 64-page rings each way.
//   NVSP    messages of 40 bytes (struct nvsp_message), {u32 type, ...}:
//           INIT (version), SEND_NDIS_CONFIG, SEND_NDIS_VER, then two shared
//           buffers named by GPADL: the receive buffer (the host puts
//           incoming RNDIS messages in it and sends a transfer-page packet
//           listing {length, offset} ranges) and the send buffer (cut into
//           sections of the size the host answers; a frame is copied into a
//           free section and SEND_RNDIS_PKT names the section).
//   RNDIS   INITIALIZE, QUERY of the permanent address, SET of the packet
//           filter (directed, broadcast, all multicast); these go out as
//           control messages in a page of their own, as Linux sends them
//           (packet type "GPA direct"). Frames are RNDIS PACKET messages:
//           {u32 1, u32 length, u32 data_offset (from byte 8), u32 data_len,
//           28 more bytes}, frame.
//
// Every transfer-page packet is answered with a completion once its ranges
// have been taken; the host reuses that part of the receive buffer then.
// Completions for sent frames carry the transaction id given at the send,
// which names the section to free.
//
// The accelerated path (SR-IOV virtual function: Mellanox or MANA) is not
// used. SEND_NDIS_CONFIG leaves the SR-IOV capability bit clear, and a VF
// association the host announces anyway is only reported: the data path is
// switched to a VF by a guest request (NVSP SWITCH_DATA_PATH) that is never
// sent here.
// ============================================================================

        .include "bm.inc"
        .include "hv.inc"

        .equ    RING_PAGES,     64              // per direction, header page included
        .equ    RECV_BYTES,     2 * 1048576
        .equ    SEND_BYTES,     512 * 1024
        .equ    MAX_SECTIONS,   128
        .equ    PKT_BUF,        4096            // largest VMBus packet looked at
        .equ    RN_MAX,         256             // largest RNDIS answer kept
        .equ    FRAME_MAX,      1514
        .equ    TIMEOUT_NS,     5000000000
        // NVSP message types
        .equ    NVSP_INIT,              1
        .equ    NVSP_NDIS_VER,          100
        .equ    NVSP_RECV_BUF,          101
        .equ    NVSP_SEND_BUF,          104
        .equ    NVSP_RNDIS_PKT,         107
        .equ    NVSP_RNDIS_PKT_DONE,    108
        .equ    NVSP_NDIS_CONFIG,       125
        .equ    NVSP_VF_ASSOCIATION,    128
        .equ    NVSP_SIZE,              40
        .equ    RECV_BUF_ID,            0xCAFE
        // g_nv (the channel record first)
        .equ    NV_RECV,        CH_SIZE         // receive buffer
        .equ    NV_SEND,        CH_SIZE + 8     // send buffer
        .equ    NV_SECT_SIZE,   CH_SIZE + 16
        .equ    NV_NSECT,       CH_SIZE + 24
        .equ    NV_FREE,        CH_SIZE + 32    // 128 bits: free sections
        .equ    NV_CTL,         CH_SIZE + 48    // page for RNDIS control messages
        .equ    NV_CUR,         CH_SIZE + 56    // 1: a transfer-page packet is being read
        .equ    NV_RANGE,       CH_SIZE + 64    // its next range
        .equ    NV_NRANGE,      CH_SIZE + 72
        .equ    NV_TRANS,       CH_SIZE + 80    // its transaction id
        .equ    NV_WAIT,        CH_SIZE + 88    // transaction id of the NVSP request in flight
        .equ    NV_GOT,         CH_SIZE + 96    // 1: its completion is in g_nv_resp
        .equ    NV_RN_GOT,      CH_SIZE + 104   // type of the RNDIS completion in g_nv_rn
        .equ    NV_SEQ,         CH_SIZE + 112
        .equ    NV_VER,         CH_SIZE + 120
        .equ    NV_VF,          CH_SIZE + 128
        .equ    NV_NSTATUS,     CH_SIZE + 136   // status indications reported
        .equ    NV_SIZE,        CH_SIZE + 144

        .text
        .global netvsc_probe, netvsc_tx, netvsc_rx, netvsc_mac

// nv_pkt(x0 = payload, x1 = transaction id, w2 = flags, x3 = payload length,
// w4 = packet type) -> x0 = 0 written, 1 the ring is full
nv_pkt:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        strh    w4, [sp, #16]
        mov     w9, #2
        strh    w9, [sp, #18]                   // payload at 16 bytes
        add     x9, x3, #16 + 7
        lsr     x9, x9, #3
        strh    w9, [sp, #20]
        strh    w2, [sp, #22]
        str     x1, [sp, #24]
        mov     x4, x3
        mov     x3, x0
        ADRL    x0, g_nv
        add     x1, sp, #16
        mov     x2, #16
        bl      vmbus_write
        ldp     x29, x30, [sp], #48
        ret

// nv_msg(w0 = NVSP message type) -> x0 = g_nv_msg, zeroed, with that type
nv_msg:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     w19, w0
        ADRL    x0, g_nv_msg
        mov     w1, #0
        mov     x2, #NVSP_SIZE
        bl      k_memset
        ADRL    x0, g_nv_msg
        str     w19, [x0]
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// nv_request(w0 = 1 if the host answers) : send g_nv_msg -> x0 = 0 sent
// and, if asked for, the answer is in g_nv_resp
nv_request:
        ENTER
        mov     w19, w0
        ADRL    x20, g_nv
        ldr     x21, [x20, #NV_SEQ]
        add     x21, x21, #1
        and     x21, x21, #0xFFFF
        str     x21, [x20, #NV_SEQ]
        movk    x21, #0x4E56, lsl #32
        str     xzr, [x20, #NV_GOT]
        str     xzr, [x20, #NV_WAIT]
        cbz     w19, 1f
        str     x21, [x20, #NV_WAIT]
1:      ADRL    x0, g_nv_msg
        mov     x1, x21
        mov     w2, w19                         // completion requested
        mov     x3, #NVSP_SIZE
        mov     w4, #PKT_INBAND
        bl      nv_pkt
        cbnz    x0, 8f
        cbz     w19, 7f
        bl      plat_clock_ns
        mov     x22, x0
2:      mov     x0, #0
        bl      nv_poll
        ldr     x9, [x20, #NV_GOT]
        cbnz    x9, 7f
        bl      plat_clock_ns
        sub     x0, x0, x22
        ldr     x9, =TIMEOUT_NS
        cmp     x0, x9
        b.lo    2b
        b       8f
7:      mov     x0, #0
        b       9f
8:      str     xzr, [x20, #NV_WAIT]
        mov     x0, #1
9:      LEAVE
        .ltorg

// nv_rndis_req(x0 = length of the RNDIS message in the control page,
// w1 = type of the completion) -> x0 = 0 and the completion in g_nv_rn.
// [linux] vmbus_sendpacket_pagebuffer: {u16 type 9, u16 dataoffset8,
// u16 length8, u16 flags, u64 transaction id, u32 reserved, u32 rangecount,
// {u32 len, u32 offset, u64 pfn}}, then the NVSP message; SEND_RNDIS_PKT with
// channel_type 1 (control) and no send-buffer section.
nv_rndis_req:
        ENTER   48
        mov     x19, x0
        mov     w20, w1
        ADRL    x21, g_nv
        mov     w9, #PKT_GPA_DIRECT
        strh    w9, [sp, #96]
        mov     w9, #5                          // descriptor of 40 bytes
        strh    w9, [sp, #98]
        mov     w9, #10                         // 40 + 40 bytes
        strh    w9, [sp, #100]
        mov     w9, #1                          // completion requested
        strh    w9, [sp, #102]
        ldr     x9, [x21, #NV_SEQ]
        add     x9, x9, #1
        and     x9, x9, #0xFFFF
        str     x9, [x21, #NV_SEQ]
        movk    x9, #0x4354, lsl #32
        str     x9, [sp, #104]
        mov     w9, #1
        stp     wzr, w9, [sp, #112]             // reserved, one range
        stp     w19, wzr, [sp, #120]            // length, offset in the page
        ldr     x9, [x21, #NV_CTL]
        lsr     x9, x9, #12
        str     x9, [sp, #128]
        mov     w0, #NVSP_RNDIS_PKT
        bl      nv_msg
        mov     w9, #1
        mov     w10, #-1
        stp     w9, w10, [x0, #4]               // control channel, no section
        mov     x3, x0
        mov     x4, #NVSP_SIZE
        str     xzr, [x21, #NV_RN_GOT]
        mov     x0, x21
        add     x1, sp, #96
        mov     x2, #40
        bl      vmbus_write
        cbnz    x0, 8f
        bl      plat_clock_ns
        mov     x22, x0
1:      mov     x0, #0
        bl      nv_poll
        ldr     x9, [x21, #NV_RN_GOT]
        cmp     w9, w20
        b.eq    7f
        bl      plat_clock_ns
        sub     x0, x0, x22
        ldr     x9, =TIMEOUT_NS
        cmp     x0, x9
        b.lo    1b
        b       8f
7:      mov     x0, #0
        b       9f
8:      mov     x0, #1
9:      LEAVE   48
        .ltorg

// nv_rndis_in(x0 = RNDIS message in the receive buffer, x1 = its range's
// length, x2 = frame buffer or 0) -> x0 = length of the frame copied, or 0.
// Every field is read once: the host can rewrite the buffer at any time.
nv_rndis_in:
        ENTER
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        cmp     x20, #8
        b.lo    8f
        ldp     w22, w23, [x19]                 // type, message length
        cmp     x23, x20
        b.hi    8f
        cmp     x23, #8
        b.lo    8f
        cmp     w22, #1
        b.ne    2f
        cmp     x23, #44
        b.lo    8f
        ldp     w24, w25, [x19, #8]             // data offset (from byte 8), data length
        add     x24, x24, #8
        add     x10, x24, x25
        cmp     x10, x23
        b.hi    8f
        cbz     x25, 8f
        cmp     x25, #NIC_MTU_BUF
        b.hi    8f
        cbz     x21, 8f
        mov     x0, x21
        add     x1, x19, x24
        mov     x2, x25
        bl      k_memcpy
        mov     x0, x25
        b       9f
2:      cmp     w22, #7                         // status indication {u32 status, ..}: say
        b.ne    3f                              // what the link does (the first few)
        cmp     x23, #12
        b.lo    8f
        ADRL    x24, g_nv
        ldr     x9, [x24, #NV_NSTATUS]
        cmp     x9, #8
        b.hs    8f
        add     x9, x9, #1
        str     x9, [x24, #NV_NSTATUS]
        ldr     w25, [x19, #8]
        KPUTS   "netvsc: status indication 0x"
        mov     x0, x25
        bl      kputx
        ldr     w9, =0x4001000B
        cmp     w25, w9
        b.ne    21f
        KPUTS   " (media connect)"
21:     ldr     w9, =0x4001000C
        cmp     w25, w9
        b.ne    22f
        KPUTS   " (media disconnect)"
22:     KPUTS   "\n"
        b       8f
3:      tbz     w22, #31, 8f                    // a completion: keep it for nv_rndis_req
        ADRL    x0, g_nv_rn
        mov     w1, #0
        mov     x2, #RN_MAX
        bl      k_memset
        mov     x9, #RN_MAX
        cmp     x23, x9
        csel    x2, x23, x9, lo
        ADRL    x0, g_nv_rn
        mov     x1, x19
        bl      k_memcpy
        ADRL    x9, g_nv
        str     x22, [x9, #NV_RN_GOT]
8:      mov     x0, #0
9:      LEAVE
        .ltorg

// nv_comp(x0 = bytes of the packet in g_nv_pkt): a completion from the host.
// For the NVSP request in flight its message is the answer; for a sent frame
// the transaction id names the send-buffer section, which is free again.
nv_comp:
        ENTER
        mov     x19, x0
        ADRL    x20, g_nv
        ADRL    x21, g_nv_pkt
        ldr     x22, [x21, #8]                  // transaction id
        ldr     x9, [x20, #NV_WAIT]
        cbz     x9, 1f
        cmp     x22, x9
        b.ne    1f
        ldrh    w23, [x21, #2]
        lsl     x23, x23, #3                    // where the message starts
        add     x9, x23, #4
        cmp     x9, x19
        b.hi    9f
        ADRL    x0, g_nv_resp
        mov     w1, #0
        mov     x2, #NVSP_SIZE
        bl      k_memset
        sub     x2, x19, x23
        mov     x9, #NVSP_SIZE
        cmp     x2, x9
        csel    x2, x2, x9, lo
        ADRL    x0, g_nv_resp
        add     x1, x21, x23
        bl      k_memcpy
        mov     x9, #1
        str     x9, [x20, #NV_GOT]
        str     xzr, [x20, #NV_WAIT]
        b       9f
1:      lsr     x9, x22, #32
        mov     x10, #0x5458
        cmp     x9, x10
        b.ne    9f
        and     x22, x22, #0xFFFFFFFF
        ldr     x9, [x20, #NV_NSECT]
        cmp     x22, x9
        b.hs    9f
        lsr     x9, x22, #6
        add     x10, x20, #NV_FREE
        ldr     x11, [x10, x9, lsl #3]
        mov     x12, #1
        lsl     x12, x12, x22
        orr     x11, x11, x12
        str     x11, [x10, x9, lsl #3]
9:      LEAVE

// ----------------------------------------------------------------------------
// nv_poll(x0 = frame buffer, or 0 to drop frames) -> x0 = length of a
// received frame, 0 when the ring from the host holds nothing more.
// [linux] netvsc_receive: a transfer-page packet is {descriptor 16,
// u16 xfer_pageset_id, u8 sender_owns_set, u8 reserved, u32 range_cnt,
// {u32 byte_count, u32 byte_offset}[]}, then an NVSP SEND_RNDIS_PKT message;
// each range is one RNDIS message in the receive buffer. The packet stays in
// the ring until every range has been taken and its completion {u32 type
// SEND_RNDIS_PKT_COMPLETE, u32 status 1} is written, which happens with the
// last frame of the packet, or later if the ring to the host is full.
// ----------------------------------------------------------------------------
nv_poll:
        ENTER
        mov     x19, x0
        ADRL    x20, g_nv
        ADRL    x21, g_nv_pkt
.Lp_loop:
        ldr     x9, [x20, #NV_CUR]
        cbz     x9, .Lp_peek
        ldr     x22, [x20, #NV_RANGE]
        ldr     x9, [x20, #NV_NRANGE]
        cmp     x22, x9
        b.hs    .Lp_done
        add     x9, x22, #1
        str     x9, [x20, #NV_RANGE]
        add     x9, x21, #24
        add     x9, x9, x22, lsl #3
        ldp     w23, w24, [x9]                  // byte count, byte offset
        add     x10, x23, x24
        mov     x9, #RECV_BYTES
        cmp     x10, x9
        b.hi    .Lp_loop
        ldr     x0, [x20, #NV_RECV]
        add     x0, x0, x24
        mov     x1, x23
        mov     x2, x19
        bl      nv_rndis_in
        cbz     x0, .Lp_loop
        mov     x22, x0
        bl      nv_finish                       // the frame is copied: if it was the
        mov     x0, x22                         // last one, the transfer is done
        b       .Lp_ret
.Lp_done:
        bl      nv_finish
        cbnz    x0, .Lp_none                    // no room for the completion yet
        b       .Lp_loop
.Lp_peek:
        mov     x0, x20
        mov     x1, x21
        mov     x2, #PKT_BUF
        bl      vmbus_peek
        cbz     x0, .Lp_none
        mov     x9, #PKT_BUF
        cmp     x0, x9
        csel    x23, x0, x9, lo                 // bytes of it in the buffer
        ldrh    w24, [x21]                      // type
        ldrh    w25, [x21, #2]
        lsl     x25, x25, #3                    // where the payload starts
        cmp     w24, #PKT_XFER_PAGES
        b.eq    .Lp_xfer
        cmp     w24, #PKT_INBAND
        b.eq    .Lp_inband
        cmp     w24, #PKT_COMP
        b.ne    .Lp_skip
        mov     x0, x23
        bl      nv_comp
.Lp_skip:
        mov     x0, x20
        bl      vmbus_next
        b       .Lp_loop
.Lp_xfer:
        ldr     x9, [x21, #8]
        str     x9, [x20, #NV_TRANS]
        mov     x26, #0                         // ranges to take
        cmp     x23, #24
        b.lo    1f
        ldrh    w9, [x21, #16]
        mov     w10, #RECV_BUF_ID
        cmp     w9, w10
        b.ne    1f
        ldr     w9, [x21, #20]
        lsl     x10, x9, #3
        add     x10, x10, #24
        cmp     x10, x23
        b.hi    1f
        add     x10, x25, #4
        cmp     x10, x23
        b.hi    1f
        ldr     w10, [x21, x25]
        cmp     w10, #NVSP_RNDIS_PKT
        b.ne    1f
        mov     x26, x9
1:      str     x26, [x20, #NV_NRANGE]
        str     xzr, [x20, #NV_RANGE]
        mov     x9, #1
        str     x9, [x20, #NV_CUR]
        b       .Lp_loop
.Lp_inband:
        add     x10, x25, #12
        cmp     x10, x23
        b.hi    .Lp_skip
        add     x10, x21, x25
        ldr     w9, [x10]
        cmp     w9, #NVSP_VF_ASSOCIATION
        b.ne    .Lp_skip
        ldr     w9, [x10, #4]                   // allocated
        ldr     x11, [x20, #NV_VF]
        str     x9, [x20, #NV_VF]
        cmp     x9, x11
        b.eq    .Lp_skip
        cbz     x9, .Lp_skip
        KPUTS   "netvsc: the host has a VF for this interface; staying on the synthetic path\n"
        b       .Lp_skip
.Lp_none:
        mov     x0, #0
.Lp_ret:
        LEAVE

// nv_finish() -> x0 = 0 when no transfer-page packet is being read (any
// more): one whose ranges have all been taken is completed and released.
// 1: ranges are left, or the ring to the host has no room for the completion.
nv_finish:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        ADRL    x19, g_nv
        ldr     x9, [x19, #NV_CUR]
        cbz     x9, 1f
        ldr     x9, [x19, #NV_RANGE]
        ldr     x10, [x19, #NV_NRANGE]
        cmp     x9, x10
        b.lo    2f
        mov     w0, #NVSP_RNDIS_PKT_DONE
        bl      nv_msg
        mov     w9, #1                          // NVSP_STAT_SUCCESS
        str     w9, [x0, #4]
        ldr     x1, [x19, #NV_TRANS]
        mov     w2, #0
        mov     x3, #8
        mov     w4, #PKT_COMP
        bl      nv_pkt
        cbnz    x0, 2f
        mov     x0, x19
        bl      vmbus_next
        str     xzr, [x19, #NV_CUR]
1:      mov     x0, #0
        b       3f
2:      mov     x0, #1
3:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// netvsc_rx(x0 = buffer) -> x0 = frame length, 0 if none
        .type netvsc_rx, %function
netvsc_rx:
        b       nv_poll
        .size netvsc_rx, . - netvsc_rx

// nv_section() -> x0 = a free send-buffer section, now taken, or -1.
// Clobbers x9-x12.
nv_section:
        ADRL    x9, g_nv + NV_FREE
        mov     x0, #0
        ldr     x10, [x9]
        cbnz    x10, 1f
        mov     x0, #64
        ldr     x10, [x9, #8]!
        cbz     x10, 2f
1:      rbit    x11, x10
        clz     x11, x11
        mov     x12, #1
        lsl     x12, x12, x11
        bic     x10, x10, x12
        str     x10, [x9]
        add     x0, x0, x11
        ret
2:      mov     x0, #-1
        ret

// nv_reap(): take completions that head the ring from the host (they free
// sections), up to the first packet of another kind
nv_reap:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        ADRL    x19, g_nv
        bl      nv_finish
        cbnz    x0, 2f
1:      mov     x0, x19
        ADRL    x1, g_nv_pkt
        mov     x2, #PKT_BUF
        bl      vmbus_peek
        cbz     x0, 2f
        ADRL    x9, g_nv_pkt
        ldrh    w9, [x9]
        cmp     w9, #PKT_COMP
        b.ne    2f
        mov     x9, #PKT_BUF
        cmp     x0, x9
        csel    x0, x0, x9, lo
        bl      nv_comp
        mov     x0, x19
        bl      vmbus_next
        b       1b
2:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ----------------------------------------------------------------------------
// netvsc_tx(x0 = frame, x1 = length) -> x0 = 0 queued, 1 dropped (no free
// section, or no room in the ring). The frame is copied into a send-buffer
// section behind an RNDIS PACKET header and padded to 60 bytes; NVSP
// SEND_RNDIS_PKT {u32 channel_type 0, u32 section index, u32 section size}
// goes in band with a completion requested.
// ----------------------------------------------------------------------------
        .type netvsc_tx, %function
netvsc_tx:
        ENTER
        mov     x19, x0
        mov     x20, x1
        ADRL    x21, g_nv
        cmp     x20, #FRAME_MAX
        b.hi    .Lt_drop
        cmp     x20, #14
        b.lo    .Lt_drop
        mov     x22, #60
        cmp     x20, x22
        csel    x22, x20, x22, hs               // length on the wire
        add     x9, x22, #44
        ldr     x10, [x21, #NV_SECT_SIZE]
        cmp     x9, x10
        b.hi    .Lt_drop
        bl      nv_section
        tbz     x0, #63, 1f
        bl      nv_reap
        bl      nv_section
        tbnz    x0, #63, .Lt_drop
1:      mov     x23, x0
        ldr     x24, [x21, #NV_SEND]
        ldr     x10, [x21, #NV_SECT_SIZE]
        madd    x24, x23, x10, x24
        mov     w9, #1                          // RNDIS_MSG_PACKET
        add     w10, w22, #44
        stp     w9, w10, [x24]
        mov     w9, #36                         // data follows the header
        stp     w9, w22, [x24, #8]
        stp     xzr, xzr, [x24, #16]
        str     xzr, [x24, #32]
        str     wzr, [x24, #40]
        add     x0, x24, #44
        mov     x1, x19
        mov     x2, x20
        bl      k_memcpy
        subs    x2, x22, x20
        b.eq    2f
        mov     w1, #0
        bl      k_memset
2:      mov     w0, #NVSP_RNDIS_PKT
        bl      nv_msg
        stp     wzr, w23, [x0, #4]              // data channel, section
        add     w9, w22, #44
        str     w9, [x0, #12]
        mov     x1, x23
        movk    x1, #0x5458, lsl #32
        mov     w2, #1
        mov     x3, #NVSP_SIZE
        mov     w4, #PKT_INBAND
        bl      nv_pkt
        cbz     x0, 9f
        lsr     x9, x23, #6                     // not sent: the section is free
        add     x10, x21, #NV_FREE
        ldr     x11, [x10, x9, lsl #3]
        mov     x12, #1
        lsl     x12, x12, x23
        orr     x11, x11, x12
        str     x11, [x10, x9, lsl #3]
.Lt_drop:
        mov     x0, #1
9:      LEAVE
        .size netvsc_tx, . - netvsc_tx

// ----------------------------------------------------------------------------
// netvsc_probe() -> x0 = 0 up, 1 no such card (not on Hyper-V, or no network
// channel), 2 found but not started
// ----------------------------------------------------------------------------
        .type netvsc_probe, %function
netvsc_probe:
        ENTER
        bl      vmbus_init
        cbnz    x0, .Lno
        ADRL    x0, nv_guid
        bl      vmbus_find
        cbnz    x0, 1f
        KPUTS   "netvsc: the host offers no network channel\n"
        b       .Lno
1:      mov     x19, x0                         // offer
        ADRL    x20, g_nv
        mov     x0, x20
        mov     x1, x19
        mov     x2, #RING_PAGES
        mov     x3, #RING_PAGES
        bl      vmbus_open
        cbz     x0, 2f
        ADRL    x0, s_e_open
        b       .Lfail

        // ---- NVSP version: INIT {u32 min, u32 max}, answer {u32 negotiated,
        // u32 max_mdl_chain_len, u32 status 1} ----
2:      ADRL    x21, nv_versions
        ADRL    x22, g_nv_resp
3:      ldr     w23, [x21], #4
        cbnz    w23, 4f
        ADRL    x0, s_e_ver
        b       .Lfail
4:      mov     w0, #NVSP_INIT
        bl      nv_msg
        stp     w23, w23, [x0, #4]
        mov     w0, #1
        bl      nv_request
        cbz     x0, 5f
        ADRL    x0, s_e_init
        b       .Lfail
5:      ldr     w9, [x22, #12]
        cmp     w9, #1
        b.ne    3b
        str     x23, [x20, #NV_VER]
        // SEND_NDIS_CONFIG {u32 mtu, u32 reserved, u64 capabilities}: 802.1Q
        // as Linux and FreeBSD set it, SR-IOV left clear. Not for version 1.
        cmp     w23, #2
        b.eq    6f
        mov     w0, #NVSP_NDIS_CONFIG
        bl      nv_msg
        mov     w9, #FRAME_MAX
        str     w9, [x0, #4]
        mov     w9, #(1 << 3)
        str     w9, [x0, #12]
        mov     w0, #0
        bl      nv_request
        cbnz    x0, .Lsend
        // SEND_NDIS_VER {u32 major, u32 minor}: 6.30 from NVSP 5, else 6.1
6:      mov     w0, #NVSP_NDIS_VER
        bl      nv_msg
        mov     w9, #6
        mov     w10, #30
        mov     w11, #1
        mov     w12, #0x40000
        cmp     w23, w12
        csel    w10, w10, w11, hi
        stp     w9, w10, [x0, #4]
        mov     w0, #0
        bl      nv_request
        cbnz    x0, .Lsend

        // ---- receive buffer: {u32 gpadl, u16 id}; answer {u32 status,
        // u32 num_sections, {u32 offset, u32 sub_alloc_size,
        // u32 num_sub_allocs, u32 end_offset}} ----
        mov     x0, #RECV_BYTES
        bl      plat_alloc
        cbz     x0, .Lmem
        str     x0, [x20, #NV_RECV]
        mov     x1, x0
        mov     x0, x19
        mov     x2, #RECV_BYTES
        bl      vmbus_gpadl
        cbz     x0, .Lgpadl
        mov     x24, x0
        mov     w0, #NVSP_RECV_BUF
        bl      nv_msg
        str     w24, [x0, #4]
        mov     w9, #RECV_BUF_ID
        strh    w9, [x0, #8]
        mov     w0, #1
        bl      nv_request
        cbnz    x0, .Lbuf
        ldr     w9, [x22, #4]
        cmp     w9, #1
        b.ne    .Lbuf
        ldr     w25, [x22, #16]                 // for the console line
        ldr     w26, [x22, #20]

        // ---- send buffer: {u32 gpadl, u16 id 0}; answer {u32 status,
        // u32 section_size} ----
        mov     x0, #SEND_BYTES
        bl      plat_alloc
        cbz     x0, .Lmem
        str     x0, [x20, #NV_SEND]
        mov     x1, x0
        mov     x0, x19
        mov     x2, #SEND_BYTES
        bl      vmbus_gpadl
        cbz     x0, .Lgpadl
        mov     x24, x0
        mov     w0, #NVSP_SEND_BUF
        bl      nv_msg
        str     w24, [x0, #4]
        mov     w0, #1
        bl      nv_request
        cbnz    x0, .Lbuf
        ldr     w9, [x22, #4]
        cmp     w9, #1
        b.ne    .Lbuf
        ldr     w27, [x22, #8]                  // section size
        cmp     w27, #FRAME_MAX + 44
        b.lo    .Lbuf
        mov     x9, #SEND_BYTES
        cmp     x27, x9
        b.hi    .Lbuf
        str     x27, [x20, #NV_SECT_SIZE]
        udiv    x9, x9, x27
        mov     x10, #MAX_SECTIONS
        cmp     x9, x10
        csel    x9, x9, x10, lo
        str     x9, [x20, #NV_NSECT]
        mov     x10, #-1                        // sections 0 .. n-1 are free
        mov     x11, #0
        cmp     x9, #64
        b.lo    7f
        sub     x9, x9, #64
        mov     x11, #-1
        cmp     x9, #64
        b.hs    8f
        lsl     x11, x11, x9
        mvn     x11, x11
        b       8f
7:      lsl     x10, x10, x9
        mvn     x10, x10
8:      stp     x10, x11, [x20, #NV_FREE]

        // ---- RNDIS: every message is {u32 type, u32 length, u32 request id,
        // ...}; a completion repeats the id and has a status of 0 ----
        mov     x0, #4096
        bl      plat_alloc
        cbz     x0, .Lmem
        str     x0, [x20, #NV_CTL]
        mov     x28, x0
        ADRL    x24, g_nv_rn
        // INITIALIZE {id, major 1, minor 0, max transfer size}
        mov     w9, #2
        mov     w10, #24
        stp     w9, w10, [x28]
        mov     w9, #1
        stp     w9, w9, [x28, #8]
        mov     w10, #0x4000
        stp     wzr, w10, [x28, #16]
        mov     x0, #24
        ldr     w1, =0x80000002
        bl      nv_rndis_req
        cbnz    x0, .Lrndis
        ldr     w9, [x24, #12]
        cbnz    w9, .Lrndis
        // QUERY {id, oid, info_buflen 0, info_buf_offset 20, 0}: the
        // permanent address; answer {id, status, info_buflen, info_buf_offset}
        mov     w9, #4
        mov     w10, #28
        stp     w9, w10, [x28]
        mov     w9, #2
        ldr     w10, =0x01010101
        stp     w9, w10, [x28, #8]
        mov     w10, #20
        stp     wzr, w10, [x28, #16]
        str     wzr, [x28, #24]
        mov     x0, #28
        ldr     w1, =0x80000004
        bl      nv_rndis_req
        cbnz    x0, .Lrndis
        ldr     w9, [x24, #12]
        cbnz    w9, .Lrndis
        ldp     w9, w10, [x24, #16]             // length, offset from byte 8
        cmp     w9, #6
        b.lo    .Lrndis
        add     x10, x10, #8
        add     x11, x10, #6
        cmp     x11, #RN_MAX
        b.hi    .Lrndis
        add     x10, x24, x10
        ldr     w9, [x10]
        ldrh    w11, [x10, #4]
        ADRL    x10, netvsc_mac
        str     w9, [x10]
        strh    w11, [x10, #4]
        // SET {id, oid, info_buflen 4, info_buf_offset 20, 0, value}: the
        // packet filter: directed | all multicast | broadcast
        mov     w9, #5
        mov     w10, #32
        stp     w9, w10, [x28]
        mov     w9, #3
        ldr     w10, =0x0001010E
        stp     w9, w10, [x28, #8]
        mov     w9, #4
        mov     w10, #20
        stp     w9, w10, [x28, #16]
        mov     w10, #0xD
        stp     wzr, w10, [x28, #24]
        mov     x0, #32
        ldr     w1, =0x80000005
        bl      nv_rndis_req
        cbnz    x0, .Lrndis
        ldr     w9, [x24, #12]
        cbnz    w9, .Lrndis

        // QUERY of the media state (0: connected), for the console line only
        mov     w9, #4
        mov     w10, #28
        stp     w9, w10, [x28]
        mov     w9, #4
        ldr     w10, =0x00010114
        stp     w9, w10, [x28, #8]
        mov     w10, #20
        stp     wzr, w10, [x28, #16]
        str     wzr, [x28, #24]
        mov     x0, #28
        ldr     w1, =0x80000004
        bl      nv_rndis_req
        mov     x19, #2                         // 2: not answered
        cbnz    x0, 81f
        ldr     w9, [x24, #12]
        cbnz    w9, 81f
        ldp     w9, w10, [x24, #16]
        cmp     w9, #4
        b.lo    81f
        add     x10, x10, #8
        add     x11, x10, #4
        cmp     x11, #RN_MAX
        b.hi    81f
        ldr     w19, [x24, x10]
        cmp     w19, #0
        cset    x19, ne
81:
        KPUTS   "netvsc: up, nvsp "
        lsr     x0, x23, #16
        bl      kputu
        KPUTS   "."
        and     x0, x23, #0xFFFF
        bl      kputu
        KPUTS   ", receive "
        mov     x0, x26
        bl      kputu
        KPUTS   " x "
        mov     x0, x25
        bl      kputu
        KPUTS   ", send "
        ldr     x0, [x20, #NV_NSECT]
        bl      kputu
        KPUTS   " x "
        mov     x0, x27
        bl      kputu
        cbz     x19, 82f
        cmp     x19, #1
        b.ne    83f
        KPUTS   ", media disconnected"
        b       83f
82:     KPUTS   ", media connected"
83:     KPUTS   "\n"
        mov     x0, #0
        b       9f
.Lsend: ADRL    x0, s_e_send
        b       .Lfail
.Lmem:  ADRL    x0, s_e_mem
        b       .Lfail
.Lgpadl:
        ADRL    x0, s_e_gpadl
        b       .Lfail
.Lbuf:  ADRL    x0, s_e_buf
        b       .Lfail
.Lrndis:
        ADRL    x0, s_e_rndis
.Lfail: mov     x19, x0
        KPUTS   "netvsc: "
        mov     x0, x19
        bl      kputs
        KPUTS   "\n"
        mov     x0, #2
        b       9f
.Lno:   mov     x0, #1
9:      LEAVE
        .size netvsc_probe, . - netvsc_probe
        .ltorg

        .section .rodata
        .balign 4
nv_versions:    .long 0x60001, 0x60000, 0x50000, 0x40000, 0x30002, 2, 0
// interface type f8615163-df3e-46c5-913f-f2d2f965ed0e ([linux] HV_NIC_GUID)
nv_guid:        .byte 0x63, 0x51, 0x61, 0xf8, 0x3e, 0xdf, 0xc5, 0x46
                .byte 0x91, 0x3f, 0xf2, 0xd2, 0xf9, 0x65, 0xed, 0x0e
s_e_open:       .asciz "the channel did not open"
s_e_ver:        .asciz "the host accepts none of the NVSP versions"
s_e_init:       .asciz "no answer to NVSP INIT"
s_e_send:       .asciz "the ring to the host is full"
s_e_mem:        .asciz "no memory"
s_e_gpadl:      .asciz "the host did not take a buffer's page list"
s_e_buf:        .asciz "the host refused the receive or send buffer"
s_e_rndis:      .asciz "RNDIS initialization failed"

        .bss
        .balign 8
g_nv:           .skip NV_SIZE
netvsc_mac:     .skip 8
g_nv_msg:       .skip NVSP_SIZE
g_nv_resp:      .skip NVSP_SIZE
g_nv_rn:        .skip RN_MAX
g_nv_pkt:       .skip PKT_BUF
