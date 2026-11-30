// ============================================================================
// vmbus.s -- Hyper-V guest basics and VMBus, the bus that carries a Hyper-V
// (Azure) guest's synthetic devices. Polled: no interrupt is taken.
//
// Written from
//   [linux] arch/arm64/hyperv/{mshyperv.c,hv_core.c}, asm/hyperv-tlfs.h,
//           include/asm-generic/hyperv-tlfs.h, include/linux/hyperv.h,
//           drivers/hv/{hv.c,connection.c,channel.c,channel_mgmt.c,
//           ring_buffer.c} (v6.6)
//   [tlfs]  Hypervisor Top-Level Functional Specification, "Inter-partition
//           communication" (SynIC, messages, EOM)
//
// Detection  The FADT's hypervisor vendor identity is "MsHyperV" and the
//            image runs at EL1 ([linux] hyperv_init).
// Hypercall  hv_call.s. Synthetic registers are read and written with the
//            fast hypercalls HvGetVpRegisters / HvSetVpRegisters.
// SynIC      The guest gives the hypervisor a message page (SIMP). VMBus
//            control messages arrive in slot 2 of it (SINT2). SINT2 is set
//            to polling mode ([tlfs]: "the effect of unmasking an interrupt
//            source, except that an actual interrupt is not generated"), so
//            the slot is simply read. After a message is taken the slot's
//            type is cleared and EOM is written, which lets the next queued
//            message in. Should the hypervisor refuse the polling bit, or
//            no answer arrive in polling mode, SINT2 is unmasked without it:
//            the interrupt it then raises stays pending at the masked CPU
//            and nothing else changes.
// VMBus      INITIATE_CONTACT (newest protocol version first), REQUESTOFFERS,
//            one OFFERCHANNEL per device, ALLOFFERS_DELIVERED. A channel is
//            two ring buffers in guest memory, described to the host by a
//            GPADL (list of page frame numbers) and opened with OPENCHANNEL.
//            Control messages go out with HvPostMessage; the host is told
//            about new ring data with HvSignalEvent. Nothing tells the guest:
//            the inbound ring's write index is read.
//
// Ring buffer ([linux] struct hv_ring_buffer): one 4 KiB header page
// {u32 write_index, u32 read_index, u32 interrupt_mask, u32 pending_send_sz,
// u32 reserved[12], u32 feature_bits}, then the data area. A packet is
// {u16 type, u16 offset8, u16 len8, u16 flags, u64 transaction id}, its
// payload, padding to 8 bytes, and 8 more bytes (the writer's old write
// index << 32) that len8 does not count. The ring is never filled completely.
//
// What comes from the host (ring indices, lengths, message fields) is
// checked before use, and the image's own ring indices are kept outside the
// shared pages.
// ============================================================================

        .include "bm.inc"
        .include "hv.inc"

        .equ    HVCALL_POST_MESSAGE,    0x5C
        .equ    HVCALL_SIGNAL_EVENT,    0x5D
        .equ    HV_FAST,                (1 << 16)
        .equ    REG_VERSION,            0x00000100
        .equ    REG_GUEST_OSID,         0x00090002
        .equ    REG_VP_INDEX,           0x00090003
        .equ    REG_SINT2,              0x000A0002
        .equ    REG_SCONTROL,           0x000A0010
        .equ    REG_SIEFP,              0x000A0012
        .equ    REG_SIMP,               0x000A0013
        .equ    REG_EOM,                0x000A0014
        .equ    SINT_POLLING,           (1 << 18)
        .equ    DEFAULT_INTID,          18
        // channel messages
        .equ    MSG_OFFER,              1
        .equ    MSG_RESCIND,            2
        .equ    MSG_REQUESTOFFERS,      3
        .equ    MSG_ALLOFFERS,          4
        .equ    MSG_OPEN,               5
        .equ    MSG_OPEN_RESULT,        6
        .equ    MSG_GPADL_HEADER,       8
        .equ    MSG_GPADL_BODY,         9
        .equ    MSG_GPADL_CREATED,      10
        .equ    MSG_INITIATE,           14
        .equ    MSG_VERSION_RESPONSE,   15
        .equ    MSG_BYTES,              240
        .equ    MAX_OFFERS,             32
        .equ    FIRST_GPADL,            0xE1E10
        // g_hv
        .equ    HV_STATE,       0               // 0 not tried, 1 connected, 2 failed
        .equ    HV_VP,          8               // this core's virtual processor index
        .equ    HV_SIMP,        16              // message page
        .equ    HV_POST,        24              // input page of HvPostMessage
        .equ    HV_INT,         32              // interrupt page (protocols before 5.0)
        .equ    HV_MON,         40              // two monitor pages
        .equ    HV_CONN,        48              // connection id for HvPostMessage
        .equ    HV_VER,         56
        .equ    HV_GPADL,       64              // next GPADL handle
        .equ    HV_NOFFER,      72
        .equ    HV_TRACE,       80
        .equ    HV_SIZE,        88

        .text
        .global hv_detect, hv_delay, vmbus_init, vmbus_find, vmbus_gpadl, vmbus_open
        .global vmbus_write, vmbus_peek, vmbus_next, g_hv_trace

// hv_detect() -> x0 = 1 on Hyper-V. Clobbers x9-x13.
        .type hv_detect, %function
hv_detect:
        LDG     x0, g_hv_on
        cbnz    x0, 3f
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        LDG     x9, g_el2
        and     x9, x9, #0xFF
        cbnz    x9, 1f
        ldr     w0, =0x50434146                 // "FACP"
        bl      acpi_find
        cbz     x0, 1f
        ldr     w9, [x0, #4]
        cmp     w9, #276
        b.lo    1f
        add     x9, x0, #268                    // hypervisor vendor identity
        ldr     x9, [x9]
        ADRL    x10, s_mshv
        ldr     x10, [x10]
        cmp     x9, x10
        b.ne    1f
        mov     x0, #1
        b       2f
1:      mov     x0, #2
2:      STG     x0, g_hv_on
        ldp     x29, x30, [sp], #16
3:      cmp     x0, #1
        cset    x0, eq
        ret
        .size hv_detect, . - hv_detect
        .ltorg

// hv_setreg(w0 = register, x1 = value) -> x0 = status (0: done)
hv_setreg:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     x5, x1
        mov     w3, w0
        mov     x1, #-1                         // this partition
        mov     x2, #0xFFFFFFFE                 // this virtual processor
        mov     x4, #0
        mov     x6, #0
        ldr     x0, =0x100010051                // HvSetVpRegisters, fast, one element
        bl      hv_hvc
        and     x0, x0, #0xFFFF
        ldp     x29, x30, [sp], #16
        ret

// hv_getreg(w0 = register) -> x0 = value, x1 = its high half, x2 = status
hv_getreg:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     w3, w0
        mov     x1, #-1
        mov     x2, #0xFFFFFFFE
        mov     x4, #0
        mov     x5, #0
        mov     x6, #0
        ldr     x0, =0x100010050                // HvGetVpRegisters, fast, one element
        bl      hv_hvc
        and     x3, x0, #0xFFFF
        mov     x0, x1
        mov     x1, x2
        mov     x2, x3
        ldp     x29, x30, [sp], #16
        ret
        .ltorg

// hv_delay(x0 = nanoseconds): busy wait
        .type hv_delay, %function
hv_delay:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        bl      plat_clock_ns
        mov     x20, x0
1:      bl      plat_clock_ns
        sub     x0, x0, x20
        cmp     x0, x19
        b.lo    1b
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size hv_delay, . - hv_delay

// hv_post(x0 = channel message, x1 = length) -> x0 = hypervisor status.
// [linux] vmbus_post_msg: "insufficient buffers / memory" and, except for
// INITIATE_CONTACT, "invalid connection id" mean "too fast": wait and retry.
hv_post:
        ENTER
        mov     x19, x0
        mov     x20, x1
        ADRL    x21, g_hv
        mov     x22, #50000                     // first wait, ns
        mov     x23, #60                        // tries
1:      ldr     x24, [x21, #HV_POST]
        ldr     w9, [x21, #HV_CONN]
        stp     w9, wzr, [x24]                  // connection id, reserved
        mov     w9, #1                          // message type
        stp     w9, w20, [x24, #8]              // payload size
        add     x0, x24, #16
        mov     x1, x19
        mov     x2, x20
        bl      k_memcpy
        mov     x0, #HVCALL_POST_MESSAGE
        mov     x1, x24
        mov     x2, #0
        bl      hv_hvc
        and     x25, x0, #0xFFFF
        cbz     x25, 9f
        cmp     x25, #11
        b.eq    2f
        cmp     x25, #19
        b.eq    2f
        cmp     x25, #18
        b.ne    9f
        ldr     w9, [x19]
        cmp     w9, #MSG_INITIATE
        b.eq    9f
2:      subs    x23, x23, #1
        b.eq    9f
        mov     x0, x22
        bl      hv_delay
        lsl     x22, x22, #1
        ldr     x9, =20000000
        cmp     x22, x9
        csel    x22, x22, x9, lo
        b       1b
9:      mov     x0, x25
        LEAVE
        .ltorg

// hv_msg(x0 = buffer of MSG_BYTES) -> x0 = 1 if a channel message was taken
// from the message slot (the buffer is zero behind its payload)
hv_msg:
        ENTER
        mov     x19, x0
        ADRL    x20, g_hv
        ldr     x21, [x20, #HV_SIMP]
        add     x21, x21, #2 * 256              // slot of SINT2
        ldr     w22, [x21]                      // message type, 0: empty
        cbz     w22, 8f
        ldrb    w23, [x21, #4]                  // payload size
        mov     w9, #MSG_BYTES
        cmp     w23, w9
        csel    w23, w23, w9, lo
        mov     x0, x19
        mov     w1, #0
        mov     x2, #MSG_BYTES
        bl      k_memset
        mov     x0, x19
        add     x1, x21, #16
        mov     x2, x23
        bl      k_memcpy
        str     wzr, [x21]
        dmb     ish
        ldr     w0, =REG_EOM
        mov     x1, #0
        bl      hv_setreg
        cmp     w22, #1                         // a channel message
        b.ne    8f
        ldr     x9, [x20, #HV_TRACE]
        cbz     x9, 1f
        KPUTS   "vmbus: message "
        ldr     w0, [x19]
        bl      kputu
        KPUTS   "\n"
1:      mov     x0, #1
        b       9f
8:      mov     x0, #0
9:      LEAVE
        .ltorg

// vmbus_wait(w0 = message type, x1 = buffer, x2 = timeout in ns) -> x0 = 0
// when that message is in the buffer. Offers that arrive meanwhile are kept,
// other messages dropped.
vmbus_wait:
        ENTER
        mov     w19, w0
        mov     x20, x1
        mov     x21, x2
        bl      plat_clock_ns
        mov     x22, x0
1:      mov     x0, x20
        bl      hv_msg
        cbz     x0, 2f
        ldr     w9, [x20]
        cmp     w9, w19
        b.eq    8f
        cmp     w9, #MSG_OFFER
        b.ne    1b
        mov     x0, x20
        bl      vmbus_offer
        b       1b
2:      bl      plat_clock_ns
        sub     x0, x0, x22
        cmp     x0, x21
        b.lo    1b
        mov     x0, #1
        b       9f
8:      mov     x0, #0
9:      LEAVE

// vmbus_offer(x0 = OFFERCHANNEL message): remember the channel.
// [linux] struct vmbus_channel_offer_channel: header 8; interface type GUID
// at 8, instance GUID at 24, sub_channel_index u16 at 180, child_relid u32
// at 184, monitor_allocated bit 0 of byte 189, is_dedicated_interrupt bit 0
// of the u16 at 190, connection_id u32 at 192.
vmbus_offer:
        ENTER
        mov     x19, x0
        ADRL    x20, g_hv
        ldr     x21, [x20, #HV_NOFFER]
        cmp     x21, #MAX_OFFERS
        b.hs    9f
        ADRL    x22, g_offers
        mov     x9, #OF_SIZE
        madd    x22, x21, x9, x22
        mov     x0, x22
        add     x1, x19, #8
        mov     x2, #32
        bl      k_memcpy
        ldr     w9, [x19, #184]
        str     w9, [x22, #OF_RELID]
        ldr     w9, [x19, #192]
        str     w9, [x22, #OF_CONN]
        ldrh    w9, [x19, #190]
        and     w9, w9, #1
        str     w9, [x22, #OF_DEDICATED]
        ldrh    w9, [x19, #180]
        str     w9, [x22, #OF_SUB]
        add     x21, x21, #1
        str     x21, [x20, #HV_NOFFER]
        ldr     x9, [x20, #HV_TRACE]
        cbz     x9, 9f
        KPUTS   "vmbus: channel "
        ldr     w0, [x22, #OF_RELID]
        bl      kputu
        KPUTS   " type "
        ldr     x0, [x22, #OF_TYPE]
        bl      kputx
        KPUTS   " "
        ldr     x0, [x22, #OF_TYPE + 8]
        bl      kputx
        KPUTS   " sub "
        ldr     w0, [x22, #OF_SUB]
        bl      kputu
        KPUTS   "\n"
9:      LEAVE

// vmbus_intid() -> x0 = the interrupt number the ACPI tables give the VMBus
// device (the first Extended Interrupt descriptor after its "VMBUS" _HID in
// the DSDT), or DEFAULT_INTID. It only fills the vector field of SINT2.
vmbus_intid:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ldr     w0, =0x50434146                 // "FACP"
        bl      acpi_find
        cbz     x0, 8f
        mov     x9, x0
        mov     x0, #0
        ldr     w10, [x9, #4]
        cmp     w10, #148
        b.lo    1f
        ldur    x0, [x9, #140]                  // X_DSDT
1:      cbnz    x0, 2f
        ldr     w0, [x9, #40]                   // DSDT
        cbz     x0, 8f
2:      ldr     w10, [x0, #4]
        cmp     w10, #48
        b.lo    8f
        add     x10, x0, x10
        sub     x10, x10, #12                   // last place a match may start
        add     x9, x0, #36
3:      cmp     x9, x10                         // "VMBUS" or "VMBus"
        b.hs    8f
        ldrb    w11, [x9], #1
        cmp     w11, #'V'
        b.ne    3b
        ldrb    w11, [x9]
        cmp     w11, #'M'
        b.ne    3b
        ldrb    w11, [x9, #1]
        cmp     w11, #'B'
        b.ne    3b
        ldrb    w11, [x9, #2]
        orr     w11, w11, #0x20
        cmp     w11, #'u'
        b.ne    3b
        ldrb    w11, [x9, #3]
        orr     w11, w11, #0x20
        cmp     w11, #'s'
        b.ne    3b
        add     x12, x9, #512                   // the descriptor follows closely
        cmp     x12, x10
        csel    x10, x12, x10, lo
4:      cmp     x9, x10                         // 0x89, length 6, flags, count 1, number
        b.hs    8f
        ldrb    w11, [x9], #1
        cmp     w11, #0x89
        b.ne    4b
        ldrh    w11, [x9]
        cmp     w11, #6
        b.ne    4b
        ldrb    w11, [x9, #3]
        cmp     w11, #1
        b.ne    4b
        ldur    w0, [x9, #4]
        cmp     w0, #16
        b.lo    8f
        cmp     w0, #255
        b.ls    9f
8:      mov     x0, #DEFAULT_INTID
9:      ldp     x29, x30, [sp], #16
        ret
        .ltorg

// ----------------------------------------------------------------------------
// vmbus_init() -> x0 = 0 when the bus is connected and the offers are in
// g_offers. Runs once; later calls return the first result. Not on Hyper-V:
// 1, and nothing is printed.
// ----------------------------------------------------------------------------
        .type vmbus_init, %function
vmbus_init:
        ENTER
        ADRL    x19, g_hv
        ldr     x0, [x19, #HV_STATE]
        cbnz    x0, .Lvi_ret
        mov     x9, #2
        str     x9, [x19, #HV_STATE]
        bl      hv_detect
        cbz     x0, .Lvi_state
        ADRL    x9, g_cfg
        ldr     x0, [x9, #CFG_TRACE]
        bl      cfg_num
        str     x0, [x19, #HV_TRACE]
        ldr     x9, =FIRST_GPADL
        str     x9, [x19, #HV_GPADL]
        mov     x0, #7 * 4096
        bl      plat_alloc
        cbnz    x0, 1f
        KPUTS   "hyperv: no memory\n"
        b       .Lvi_state
1:      mov     x20, x0
        str     x20, [x19, #HV_SIMP]
        add     x9, x20, #2 * 4096              // (page 1: event flags)
        str     x9, [x19, #HV_POST]
        add     x9, x20, #3 * 4096
        str     x9, [x19, #HV_INT]
        add     x9, x20, #4 * 4096
        str     x9, [x19, #HV_MON]              // page 6: outgoing messages
        add     x9, x20, #6 * 4096
        STG     x9, g_vm_out

        // guest OS id: open source, vendor field as Linux sets it, a version
        ldr     w0, =REG_GUEST_OSID
        ldr     x1, =0x8100000606000000
        bl      hv_setreg
        cbz     x0, 2f
        mov     x21, x0
        KPUTS   "hyperv: hypercall refused, status "
        mov     x0, x21
        bl      kputu
        KPUTS   "\n"
        b       .Lvi_state
2:      ldr     w0, =REG_VP_INDEX
        bl      hv_getreg
        and     x0, x0, #0xFFFFFFFF
        str     x0, [x19, #HV_VP]
        ldr     w0, =REG_VERSION
        bl      hv_getreg
        mov     x21, x0
        KPUTS   "hyperv: host "
        lsr     x0, x21, #48
        bl      kputu
        KPUTS   "."
        ubfx    x0, x21, #32, #16
        bl      kputu
        KPUTS   "."
        and     x0, x21, #0xFFFFFFFF
        bl      kputu
        KPUTS   ", vp "
        ldr     x0, [x19, #HV_VP]
        bl      kputu

        ldr     w0, =REG_SIMP
        orr     x1, x20, #1
        bl      hv_setreg
        mov     x22, x0
        ldr     w0, =REG_SIEFP
        add     x1, x20, #4096
        orr     x1, x1, #1
        bl      hv_setreg
        orr     x22, x22, x0
        bl      vmbus_intid
        mov     x21, x0
        mov     x27, #1                         // SINT2 in polling mode
        ldr     w0, =REG_SINT2
        orr     x1, x21, #SINT_POLLING
        bl      hv_setreg
        cbz     x0, 3f
        mov     x27, #0
        KPUTS   ", no polling mode"
        ldr     w0, =REG_SINT2
        mov     x1, x21
        bl      hv_setreg
        orr     x22, x22, x0
3:      ldr     w0, =REG_SCONTROL
        mov     x1, #1
        bl      hv_setreg
        orr     x22, x22, x0
        KPUTS   ", sint2 vector "
        mov     x0, x21
        bl      kputu
        KPUTS   "\n"
        cbz     x22, 4f
        KPUTS   "hyperv: the message page could not be set up\n"
        b       .Lvi_state

        // ---- INITIATE_CONTACT, newest version first -------------------------
        // [linux] struct vmbus_channel_initiate_contact: header 8, u32 version,
        // u32 target_vcpu, {u8 msg_sint, u8 msg_vtl, ..} or u64 interrupt_page,
        // u64 monitor_page1, u64 monitor_page2. From 5.0 on the message goes
        // to connection 4 and the answer names the connection to use next.
4:      ADRL    x23, vm_versions
        LDG     x24, g_vm_out
        ADRL    x25, g_vm_in
5:      ldr     w26, [x23], #4
        cbnz    w26, 6f
        KPUTS   "vmbus: the host accepts none of the protocol versions\n"
        b       .Lvi_state
6:      mov     x0, x24
        mov     w1, #0
        mov     x2, #MSG_BYTES
        bl      k_memset
        mov     w9, #MSG_INITIATE
        str     w9, [x24]
        str     w26, [x24, #8]
        ldr     x9, [x19, #HV_VP]
        str     w9, [x24, #12]
        mov     x9, #2                          // msg_sint 2, msg_vtl 0
        mov     x10, #4
        lsr     w11, w26, #16
        cmp     w11, #5
        b.hs    7f
        ldr     x9, [x19, #HV_INT]
        mov     x10, #1
7:      str     x9, [x24, #16]
        str     x10, [x19, #HV_CONN]
        ldr     x9, [x19, #HV_MON]
        str     x9, [x24, #24]
        add     x9, x9, #4096
        str     x9, [x24, #32]
        mov     x0, x24
        mov     x1, #40
        bl      hv_post
        cbnz    x0, 5b                          // (18: no such connection on this host)
        mov     w0, #MSG_VERSION_RESPONSE
        mov     x1, x25
        ldr     x2, =5000000000
        bl      vmbus_wait
        cbz     x0, 8f
        cbz     x27, 71f
        // nothing came in polling mode: unmask SINT2 the ordinary way, look
        // for the answer again, then start over
        KPUTS   "vmbus: no message in polling mode, SINT2 unmasked\n"
        mov     x27, #0
        ldr     w0, =REG_SINT2
        mov     x1, x21
        bl      hv_setreg
        mov     w0, #MSG_VERSION_RESPONSE
        mov     x1, x25
        ldr     x2, =2000000000
        bl      vmbus_wait
        cbz     x0, 8f
        ADRL    x23, vm_versions
        b       5b
71:     KPUTS   "vmbus: no answer to INITIATE_CONTACT\n"
        b       .Lvi_state
8:      ldrb    w9, [x25, #8]                   // version_supported
        cbz     w9, 5b
        str     x26, [x19, #HV_VER]
        lsr     w11, w26, #16
        cmp     w11, #5
        b.lo    10f
        ldr     w9, [x25, #12]                  // msg_conn_id
        str     x9, [x19, #HV_CONN]

        // ---- offers ---------------------------------------------------------
10:     mov     x0, x24
        mov     w1, #0
        mov     x2, #MSG_BYTES
        bl      k_memset
        mov     w9, #MSG_REQUESTOFFERS
        str     w9, [x24]
        mov     x0, x24
        mov     x1, #8
        bl      hv_post
        cbnz    x0, 11f
        mov     w0, #MSG_ALLOFFERS
        mov     x1, x25
        ldr     x2, =10000000000
        bl      vmbus_wait
        cbz     x0, 12f
11:     KPUTS   "vmbus: the offers did not arrive\n"
        b       .Lvi_state
12:     KPUTS   "vmbus: version "
        lsr     x0, x26, #16
        bl      kputu
        KPUTS   "."
        and     x0, x26, #0xFFFF
        bl      kputu
        KPUTS   ", "
        ldr     x0, [x19, #HV_NOFFER]
        bl      kputu
        KPUTS   " channels\n"
        mov     x9, #1
        str     x9, [x19, #HV_STATE]
.Lvi_state:
        ldr     x0, [x19, #HV_STATE]
.Lvi_ret:
        sub     x0, x0, #1
        LEAVE
        .size vmbus_init, . - vmbus_init
        .ltorg

// vmbus_find(x0 = interface type GUID, 16 bytes) -> x0 = offer (OF_*) of the
// first primary channel of that type, or 0
        .type vmbus_find, %function
vmbus_find:
        ENTER
        mov     x19, x0
        ADRL    x20, g_offers
        LDG     x21, g_hv + HV_NOFFER
1:      cbz     x21, 8f
        ldr     w9, [x20, #OF_SUB]
        cbnz    w9, 2f
        mov     x0, x20
        mov     x1, x19
        mov     x2, #16
        bl      k_memeq
        cbnz    x0, 3f
2:      add     x20, x20, #OF_SIZE
        sub     x21, x21, #1
        b       1b
3:      mov     x0, x20
        b       9f
8:      mov     x0, #0
9:      LEAVE
        .size vmbus_find, . - vmbus_find

// ----------------------------------------------------------------------------
// vmbus_gpadl(x0 = offer, x1 = buffer, x2 = bytes) -> x0 = GPADL handle, or
// 0. Buffer and size are multiples of 4 KiB; at most 4096 pages.
// [linux] create_gpadl_header: GPADL_HEADER {header 8, u32 child_relid,
// u32 gpadl, u16 range_buflen = 8 + 8 * pages, u16 rangecount = 1,
// {u32 byte_count, u32 byte_offset = 0, u64 pfn[]}} carries the first 26
// frame numbers, each GPADL_BODY {header 8, u32 msgnumber, u32 gpadl,
// u64 pfn[]} 28 more. The host answers GPADL_CREATED {u32 child_relid,
// u32 gpadl, u32 creation_status}.
// ----------------------------------------------------------------------------
        .type vmbus_gpadl, %function
vmbus_gpadl:
        ENTER
        mov     x19, x0
        lsr     x20, x1, #12                    // first frame number
        lsr     x21, x2, #12                    // pages
        mov     x27, x2
        cbz     x21, .Lg_fail
        cmp     x21, #4096
        b.hi    .Lg_fail
        ADRL    x22, g_hv
        ldr     x23, [x22, #HV_GPADL]
        add     x9, x23, #1
        str     x9, [x22, #HV_GPADL]
        LDG     x24, g_vm_out
        mov     x0, x24
        mov     w1, #0
        mov     x2, #MSG_BYTES
        bl      k_memset
        mov     w9, #MSG_GPADL_HEADER
        str     w9, [x24]
        ldr     w9, [x19, #OF_RELID]
        str     w9, [x24, #8]
        str     w23, [x24, #12]
        lsl     w9, w21, #3
        add     w9, w9, #8
        strh    w9, [x24, #16]
        mov     w9, #1
        strh    w9, [x24, #18]
        str     w27, [x24, #20]
        mov     x25, #26
        cmp     x21, x25
        csel    x25, x21, x25, lo
        mov     x9, #0
        add     x11, x24, #28
1:      cmp     x9, x25
        b.hs    2f
        add     x10, x20, x9
        str     x10, [x11, x9, lsl #3]
        add     x9, x9, #1
        b       1b
2:      mov     x0, x24
        lsl     x1, x25, #3
        add     x1, x1, #28
        bl      hv_post
        cbnz    x0, .Lg_fail
        mov     x26, x25                        // frame numbers sent
3:      cmp     x26, x21
        b.hs    6f
        sub     x25, x21, x26
        mov     x9, #28
        cmp     x25, x9
        csel    x25, x25, x9, lo
        mov     w9, #MSG_GPADL_BODY
        stp     w9, wzr, [x24]
        stp     wzr, w23, [x24, #8]
        mov     x9, #0
        add     x11, x24, #16
        add     x12, x20, x26
4:      cmp     x9, x25
        b.hs    5f
        add     x10, x12, x9
        str     x10, [x11, x9, lsl #3]
        add     x9, x9, #1
        b       4b
5:      mov     x0, x24
        lsl     x1, x25, #3
        add     x1, x1, #16
        bl      hv_post
        cbnz    x0, .Lg_fail
        add     x26, x26, x25
        b       3b
6:      ADRL    x25, g_vm_in
7:      mov     w0, #MSG_GPADL_CREATED
        mov     x1, x25
        ldr     x2, =10000000000
        bl      vmbus_wait
        cbnz    x0, .Lg_fail
        ldr     w9, [x25, #12]
        cmp     w9, w23
        b.ne    7b
        ldr     w9, [x25, #16]
        cbnz    w9, .Lg_fail
        mov     x0, x23
        b       9f
.Lg_fail:
        mov     x0, #0
9:      LEAVE
        .size vmbus_gpadl, . - vmbus_gpadl
        .ltorg

// ----------------------------------------------------------------------------
// vmbus_open(x0 = channel record (CH_*), x1 = offer, x2 = pages of the ring
// to the host, x3 = pages of the ring from the host; each count includes the
// header page) -> x0 = 0 when the channel is open.
// [linux] __vmbus_open: one GPADL covers both rings, the outgoing one first;
// OPENCHANNEL {header 8, u32 child_relid, u32 openid, u32 ring GPADL,
// u32 target_vp, u32 downstream_ringbuffer_pageoffset = pages of the
// outgoing ring, 120 bytes of user data}; the host answers OPENCHANNEL_RESULT
// {u32 child_relid, u32 openid, u32 status}.
// ----------------------------------------------------------------------------
        .type vmbus_open, %function
vmbus_open:
        ENTER
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x22, x3
        add     x0, x21, x22
        lsl     x0, x0, #12
        bl      plat_alloc
        cbz     x0, .Lo_fail
        mov     x23, x0
        add     x24, x23, x21, lsl #12
        mov     w9, #1
        str     w9, [x23, #64]                  // feature bits: pending_send_sz understood
        str     w9, [x24, #64]
        str     w9, [x24, #8]                   // no interrupt wanted for incoming data
        str     x23, [x19, #CH_OUT]
        sub     x9, x21, #1
        lsl     x9, x9, #12
        str     x9, [x19, #CH_OUT_SIZE]
        str     xzr, [x19, #CH_OUT_W]
        str     x24, [x19, #CH_IN]
        sub     x9, x22, #1
        lsl     x9, x9, #12
        str     x9, [x19, #CH_IN_SIZE]
        str     xzr, [x19, #CH_IN_R]
        str     xzr, [x19, #CH_CUR]
        ldr     w9, [x20, #OF_RELID]
        str     x9, [x19, #CH_RELID]
        ldr     w9, [x20, #OF_DEDICATED]
        str     x9, [x19, #CH_DEDICATED]
        ldr     w10, [x20, #OF_CONN]
        mov     x11, #2                         // the shared event connection
        cmp     x9, #0
        csel    x10, x10, x11, ne
        str     x10, [x19, #CH_SIG]
        mov     x0, x20
        mov     x1, x23
        add     x2, x21, x22
        lsl     x2, x2, #12
        bl      vmbus_gpadl
        cbz     x0, .Lo_fail
        mov     x25, x0
        LDG     x24, g_vm_out
        mov     x0, x24
        mov     w1, #0
        mov     x2, #MSG_BYTES
        bl      k_memset
        mov     w9, #MSG_OPEN
        str     w9, [x24]
        ldr     w9, [x20, #OF_RELID]
        stp     w9, w9, [x24, #8]               // child_relid, openid
        str     w25, [x24, #16]
        LDG     x9, g_hv + HV_VP
        str     w9, [x24, #20]
        str     w21, [x24, #24]
        mov     x0, x24
        mov     x1, #148
        bl      hv_post
        cbnz    x0, .Lo_fail
        ADRL    x25, g_vm_in
1:      mov     w0, #MSG_OPEN_RESULT
        mov     x1, x25
        ldr     x2, =10000000000
        bl      vmbus_wait
        cbnz    x0, .Lo_fail
        ldr     w9, [x25, #8]
        ldr     w10, [x20, #OF_RELID]
        cmp     w9, w10
        b.ne    1b
        ldr     w9, [x25, #16]
        cbnz    w9, .Lo_fail
        mov     x0, #0
        b       9f
.Lo_fail:
        mov     x0, #1
9:      LEAVE
        .size vmbus_open, . - vmbus_open
        .ltorg

// vmbus_signal(x0 = channel): tell the host the ring to it has new data.
// [linux] vmbus_set_event: HvSignalEvent on the channel's connection id; a
// channel without a dedicated interrupt also sets its bit in the second
// half of the interrupt page.
vmbus_signal:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ldr     x9, [x0, #CH_DEDICATED]
        cbnz    x9, 2f
        ldr     x9, [x0, #CH_RELID]
        LDG     x10, g_hv + HV_INT
        add     x10, x10, #2048
        lsr     x11, x9, #5
        add     x10, x10, x11, lsl #2
        and     w9, w9, #31
        mov     w11, #1
        lsl     w11, w11, w9
1:      ldxr    w12, [x10]
        orr     w12, w12, w11
        stxr    w13, w12, [x10]
        cbnz    w13, 1b
2:      ldr     x1, [x0, #CH_SIG]
        ldr     x0, =(HVCALL_SIGNAL_EVENT | HV_FAST)
        bl      hv_hvc
        ldp     x29, x30, [sp], #16
        ret
        .ltorg

// ring_put(x0 = data area, x1 = its size, x2 = offset, x3 = source,
// x4 = bytes) -> x2 = offset behind them. Clobbers x3, x4, x9.
ring_put:
1:      cbz     x4, 2f
        ldrb    w9, [x3], #1
        strb    w9, [x0, x2]
        add     x2, x2, #1
        cmp     x2, x1
        csel    x2, xzr, x2, hs
        sub     x4, x4, #1
        b       1b
2:      ret
// ring_get(x0 = data area, x1 = its size, x2 = offset, x3 = destination,
// x4 = bytes) -> x2 = offset behind them. Clobbers x3, x4, x9.
ring_get:
1:      cbz     x4, 2f
        ldrb    w9, [x0, x2]
        strb    w9, [x3], #1
        add     x2, x2, #1
        cmp     x2, x1
        csel    x2, xzr, x2, hs
        sub     x4, x4, #1
        b       1b
2:      ret

// ----------------------------------------------------------------------------
// vmbus_write(x0 = channel, x1 = first part, x2 = its length, x3 = second
// part, x4 = its length) -> x0 = 0 written, 1 no room. The two parts are one
// packet: the caller has put the descriptor (with len8 = the padded total
// / 8) at the start of the first. [linux] hv_ringbuffer_write,
// hv_signal_on_write: the host is signalled when the ring was empty and it
// has not masked the signal.
// ----------------------------------------------------------------------------
        .type vmbus_write, %function
vmbus_write:
        ENTER   16
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x22, x3
        mov     x23, x4
        ldr     x24, [x19, #CH_OUT]
        ldr     x25, [x19, #CH_OUT_SIZE]
        ldr     x26, [x19, #CH_OUT_W]
        ldr     w9, [x24, #4]                   // the host's read index
        cmp     x9, x25
        b.hs    8f
        subs    x10, x9, x26                    // free bytes
        b.hi    1f
        add     x10, x10, x25
1:      add     x27, x21, x23
        add     x27, x27, #7
        and     x27, x27, #~7
        add     x11, x27, #8
        cmp     x10, x11
        b.ls    8f
        add     x0, x24, #4096
        mov     x1, x25
        mov     x2, x26
        mov     x3, x20
        mov     x4, x21
        bl      ring_put
        mov     x3, x22
        mov     x4, x23
        bl      ring_put
        str     xzr, [sp, #96]
        add     x3, sp, #96
        add     x9, x21, x23
        sub     x4, x27, x9
        bl      ring_put
        lsl     x9, x26, #32
        str     x9, [sp, #96]
        add     x3, sp, #96
        mov     x4, #8
        bl      ring_put
        dmb     ish
        str     w2, [x24]
        str     x2, [x19, #CH_OUT_W]
        dmb     ish
        ldr     w9, [x24, #8]
        cbnz    w9, 2f
        ldr     w9, [x24, #4]
        cmp     w9, w26
        b.ne    2f
        mov     x0, x19
        bl      vmbus_signal
2:      mov     x0, #0
        b       9f
8:      mov     x0, #1
9:      LEAVE   16
        .size vmbus_write, . - vmbus_write

// ----------------------------------------------------------------------------
// vmbus_peek(x0 = channel, x1 = buffer, x2 = its size, at least 16)
//   -> x0 = length of the next packet from the host (descriptor included,
// trailer not), 0 if there is none. Up to the buffer's size of it is copied;
// the packet stays in the ring until vmbus_next.
// ----------------------------------------------------------------------------
        .type vmbus_peek, %function
vmbus_peek:
        ENTER
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        ldr     x22, [x19, #CH_IN]
        ldr     x23, [x19, #CH_IN_SIZE]
        ldr     x24, [x19, #CH_IN_R]
        ldr     w25, [x22]                      // the host's write index
        cmp     x25, x23
        b.hs    8f
        subs    x26, x25, x24                   // bytes waiting
        b.hs    1f
        add     x26, x26, x23
1:      cmp     x26, #24
        b.lo    8f
        add     x0, x22, #4096
        mov     x1, x23
        mov     x2, x24
        mov     x3, x20
        mov     x4, #16
        bl      ring_get
        ldrh    w9, [x20, #4]
        lsl     x27, x9, #3
        cmp     x27, #16
        b.lo    8f
        add     x9, x27, #8
        cmp     x9, x26
        b.hi    8f
        cmp     x27, x21
        csel    x4, x27, x21, lo
        sub     x4, x4, #16
        add     x3, x20, #16
        bl      ring_get
        str     x27, [x19, #CH_CUR]
        mov     x0, x27
        b       9f
8:      mov     x0, #0
9:      LEAVE
        .size vmbus_peek, . - vmbus_peek

// vmbus_next(x0 = channel): done with the packet vmbus_peek returned.
// [linux] hv_pkt_iter_close: a host that waits for room (pending_send_sz)
// is signalled; here on every packet while it waits.
        .type vmbus_next, %function
vmbus_next:
        ldr     x9, [x0, #CH_CUR]
        cbz     x9, 1f
        add     x9, x9, #8
        ldr     x10, [x0, #CH_IN_R]
        add     x10, x10, x9
        ldr     x11, [x0, #CH_IN_SIZE]
        cmp     x10, x11
        csel    x9, x11, xzr, hs
        sub     x10, x10, x9
        str     x10, [x0, #CH_IN_R]
        str     xzr, [x0, #CH_CUR]
        ldr     x12, [x0, #CH_IN]
        str     w10, [x12, #4]
        dmb     ish
        ldr     w9, [x12, #12]
        cbnz    w9, vmbus_signal
1:      ret
        .size vmbus_next, . - vmbus_next

        .section .rodata
        .balign 8
s_mshv:         .ascii "MsHyperV"
vm_versions:    .long 0x50003, 0x50002, 0x50001, 0x50000, 0x40000, 0x30000, 0

        .bss
        .balign 8
g_hv_on:        .quad 0                         // 0 not looked, 1 Hyper-V, 2 not
g_hv:           .skip HV_SIZE
        .equ    g_hv_trace, g_hv + HV_TRACE
g_vm_out:       .quad 0                         // page for outgoing channel messages
g_vm_in:        .skip MSG_BYTES
g_offers:       .skip MAX_OFFERS * OF_SIZE
