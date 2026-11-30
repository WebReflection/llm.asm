// ============================================================================
// nic.s -- network card interface. A driver is four functions:
//
//   probe()             find and start the device -> x0 = 0 if it is ours
//   tx(frame, len)      send one Ethernet frame (no FCS) -> x0 = 0 if queued
//   rx(buffer)          copy the next received frame into buffer (NIC_MTU_BUF
//                       bytes) -> x0 = its length, 0 if none is waiting
//   mac                 6 bytes, valid after probe
//
// Drivers are polled; none uses interrupts. nic_init tries each driver of
// nic_drivers in turn. To add a card: write the four entries in a new file
// and add one line to nic_drivers.
//
// A driver with more than one way to run its card may add
//   retry()             called when the card started but no answer came from
//                       the network: start it another way -> x0 = 0 if done
// ============================================================================

        .include "bm.inc"

        .text
        .global nic_init, nic_tx, nic_rx, g_nic_mac, g_nic_name, g_nic_trace
        .global g_nic_sent, g_nic_rcvd, g_nic_mtu, nic_retry

// nic_init() -> x0 = 0 if a card is up. A probe returns 0 (up), 1 (no such
// card) or 2 (found but not started; it has printed why).
        .type nic_init, %function
nic_init:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        ADRL    x9, g_cfg
        ldr     x0, [x9, #CFG_TRACE]
        bl      cfg_num
        STG     x0, g_nic_trace
        cbz     x0, 0f
        bl      pci_dump
0:      ADRL    x19, nic_drivers
1:      ldr     x9, [x19, #NICD_PROBE]
        cbz     x9, 3f
        blr     x9
        cbz     x0, 2f
        add     x19, x19, #NICD_SIZE
        b       1b
2:      STG     x19, g_nic
        ldr     x9, [x19, #NICD_NAME]
        STG     x9, g_nic_name
        ldr     x1, [x19, #NICD_MAC]
        ADRL    x0, g_nic_mac
        mov     x2, #6
        bl      k_memcpy
        mov     x0, #0
        b       4f
3:      mov     x0, #1
4:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size nic_init, . - nic_init

// counted, so a failed start can say whether anything moved at all
nic_tx: LDG     x9, g_nic_sent
        add     x9, x9, #1
        STG     x9, g_nic_sent
        LDG     x9, g_nic
        ldr     x9, [x9, #NICD_TX]
        br      x9
nic_rx: stp     x29, x30, [sp, #-16]!
        LDG     x9, g_nic
        ldr     x9, [x9, #NICD_RX]
        blr     x9
        cbz     x0, 1f
        LDG     x9, g_nic_rcvd
        add     x9, x9, #1
        STG     x9, g_nic_rcvd
1:      ldp     x29, x30, [sp], #16
        ret

// nic_retry() -> x0 = 0 if the driver restarted its card in another way
nic_retry:
        LDG     x9, g_nic
        ldr     x9, [x9, #NICD_RETRY]
        cbz     x9, 1f
        br      x9
1:      mov     x0, #1
        ret

        .section .data
        .balign 8
nic_drivers:
        .quad   ena_probe, ena_tx, ena_rx, ena_mac, s_ena_name, 0
        .quad   gvnic_probe, gvnic_tx, gvnic_rx, gvnic_mac, s_gvnic_name, gvnic_retry
        .quad   virtio_net_probe, virtio_net_tx, virtio_net_rx, virtio_net_mac, s_virtio, 0
        .quad   netvsc_probe, netvsc_tx, netvsc_rx, netvsc_mac, s_netvsc, 0
        .quad   0
// largest IP packet the network carries; a driver that learns a smaller one
// from its device stores it here in probe (TCP derives its segment size)
g_nic_mtu:      .quad 1500

        .section .rodata
s_virtio:       .asciz "virtio-net"
s_ena_name:     .asciz "ena"
s_netvsc:       .asciz "netvsc"
s_gvnic_name:   .asciz "gvnic"

        .bss
        .balign 8
g_nic:          .quad 0
g_nic_name:     .quad 0
g_nic_trace:    .quad 0                         // LLM.CFG trace=1
g_nic_sent:     .quad 0
g_nic_rcvd:     .quad 0
g_nic_mac:      .skip 8
