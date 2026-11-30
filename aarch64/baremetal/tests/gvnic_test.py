#!/usr/bin/env python3
"""
gvnic_test.py -- check platform/gvnic.s without a gVNIC.

gvnic_mock (tests/gvnic_mock.s) links the driver object against a model of
the device and writes every register write, admin command, descriptor and
frame to stdout. This script decodes those records with structures
transcribed from the reference headers and checks each field, the order of
bring-up, the ring arithmetic (indices, generation bits, sequence numbers,
buffer ids over several wraps of each ring) and the frames that come out the
other side, in every queue format and through the failures the driver is
meant to survive: a format that does not start (the next one is tried), a
device reset by the host in mid-run, completions that name no buffer or
arrive twice, frames marked bad or spread over several buffers.

Layouts: Linux drivers/net/ethernet/google/gve/gve_register.h
(gve_registers), gve_adminq.h (gve_adminq_describe_device,
gve_device_descriptor, gve_device_option,
gve_adminq_configure_device_resources, gve_adminq_register_page_list,
gve_adminq_create_tx_queue, gve_adminq_create_rx_queue), gve_desc.h
(gve_tx_pkt_desc, gve_rx_desc, gve_rx_data_slot) and gve_desc_dqo.h
(gve_tx_pkt_desc_dqo, gve_tx_compl_desc, gve_rx_desc_dqo,
gve_rx_compl_desc_dqo). What this cannot show: that a real device agrees.
The model is written from the same headers as the driver.
"""

import argparse
import ctypes as C
import shlex
import struct
import subprocess
import sys

u8, u16, u32, u64 = C.c_uint8, C.c_uint16, C.c_uint32, C.c_uint64


class BE(C.BigEndianStructure):
    _pack_ = 1


class LE(C.LittleEndianStructure):
    _pack_ = 1


class Describe(BE):
    _fields_ = [("device_descriptor_addr", u64), ("device_descriptor_version", u32), ("available_length", u32)]


class Configure(BE):
    _fields_ = [("counter_array", u64), ("irq_db_addr", u64), ("num_counters", u32), ("num_irq_dbs", u32),
                ("irq_db_stride", u32), ("ntfy_blk_msix_base_idx", u32), ("queue_format", u8), ("padding", u8 * 7)]


class Register(BE):
    _fields_ = [("page_list_id", u32), ("num_pages", u32), ("page_address_list_addr", u64), ("page_size", u64)]


class CreateTx(BE):
    _fields_ = [("queue_id", u32), ("reserved", u32), ("queue_resources_addr", u64), ("tx_ring_addr", u64),
                ("queue_page_list_id", u32), ("ntfy_id", u32), ("tx_comp_ring_addr", u64),
                ("tx_ring_size", u16), ("tx_comp_ring_size", u16), ("padding", u8 * 4)]


class CreateRx(BE):
    _fields_ = [("queue_id", u32), ("index", u32), ("reserved", u32), ("ntfy_id", u32),
                ("queue_resources_addr", u64), ("rx_desc_ring_addr", u64), ("rx_data_ring_addr", u64),
                ("queue_page_list_id", u32), ("rx_ring_size", u16), ("packet_buffer_size", u16),
                ("rx_buff_ring_size", u16), ("enable_rsc", u8), ("padding1", u8),
                ("header_buffer_size", u16), ("padding2", u8 * 2)]


class GqiTx(BE):                    # gve_tx_pkt_desc
    _fields_ = [("type_flags", u8), ("l4_csum_offset", u8), ("l4_hdr_offset", u8), ("desc_cnt", u8),
                ("len", u16), ("seg_len", u16), ("seg_addr", u64)]


class DqoTx(LE):                    # gve_tx_pkt_desc_dqo
    _fields_ = [("buf_addr", u64), ("dtype", u8, 5), ("end_of_packet", u8, 1), ("checksum_offload_enable", u8, 1),
                ("report_event", u8, 1), ("reserved0", u8), ("reserved1", u16), ("compl_tag", u16),
                ("buf_size", u16, 14), ("reserved2", u16, 2)]


class DqoRx(LE):                    # gve_rx_desc_dqo
    _fields_ = [("buf_id", u16), ("reserved0", u16), ("reserved1", u32), ("buf_addr", u64),
                ("header_buf_addr", u64), ("reserved2", u64)]


# sizes the reference headers assert
for cls, size in ((Describe, 16), (Configure, 40), (Register, 24), (CreateTx, 48), (CreateRx, 56),
                  (GqiTx, 16), (DqoTx, 16), (DqoRx, 32)):
    assert C.sizeof(cls) == size, (cls, C.sizeof(cls))
assert CreateTx.tx_ring_size.offset == 40 and CreateRx.rx_ring_size.offset == 44 and Configure.queue_format.offset == 32

(REG, ADMIN, PAGES, TXD, TXDATA, RXRING, RXD, RXFRAME, RESULT, SENT, INJECT, TXC, RXC, DESC, STATS) = range(1, 16)
STAT_NAMES = ("rx", "rx_error", "rx_multi", "rx_length", "rx_unknown", "tx", "tx_refused", "tx_stale", "tx_miss",
              "tx_reinject", "tx_lost", "rearm", "restart", "tx_other")
R_DRVSTAT, R_PFN, R_ADMIN_DB, R_HI, R_LO, R_LEN = 0x04, 0x10, 0x14, 0x20, 0x24, 0x28
DB_IRQ0, DB_IRQ1, DB_TX, DB_RX = 3 * 4, 5 * 4, 8 * 4, 9 * 4
MSIX_OFFSET, MSIX_VECTORS, ITS_TARGET = 0x800, 17, 0x10080000 + 0x10040
NEVENTS, BUF, TX_FILL, RX_FILL = 32, 2048, 32, 64
TX_QPL, RX_QPL, RAW_QPL = 0x18AE5458, 0x18AE5258, 0xFFFFFFFF
NAMES = {1: "GQI-RDA", 2: "GQI-QPL", 3: "DQO-RDA", 4: "DQO-QPL"}      # CONFIGURE queue_format
OPTION = {1: 2, 2: 3, 3: 4, 4: 7}                                      # format -> option id
PREFERENCE = [2, 1, 4, 3]
(F_NOITS, F_NOMSIX, F_REFUSE_GQI, F_HOSTRESET, F_STALE, F_FORCE, F_NODEV, F_BADOPTS, F_REFUSE_ALL, F_BADDB,
 F_EXTRAOPTS, F_BIGMSIX, F_RETRY, F_STALE2) = (1 << i for i in range(14))
# name: options offered, TX ring, RX ring, flags -- the table `modes` of gvnic_mock.s
MODES = {
    "gqi-qpl": (0x08, 1024, 1024, 0), "none": (0x00, 256, 512, 0), "gqi-rda": (0x04, 1024, 1024, F_EXTRAOPTS),
    "dqo-rda": (0x10, 512, 1024, F_EXTRAOPTS), "dqo-qpl": (0x80, 512, 512, 0), "all": (0x9C, 1024, 1024, 0),
    "small-gqi": (0x08, 64, 64, 0), "small-dqo": (0x10, 32, 64, 0), "fallback": (0x18, 512, 512, F_REFUSE_GQI),
    "forced": (0x9C, 512, 512, F_FORCE), "retry": (0x9C, 512, 512, F_RETRY), "retry-one": (0x08, 256, 256, F_RETRY),
    "reset-gqi": (0x08, 256, 256, F_HOSTRESET),
    "reset-dqo": (0x10, 512, 256, F_HOSTRESET), "stale": (0x08, 256, 256, F_STALE), "stale2": (0x10, 512, 512, F_STALE2),
    "noits": (0x10, 512, 512, F_NOITS), "nomsix": (0x10, 512, 512, F_NOMSIX), "bigmsix": (0x10, 512, 512, F_BIGMSIX), "badopts": (0x08, 256, 256, F_BADOPTS),
    "nodev": (0x08, 256, 256, F_NODEV), "refused": (0x9C, 256, 256, F_REFUSE_ALL), "badring": (0x08, 1000, 256, 0),
    "baddb": (0x08, 256, 256, F_BADDB),
}


class Bad(Exception):
    pass


def need(cond, what):
    if not cond:
        raise Bad(what)


def records(blob):
    out, i = [], 0
    while i < len(blob):
        t, n = struct.unpack_from("<II", blob, i)
        out.append((t, blob[i + 8:i + 8 + n]))
        i += 8 + n
    return out


def be32(v):
    return struct.unpack(">I", struct.pack("<I", v))[0]


def plan(mode):
    """What the driver should do: (probe result, [(format tried, both queues created)], the one that runs or None)."""
    opts, txn, rxn, flags = MODES[mode]
    if flags & F_NODEV:
        return 1, [], None
    if mode == "badring":
        return 2, [], None
    if flags & F_FORCE:
        tries = [3]
    elif opts & 0x9C:
        tries = [f for f in PREFERENCE if opts >> OPTION[f] & 1]
    else:
        tries = [2]
    tried, final = [], None
    for f in tries:
        refused = flags & F_REFUSE_ALL or (flags & F_REFUSE_GQI and f < 3) or flags & F_BADDB
        tried.append((f, not refused))
        if not refused:
            final = f
            if not flags & F_RETRY:             # with F_RETRY the stack sends the driver on to the next
                break
    return (0 if final else 2), tried, final


class Queues:
    """The driver's side of one pair of queues, followed from the records."""

    def __init__(self, fmt, txn, rxn):
        self.fmt, self.txn, self.rxn = fmt, txn, rxn
        self.dqo, self.qpl = fmt >= 3, fmt in (2, 4)
        self.tx_fill, self.rx_fill = min(TX_FILL, txn // 2), min(RX_FILL, rxn // 2)
        self.tx_pages = self.rx_pages = None    # page lists (addresses), QPL formats
        self.tx_base = self.rx_base = None      # what a descriptor adds to buffer * BUF
        self.tx_prod = 0                        # descriptors seen
        self.tx_done = 0                        # GQI: completed
        self.tx_tags = {}                       # DQO: buffer -> the tag of its last use
        self.tx_flight = {}                     # DQO: buffer -> tag, for those the device holds
        self.rx_written = 0                     # RX completions the model wrote
        self.rx_out = set()                     # DQO: buffer ids the device holds
        self.rx_tail = 0                        # DQO: last RX doorbell value
        self.rx_seen = 0                        # DQO: descriptors seen since the last doorbell
        self.rx_db = []
        self.rearm = [0, 0]


def check(mode, blob, err):
    opts, txn, rxn, flags = MODES[mode]
    want_rc, tried, final = plan(mode)
    recs = records(blob)
    n = 0
    results = [struct.unpack("<II", d) for k, d in recs if k == RESULT]
    need(results and results[0] == (1, want_rc), "gvnic_probe returned %s, expected %d" % (results[:1], want_rc))
    need(not [r for r in results if r[0] in (97, 99)], "the model ran out of buffers: %s" % [r for r in results if r[0] in (97, 99)])
    regs = [struct.unpack("<IIII", d) for k, d in recs if k == REG]
    need(all(kind in (0, 1, 2) for kind, _, _, _ in regs), "a write outside the three BARs")
    if flags & F_NODEV:
        need([k for k, _ in recs] == [RESULT, STATS], "no device, yet records %s" % [k for k, _ in recs])
        return 1

    # ---- MSI-X: every vector aimed at one harmless address, vectors 0 and 1 unmasked ----
    msix = [(off, val) for kind, off, val, width in regs if kind == 2]
    ctrl = [v for k, v in results if k == 10]
    if flags & (F_NOMSIX | F_BIGMSIX):          # no capability, or a table that does not fit its BAR: left alone
        need(not msix and ctrl == [0x47FF if flags & F_BIGMSIX else 0x4000 | (MSIX_VECTORS - 1)],
             "MSI-X touched: %d table writes, message control %s" % (len(msix), [hex(c) for c in ctrl]))
    else:
        need(len(msix) == 4 * MSIX_VECTORS, "%d MSI-X table writes" % len(msix))
        target = msix[0][1] | msix[1][1] << 32
        need(target == ITS_TARGET if not flags & F_NOITS else (target and target % 4096 == 0 and target != ITS_TARGET),
             "MSI-X target %#x" % target)
        for v in range(MSIX_VECTORS):
            base = MSIX_OFFSET + 16 * v
            want = [(base, target & 0xFFFFFFFF), (base + 4, target >> 32), (base + 8, v), (base + 12, 0 if v < 2 else 1)]
            need(msix[4 * v:4 * v + 4] == want, "MSI-X vector %d: %s" % (v, msix[4 * v:4 * v + 4]))
            n += 1
        if not want_rc:
            need(ctrl == [0x8000 | (MSIX_VECTORS - 1)], "MSI-X message control %s" % [hex(c) for c in ctrl])

    # ---- register BAR: reset, admin queue hand-over, one doorbell per command ----
    cfg = [(off, val, width) for kind, off, val, width in regs if kind == 0]
    need(all(off in (R_DRVSTAT, R_PFN, R_ADMIN_DB, R_HI, R_LO, R_LEN) for off, _, _ in cfg), "write to an unknown register")
    sessions, i, admin_addr = [], 0, None
    while i < len(cfg):
        reset = cfg[i] == (R_PFN, 0, 4)
        i += reset
        need(i + 5 <= len(cfg), "admin queue hand-over cut short")
        (o0, pfn, _), (o1, lo, _), (o2, hi, _), (o3, length, w3), (o4, run, _) = cfg[i:i + 5]
        need((o0, o1, o2, o3, o4) == (R_PFN, R_LO, R_HI, R_LEN, R_DRVSTAT), "hand-over order: %s"
             % [hex(c[0]) for c in cfg[i:i + 5]])
        addr = be32(hi) << 32 | be32(lo)
        need(addr and addr % 4096 == 0 and be32(pfn) == addr >> 12, "admin queue address %#x, page register %#x" % (addr, be32(pfn)))
        need((length, w3) == (0x0010, 2), "admin queue length register: %#x in %d bytes" % (length, w3))
        need(be32(run) == 1, "driver status %#x" % be32(run))
        need(admin_addr in (None, addr), "the admin queue moved")
        admin_addr = addr
        i += 5
        bells = []
        while i < len(cfg) and cfg[i][0] == R_ADMIN_DB:
            bells.append(be32(cfg[i][1]))
            i += 1
        need(bells == list(range(1, len(bells) + 1)), "admin doorbell values %s" % bells)
        sessions.append((reset, len(bells)))
        n += 1
    need(sessions, "the admin queue was never handed over")
    need(sessions[0][0] == bool(flags & F_STALE), "reset before the first hand-over: %s" % sessions[0][0])

    # what each hand-over should be followed by
    want_cmds = []                              # per session: list of (name, format)
    if mode == "badring":
        want_cmds = [["describe"], ["describe"], ["describe"]]
    else:
        want_cmds = [["describe"]]
        for k, (f, whole) in enumerate(tried):
            cmds = [("configure", f)] + ([("register", f), ("register", f)] if f in (2, 4) else []) + [("tx", f)]
            if whole:
                cmds.append(("rx", f))
            if k == 0:
                want_cmds[0] += cmds
            else:
                want_cmds.append(cmds)
        if flags & F_HOSTRESET:
            want_cmds.append(want_cmds[-1][-(5 if final in (2, 4) else 3):])
        if flags & F_STALE2:                    # the first describe is never executed: reset, once more
            want_cmds.insert(0, ["unanswered"])
    need([c for _, c in sessions] == [len(w) for w in want_cmds],
         "commands per hand-over %s, expected %s" % ([c for _, c in sessions], [len(w) for w in want_cmds]))
    for k, (reset, _) in enumerate(sessions[1:], 1):
        host = bool(flags & F_HOSTRESET) and k == len(sessions) - 1
        need(reset != host, "hand-over %d: reset written %s" % (k, reset))
    flat = [c for w in want_cmds for c in w if c != "unanswered"]

    # ---- everything else, in the order it happened ----
    q = None                                    # queues being set up or running
    live = False                                # both queues created
    dead = False
    cmd_i = 0
    pending_pages = None
    sent, sent_rc = None, {}
    injected, delivered = [], []
    stats = None
    noise = False
    last_desc = None
    idle = []
    descr = None
    for pos, (k, d) in enumerate(recs):
        if k == ADMIN:
            need(len(d) == 64 and cmd_i < len(flat), "unexpected admin command %s" % d[:8].hex())
            opcode, status = struct.unpack_from(">II", d)
            w = flat[cmd_i]
            cmd_i += 1
            need(status == 0, "command %d: status field not cleared" % cmd_i)
            name = w if isinstance(w, str) else w[0]
            fmt = None if isinstance(w, str) else w[1]
            body = d[8:]
            if name == "describe":
                c = Describe.from_buffer_copy(body)
                need(opcode == 1 and c.device_descriptor_version == 1 and c.available_length == 4096
                     and c.device_descriptor_addr and c.device_descriptor_addr % 4096 == 0
                     and bytes(body[16:]) == bytes(40), "describe: %s" % d.hex())
                descr = c.device_descriptor_addr
            elif name == "configure":
                c = Configure.from_buffer_copy(body)
                need(opcode == 2 and c.queue_format == fmt, "configure: opcode %d format %d, expected %d" % (opcode, c.queue_format, fmt))
                need((c.num_counters, c.num_irq_dbs, c.irq_db_stride, c.ntfy_blk_msix_base_idx) == (NEVENTS, 2, 64, 0),
                     "configure: counters %d blocks %d stride %d vector %d"
                     % (c.num_counters, c.num_irq_dbs, c.irq_db_stride, c.ntfy_blk_msix_base_idx))
                need(c.counter_array and c.counter_array % 4096 == 0 and c.irq_db_addr and c.irq_db_addr % 4096 == 0
                     and c.counter_array != c.irq_db_addr, "configure: addresses")
                need(bytes(c.padding) == bytes(7) and bytes(body[40:]) == bytes(16), "configure: stray bytes")
                q, live, dead = Queues(fmt, txn, rxn), False, False
            elif name == "register":
                c = Register.from_buffer_copy(body)
                first = q.tx_pages is None
                pages = (q.tx_fill if first else q.rx_fill) * BUF // 4096
                need(opcode == 3 and c.page_list_id == (TX_QPL if first else RX_QPL) and c.num_pages == pages
                     and c.page_size == 4096, "register: id %#x pages %d size %d" % (c.page_list_id, c.num_pages, c.page_size))
                need(c.page_address_list_addr == descr and bytes(body[24:]) == bytes(32), "register: list address / stray bytes")
                pending_pages = (first, pages)
            elif name == "tx":
                c = CreateTx.from_buffer_copy(body)
                need(opcode == 5 and (c.queue_id, c.reserved, c.ntfy_id) == (0, 0, 0), "create TX: opcode %d queue %d block %d"
                     % (opcode, c.queue_id, c.ntfy_id))
                need(c.queue_page_list_id == (TX_QPL if q.qpl else RAW_QPL), "create TX: page list id %#x" % c.queue_page_list_id)
                need(c.tx_ring_size == txn, "create TX: ring size %d" % c.tx_ring_size)
                need(all(a and a % 4096 == 0 for a in (c.queue_resources_addr, c.tx_ring_addr)), "create TX: addresses")
                if q.dqo:
                    need(c.tx_comp_ring_addr and c.tx_comp_ring_addr % 4096 == 0 and c.tx_comp_ring_size == txn,
                         "create TX: completion ring %#x, %d entries" % (c.tx_comp_ring_addr, c.tx_comp_ring_size))
                else:
                    need(c.tx_comp_ring_addr == 0 and c.tx_comp_ring_size == 0, "create TX: completion ring in a GQI format")
                need(bytes(c.padding) == bytes(4) and bytes(body[48:]) == bytes(8), "create TX: stray bytes")
            else:
                c = CreateRx.from_buffer_copy(body)
                need(opcode == 6 and (c.queue_id, c.index, c.reserved, c.ntfy_id) == (0, 0, 0, 1), "create RX: opcode %d queue %d block %d"
                     % (opcode, c.queue_id, c.ntfy_id))
                need(c.queue_page_list_id == (RX_QPL if q.qpl else RAW_QPL), "create RX: page list id %#x" % c.queue_page_list_id)
                need((c.rx_ring_size, c.packet_buffer_size) == (rxn, BUF), "create RX: ring %d buffer %d" % (c.rx_ring_size, c.packet_buffer_size))
                need(c.rx_buff_ring_size == (rxn if q.dqo else 0), "create RX: buffer ring size %d" % c.rx_buff_ring_size)
                need(all(a and a % 4096 == 0 for a in (c.queue_resources_addr, c.rx_desc_ring_addr, c.rx_data_ring_addr))
                     and c.rx_desc_ring_addr != c.rx_data_ring_addr, "create RX: addresses")
                need((c.enable_rsc, c.padding1, c.header_buffer_size) == (0, 0, 0) and bytes(c.padding2) == bytes(2), "create RX: stray bytes")
                live = True
            n += 1
        elif k == DESC:
            need(len(d) == 256, "descriptor record")
        elif k == PAGES:
            first, pages = pending_pages
            addrs = list(struct.unpack(">%dQ" % pages, d))
            need(addrs[0] % 4096 == 0 and addrs == [addrs[0] + 4096 * j for j in range(pages)], "page list: %s" % [hex(a) for a in addrs[:4]])
            if first:
                q.tx_pages = addrs
            else:
                need(q.tx_pages and not set(addrs) & set(q.tx_pages), "RX page list overlaps the TX one")
                q.rx_pages = addrs
            n += 1
        elif k == RXRING:                       # GQI: slot i holds buffer i mod fill, for good
            slots = struct.unpack(">%dQ" % rxn, d)
            base = 0 if q.qpl else slots[0]
            need(base % 4096 == 0 and list(slots) == [base + (j % q.rx_fill) * BUF for j in range(rxn)],
                 "GQI data ring: %s" % [hex(s) for s in slots[:4]])
            q.rx_base = base
            n += 1
        elif k == REG:
            kind, off, val, width = struct.unpack("<IIII", d)
            if kind != 1:
                continue
            if dead:                            # reset by the host, not yet noticed: only the re-arm goes on
                need(off in (DB_IRQ0, DB_IRQ1) and val == 0x19, "write to a dead doorbell %#x" % off)
                continue
            need(q is not None and width == 4, "doorbell write before CONFIGURE")
            if off in (DB_IRQ0, DB_IRQ1):
                which = off == DB_IRQ1
                if q.dqo:
                    need(val == (0x19 if q.rearm[which] else 0), "DQO interrupt doorbell %d: %#x" % (which, val))
                else:
                    need(val == 0x40 and q.rearm[which] == 0, "GQI interrupt doorbell %d: %#x (written %d times)"
                         % (which, val, q.rearm[which]))
                q.rearm[which] += 1
            elif off == DB_TX:
                need(live, "TX doorbell before the queues exist")
                last_desc = ("tx", val)
            elif off == DB_RX:
                if q.dqo:
                    need(val % 8 == 0 and val < rxn, "DQO RX doorbell %d" % val)
                    need(q.rx_seen == 0, "RX descriptors left over from the last doorbell")
                    q.rx_seen = (val - q.rx_tail) % rxn
                    need(0 < q.rx_seen <= q.rx_fill, "DQO RX doorbell moved by %d" % q.rx_seen)
                    q.rx_tail = val
                else:
                    need(be32(val) == q.rx_written + q.rx_fill, "GQI RX doorbell %d with %d frames received"
                         % (be32(val), q.rx_written))
                q.rx_db.append(val)
                n += 1
            else:
                raise Bad("write to doorbell offset %#x" % off)
        elif k == SENT:
            sent = d
        elif k == TXD:
            need(live and sent is not None and last_desc and last_desc[0] == "tx", "TX descriptor out of place")
            data = recs[pos + 1]
            need(data[0] == TXDATA and data[1] == sent, "frame %d: the descriptor points at other bytes" % q.tx_prod)
            if q.dqo:
                t = DqoTx.from_buffer_copy(d)
                need((t.dtype, t.end_of_packet, t.checksum_offload_enable, t.report_event) == (0x0C, 1, 0, 0),
                     "DQO TX descriptor flags: %s" % d.hex())
                need((t.reserved0, t.reserved1, t.reserved2) == (0, 0, 0) and t.buf_size == len(sent), "DQO TX descriptor: %s" % d.hex())
                buf = t.compl_tag & 63              # the tag: buffer number, and which use of it
                need(buf < q.tx_fill and t.compl_tag < 0x8000 and buf not in q.tx_flight,
                     "buffer %d reused while the device holds it" % buf)
                need(q.tx_tags.get(buf) != t.compl_tag, "tag %#x used twice running for buffer %d" % (t.compl_tag, buf))
                q.tx_flight[buf] = q.tx_tags[buf] = t.compl_tag
                need(len(q.tx_flight) <= q.tx_fill, "more frames in flight than buffers")
                base = t.buf_addr - buf * BUF
                q.tx_prod += 1
                need(last_desc[1] == q.tx_prod % txn, "DQO TX doorbell %d after %d descriptors" % (last_desc[1], q.tx_prod))
            else:
                t = GqiTx.from_buffer_copy(d)
                need((t.type_flags, t.l4_csum_offset, t.l4_hdr_offset, t.desc_cnt) == (0, 0, 0, 1), "GQI TX descriptor: %s" % d.hex())
                need(t.len == len(sent) and t.seg_len == len(sent), "GQI TX lengths %d / %d" % (t.len, t.seg_len))
                base = t.seg_addr - (q.tx_prod % q.tx_fill) * BUF
                need(q.tx_prod - q.tx_done < q.tx_fill, "more frames in flight than buffers")
                q.tx_prod += 1
                need(be32(last_desc[1]) == q.tx_prod, "GQI TX doorbell %d after %d descriptors" % (be32(last_desc[1]), q.tx_prod))
            if q.tx_base is None:
                q.tx_base = base
                want_base = 0 if q.fmt == 2 else q.tx_pages[0] if q.qpl else base
                need(base == want_base and base % 4096 == 0, "TX buffer base %#x" % base)
            need(base == q.tx_base, "TX buffer address %#x off the buffer grid" % base)
            sent, last_desc = None, None
            n += 1
        elif k == TXC:                          # DQO: what the model completed, the misleading ones too
            tag, typ = struct.unpack("<II", d)
            noise = noise or typ == 9
            if not q.dqo:
                q.tx_done = tag                 # GQI: the event counter
            elif typ in (2, 3, 9) and q.tx_flight.get(tag & 63) == tag:
                del q.tx_flight[tag & 63]       # (9: never completed; the driver takes the buffer back in time)
        elif k == RXD:
            r = DqoRx.from_buffer_copy(d)
            need((r.reserved0, r.reserved1, r.header_buf_addr, r.reserved2) == (0, 0, 0, 0), "DQO RX descriptor: %s" % d.hex())
            need(r.buf_id < q.rx_fill and r.buf_id not in q.rx_out, "RX buffer %d offered while the device holds it" % r.buf_id)
            base = r.buf_addr - r.buf_id * BUF
            if q.rx_base is None:
                q.rx_base = base
                need(base % 4096 == 0 and (not q.qpl or base == q.rx_pages[0]), "RX buffer base %#x" % base)
            need(base == q.rx_base, "RX buffer address %#x off the buffer grid" % base)
            q.rx_out.add(r.buf_id)
            need(len(q.rx_out) <= q.rx_fill and q.rx_seen > 0, "more RX buffers out than exist")
            q.rx_seen -= 1
            n += 1
        elif k == RXC:
            tag, kind = struct.unpack("<II", d)
            q.rx_written += 1
            if q.dqo and kind != 3:
                need(tag in q.rx_out, "the model used a buffer it was not given")
                q.rx_out.discard(tag)
        elif k == STATS:
            stats = dict(zip(STAT_NAMES, struct.unpack("<%dQ" % len(STAT_NAMES), d)))
        elif k == INJECT:
            injected.append(d)
        elif k == RXFRAME:
            delivered.append(d)
            need(len(delivered) <= len(injected) and d == injected[len(delivered) - 1],
                 "received frame %d differs from the one on the wire (%d bytes, %d expected)"
                 % (len(delivered), len(d), len(injected[len(delivered) - 1]) if len(delivered) <= len(injected) else -1))
            n += 1
        elif k == RESULT:
            what, val = struct.unpack("<II", d)
            if what in (2, 4, 5, 6, 22):
                need(sent is None or val == 1, "gvnic_tx returned 0 without a descriptor")
                sent_rc.setdefault(what, []).append(val)
                sent = None
            elif what == 3:
                idle.append(val)
            elif what == 20:                    # the host reset the device: nothing is held any more
                live, dead = False, True
    need(cmd_i == len(flat), "%d admin commands, expected %d" % (cmd_i, len(flat)))

    text = err.decode("latin1")
    if want_rc:
        need("FAILED" in text and "gvnic: up" not in text, "a failed start without a reason on the console")
        return n
    need("gvnic: up, queue format %s," % NAMES[final] in text, "console does not name %s" % NAMES[final])
    need((11, 1460) in results, "MTU handed to the stack: %s" % [v for k, v in results if k == 11])
    mac = struct.pack("<IH", dict(results)[12], dict(results)[13])
    need(mac == bytes([0x42, 1, 0x0A, 0x80, 0, 2]), "MAC %s" % mac.hex())

    fill = min(TX_FILL, txn // 2)
    need(sent_rc.get(2) == [0] * 300, "gvnic_tx results: %s" % sent_rc.get(2))
    need(sent_rc.get(4) == [0] * fill + [1] * 8, "with completions held: %s" % sent_rc.get(4))
    need(sent_rc.get(5) == [0] and sent_rc.get(6) == [0] * 40, "after completions are released: %s %s" % (sent_rc.get(5), sent_rc.get(6)))
    frames_in = 100 + 5 + 14 + (30 if flags & F_HOSTRESET else 0)
    need(len(injected) == frames_in and len(delivered) == frames_in, "%d frames on the wire, %d received" % (len(injected), len(delivered)))
    need(idle == [0] * frames_in, "gvnic_rx returned a frame that was not there")
    if flags & F_HOSTRESET:
        need((21, 1) in results and sent_rc.get(22) == [0] * 90, "after the host's reset: %s" % sent_rc.get(22))
        need("reset by the host" in text and "gvnic: up again" in text, "console after the host's reset")
    if final >= 3:
        need(q.rearm[0] == q.rearm[1] and q.rearm[0] >= 3, "DQO interrupt re-arm writes: %s" % q.rearm)
    else:
        need(q.rearm == [1, 1], "GQI interrupt doorbell writes: %s" % q.rearm)
    # the driver's own counters
    need(stats is not None, "no counters")
    need(stats["rx"] == frames_in and stats["tx_refused"] == 8, "counters: %d frames received, %d refused" % (stats["rx"], stats["tx_refused"]))
    need(stats["rx_error"] >= 1 and stats["rx_multi"] >= 4 and stats["rx_length"] >= 1, "drop counters: %s" % stats)
    need(stats["restart"] == (1 if flags & F_HOSTRESET else 0), "restarts counted: %d" % stats["restart"])
    if final >= 3:
        need(stats["rx_unknown"] >= 2 and stats["rearm"] > 100, "DQO counters: %s" % stats)
    else:
        need(not any(stats[k] for k in ("tx_stale", "tx_miss", "tx_reinject", "tx_lost", "tx_other", "rearm")), "GQI counters: %s" % stats)
    if noise:
        need(all(stats[k] for k in ("tx_stale", "tx_miss", "tx_reinject", "tx_lost", "tx_other")), "counters with the device misbehaving: %s" % stats)
    if flags & F_RETRY:                         # one success per further format, then "no other"
        need([v for k, v in results if k == 30] == [0] * (len(tried) - 1) + [1], "gvnic_retry results: %s"
             % [v for k, v in results if k == 30])
        need("no other queue format is offered" in text, "console after the last gvnic_retry")
    if flags & F_STALE2:
        need("admin command timed out" in text, "the stale admin queue went unnoticed")
    if flags & F_BADOPTS:
        need("option list runs past the descriptor" in text, "the overrunning option list went unnoticed")
    return n + 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--run", default="qemu-aarch64 -cpu max")
    ap.add_argument("--timeout", type=int, default=120, help="seconds per mode")
    ap.add_argument("modes", nargs="*")
    args = ap.parse_args()
    fails = 0
    for mode in args.modes or MODES:
        try:
            r = subprocess.run(shlex.split(args.run) + [args.bin, mode], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               timeout=args.timeout)
        except subprocess.TimeoutExpired as e:
            print("FAIL gvnic %s: still running after %d s" % (mode, args.timeout))
            fails += 1
            continue
        try:
            need(r.returncode == 0, "exit %d" % r.returncode)
            n = check(mode, r.stdout, r.stderr)
            rc, tried, final = plan(mode)
            how = " -> ".join(NAMES[f] for f, _ in tried) or "-"
            print("ok   gvnic %-9s %5d checks (%s%s)" % (mode, n, how, "" if final else "; probe returns %d" % rc))
        except (Bad, IndexError, KeyError, struct.error) as e:
            print("FAIL gvnic %s: %s" % (mode, e))
            lines = [l for l in r.stderr.decode("latin1").splitlines() if not l.startswith("  ") and "admin command" not in l]
            sys.stderr.write("\n".join(lines[-25:]) + "\n")
            fails += 1
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
