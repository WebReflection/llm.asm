#!/usr/bin/env python3
"""
ena_test.py -- check platform/ena.s without an ENA card.

ena_mock (tests/ena_mock.s) links the driver object against a small device
model and writes every admin command, register write, descriptor and frame
to stdout. This script decodes those records with structures transcribed
from the reference headers and checks each field, the ring arithmetic
(indices, phase bits, buffer ids over several wraps of each ring) and the
frames that come out the other side.

The device model refuses queue creations a real device refuses. It did not
at first: the first boot on a c7g.xlarge had CREATE_SQ rejected (status 6)
for placement policy 2 in sq_caps_2, which the model then accepted; the
policy for a queue in device memory is 3. The modes below also drive the
driver's fallback ladder (LLQ 32 -> LLQ 256 -> host 32 -> host 256).

Layouts: Linux drivers/net/ethernet/amazon/ena/ena_admin_defs.h
(ena_admin_aq_common_desc, ena_admin_aq_create_cq_cmd,
ena_admin_aq_create_sq_cmd, ena_admin_get_feat_cmd, ena_admin_set_feat_cmd,
ena_admin_feature_llq_desc, ena_admin_set_feature_host_attr_desc,
ena_admin_host_info) and ena_eth_io_defs.h (ena_eth_io_tx_desc,
ena_eth_io_tx_meta_desc, ena_eth_io_rx_desc); register offsets from
ena_regs_defs.h. What this cannot show: that a real device agrees.
"""

import argparse
import ctypes as C
import shlex
import struct
import subprocess
import sys

u8, u16, u32, u64 = C.c_uint8, C.c_uint16, C.c_uint32, C.c_uint64


class S(C.LittleEndianStructure):
    _pack_ = 1


class Common(S):
    _fields_ = [("command_id", u16), ("opcode", u8), ("flags", u8)]


class MemAddr(S):
    _fields_ = [("lo", u32), ("hi", u16), ("reserved", u16)]


class CreateCq(S):
    _fields_ = [("c", Common), ("cq_caps_1", u8), ("cq_caps_2", u8), ("cq_depth", u16),
                ("msix_vector", u32), ("cq_ba", MemAddr), ("pad", u8 * 44)]


class CreateSq(S):
    _fields_ = [("c", Common), ("sq_identity", u8), ("reserved8", u8), ("sq_caps_2", u8), ("sq_caps_3", u8),
                ("cq_idx", u16), ("sq_depth", u16), ("sq_ba", MemAddr), ("sq_head_writeback", MemAddr),
                ("reserved", u32 * 2), ("pad", u8 * 28)]


class Llq(S):
    _fields_ = [("max_llq_num", u32), ("max_llq_depth", u32),
                ("header_location_ctrl_supported", u16), ("header_location_ctrl_enabled", u16),
                ("entry_size_ctrl_supported", u16), ("entry_size_ctrl_enabled", u16),
                ("desc_num_before_header_supported", u16), ("desc_num_before_header_enabled", u16),
                ("descriptors_stride_ctrl_supported", u16), ("descriptors_stride_ctrl_enabled", u16),
                ("reserved1", u32), ("accel_flags", u16), ("accel_reserved", u16), ("accel_raw2", u32)]


class HostAttr(S):
    _fields_ = [("os_info_ba", u64), ("debug_ba", u64), ("debug_area_size", u32)]


class Aenq(S):
    _fields_ = [("supported_groups", u32), ("enabled_groups", u32)]


class FeatU(C.Union):
    _pack_ = 1
    _fields_ = [("raw", u32 * 11), ("llq", Llq), ("host", HostAttr), ("aenq", Aenq)]


class Feat(S):                      # get_feat_cmd and set_feat_cmd share this shape
    _fields_ = [("c", Common), ("length", u32), ("address", MemAddr),
                ("feat_flags", u8), ("feature_id", u8), ("feature_version", u8), ("reserved8", u8), ("u", FeatU)]


class TxDesc(S):
    _fields_ = [("len_ctrl", u32), ("meta_ctrl", u32), ("buff_addr_lo", u32), ("buff_addr_hi_hdr_sz", u32)]


class RxDesc(S):
    _fields_ = [("length", u16), ("reserved2", u8), ("ctrl", u8), ("req_id", u16), ("reserved6", u16),
                ("buff_addr_lo", u32), ("buff_addr_hi", u16), ("reserved16_w3", u16)]


for cls, size in ((CreateCq, 64), (CreateSq, 64), (Feat, 64), (TxDesc, 16), (RxDesc, 16), (Llq, 36)):
    assert C.sizeof(cls) == size, (cls, C.sizeof(cls))
assert Feat.u.offset == 20 and Feat.feature_id.offset == 17 and CreateSq.sq_ba.offset == 12
assert CreateCq.cq_ba.offset == 12 and Llq.accel_flags.offset == 28

REG, ADMIN, TX, LLQ, RXDESC, RXFRAME, RESULT, SENT, INJECT = range(1, 10)
PHASE, FIRST, LAST, CPL = 1 << 24, 1 << 26, 1 << 27, 1 << 28
META = 1 << 23
RXN = 128
# mode -> TX queue attempts (placement, entries); the last one is accepted
LADDER = {"host": [(1, 32)], "llq": [(3, 32)], "llq256": [(3, 32), (3, 256)],
          "llqhost": [(3, 32), (3, 256), (1, 32)]}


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


def check(mode, blob):
    offered = mode != "host"
    ladder = LADDER[mode]
    llq = ladder[-1][0] == 3
    TXN = ladder[-1][1]
    recs = records(blob)
    by = lambda t: [d for (k, d) in recs if k == t]
    results = [struct.unpack("<II", d) for d in by(RESULT)]
    need(results[0] == (1, 0), "ena_start failed: %s" % (results[0],))
    need(struct.pack("<IH", results[1][0], results[1][1]) == bytes([2, 0x11, 0x22, 0x33, 0x44, 0x55]),
         "MAC address read wrongly")
    n = 0

    # ---- register writes before the first admin command ----
    regs = [struct.unpack("<II", d) for d in by(REG)]
    head = regs[:13]
    need(head[0] == (0x54, 1) and head[1] == (0x54, 0), "reset sequence: %s" % head[:2])
    need([r for r, _ in head[2:11]] == [0x20, 0x24, 0x28, 0x10, 0x14, 0x18, 0x4C, 0x38, 0x3C],
         "register order: %s" % [hex(r) for r, _ in head])
    need(head[4][1] == (64 << 16) | 2 and head[7][1] == (64 << 16) | 2, "admin queue capabilities")
    need(head[8] == (0x4C, 1), "interrupt mask")
    need(head[11] == (0x34, (64 << 16) | 2), "async event queue capabilities")
    need(all(v % 4096 == 0 for r, v in head if r in (0x20, 0x10, 0x38)), "queue memory not page aligned")
    doorbells = [v for r, v in regs if r == 0x2C]
    need(doorbells == list(range(1, len(doorbells) + 1)), "admin doorbell values: %s" % doorbells)
    n += len(head) + len(doorbells)

    # ---- admin commands ----
    cmds = by(ADMIN)
    want = [(9, 26), (9, 28), (8, 1), (8, 7)] + ([(8, 4), (9, 4)] if offered else [])
    for k, (pol, depth) in enumerate(ladder):
        want += [("cq", 2, depth), ("sq", 0x20, pol, depth)]
        if k < len(ladder) - 1:
            want += [(4, None)]                 # refused: the completion queue is given back
    want += [("cq", 4, RXN), ("sq", 0x40, 1, RXN)]
    need(len(cmds) == len(want), "%d admin commands, expected %d" % (len(cmds), len(want)))
    cq_id = -1
    for i, (raw, w) in enumerate(zip(cmds, want)):
        c = Common.from_buffer_copy(raw)
        need(c.command_id == i, "command %d: id %d" % (i, c.command_id))
        need(c.flags == (1 if (i // 2) % 2 == 0 else 0), "command %d: phase bit %d" % (i, c.flags))
        if w[0] in (8, 9):
            op, feat = w
            f = Feat.from_buffer_copy(raw)
            need(c.opcode == op and f.feature_id == feat and f.feat_flags == 0 and f.length == 0,
                 "command %d: opcode %d feature %d" % (i, c.opcode, f.feature_id))
            need(f.feature_version == (1 if feat == 7 else 0), "command %d: feature_version %d" % (i, f.feature_version))
            if (op, feat) == (9, 26):
                need(f.u.aenq.enabled_groups == 0, "async event groups not all disabled")
            elif (op, feat) == (9, 28):
                need(f.u.host.os_info_ba and f.u.host.os_info_ba % 4096 == 0 and f.u.host.debug_ba == 0, "host info address")
            elif (op, feat) == (9, 4):
                q = f.u.llq
                got = [q.header_location_ctrl_enabled, q.entry_size_ctrl_enabled, q.desc_num_before_header_enabled,
                       q.descriptors_stride_ctrl_enabled, q.accel_flags]
                need(got == [1, 1, 2, 2, 3], "LLQ configuration: %s" % got)
                need(q.max_llq_num == 0 and q.header_location_ctrl_supported == 0, "LLQ set: stray fields")
            else:
                need(bytes(raw[20:]) == bytes(44), "get feature: stray bytes")
        elif w[0] == 4:
            need(c.opcode == 4 and struct.unpack_from("<H", raw, 4)[0] == cq_id and bytes(raw[6:]) == bytes(58),
                 "command %d: destroy CQ %s" % (i, bytes(raw[:8]).hex()))
        elif w[0] == "cq":
            _, words, depth = w
            q = CreateCq.from_buffer_copy(raw)
            need(c.opcode == 3 and q.cq_caps_1 == 0 and q.cq_caps_2 == words and q.cq_depth == depth
                 and q.msix_vector == 0xFFFFFFFF, "command %d: create CQ %s" % (i, bytes(raw[:16]).hex()))
            need(q.cq_ba.lo % 4096 == 0 and (q.cq_ba.lo or q.cq_ba.hi), "create CQ: address")
            cq_id += 1                          # the model numbers completion queues 0, 1, 2, ...
        else:
            _, ident, pol, depth = w
            q = CreateSq.from_buffer_copy(raw)
            addr = q.sq_ba.lo | q.sq_ba.hi << 32
            need(c.opcode == 1 and q.sq_identity == ident and q.sq_depth == depth,
                 "command %d: create SQ identity %#x depth %d" % (i, q.sq_identity, q.sq_depth))
            need(q.cq_idx == cq_id, "command %d: create SQ names CQ %d, the device returned %d" % (i, q.cq_idx, cq_id))
            # sq_caps_2: placement policy bits 3:0 (1 host, 3 device), completion policy bits 6:4 (0)
            need((q.sq_caps_2, q.sq_caps_3) == (pol, 1), "command %d: placement %d/%d, expected %d/1"
                 % (i, q.sq_caps_2, q.sq_caps_3, pol))
            need((addr == 0) if pol == 3 else (addr and addr % 4096 == 0), "command %d: SQ address" % i)
            need(bytes(q.sq_head_writeback) == bytes(8) and q.reserved8 == 0, "SQ head writeback / reserved not zero")
        n += 1
    need(len(doorbells) == len(cmds), "admin doorbells")

    # ---- transmit: every accepted frame, in order, through the right descriptors ----
    sent = by(SENT)
    tx_results = [v for k, v in results if k == 2]
    need(len(sent) == 200 and tx_results == [0] * 200, "ena_tx results: %s" % tx_results[:40])
    stream = [(k, d) for (k, d) in recs if k in (TX, LLQ)]
    pos = 0
    for i, frame in enumerate(sent):
        phase = PHASE if (i // TXN) % 2 == 0 else 0
        if llq:
            k, entry = stream[pos]
            k2, rest = stream[pos + 1]
            pos += 2
            need(k == LLQ and len(entry) == 128 and k2 == TX, "frame %d: record types" % i)
            meta, d = TxDesc.from_buffer_copy(entry[:16]), TxDesc.from_buffer_copy(entry[16:32])
            need(meta.len_ctrl == (META | FIRST | phase) and meta.meta_ctrl == 0 and meta.buff_addr_lo == 0
                 and meta.buff_addr_hi_hdr_sz == 0, "frame %d: meta descriptor %s" % (i, entry[:16].hex()))
            hl = min(len(frame), 96)
            need(d.len_ctrl == ((len(frame) - hl) | LAST | CPL | phase), "frame %d: len_ctrl %#x" % (i, d.len_ctrl))
            need(d.buff_addr_hi_hdr_sz >> 24 == hl, "frame %d: header_length %d" % (i, d.buff_addr_hi_hdr_sz >> 24))
            need(entry[32:32 + hl] == frame[:hl] and rest == frame[hl:], "frame %d: data differs" % i)
        else:
            k, raw = stream[pos]
            k2, rest = stream[pos + 1]
            pos += 2
            need(k == TX and len(raw) == 16 and k2 == TX, "frame %d: record types" % i)
            d = TxDesc.from_buffer_copy(raw)
            need(d.len_ctrl == (len(frame) | FIRST | LAST | CPL | phase), "frame %d: len_ctrl %#x" % (i, d.len_ctrl))
            need(d.buff_addr_hi_hdr_sz >> 24 == 0, "frame %d: header_length in host mode" % i)
            need(rest == frame, "frame %d: data differs" % i)
        need(d.meta_ctrl & 0x3FFFFF == 0x10, "frame %d: meta_ctrl %#x (only DF expected)" % (i, d.meta_ctrl))
        need(d.meta_ctrl >> 22 < TXN and (d.buff_addr_hi_hdr_sz >> 16) & 0xFF == 0, "frame %d: request id / reserved" % i)
        n += 1
    tx_db = [v for r, v in regs if r == 0x200]
    need(tx_db[:200] == list(range(1, 201)), "TX doorbell values")

    # ---- transmit queue full, then released ----
    held = [v for k, v in results if k == 4]
    need(held == [0] * TXN + [1] * 8, "with completions held: %s" % held[:48])
    need([v for k, v in results if k == 5] == [0], "after completions are released")
    n += 2

    # ---- receive: buffers posted, frames delivered ----
    posted = [RxDesc.from_buffer_copy(d) for d in by(RXDESC)]
    injected, delivered = by(INJECT), by(RXFRAME)
    need(len(injected) == 67 and delivered == injected, "received frames differ from injected ones")
    need([v for k, v in results if k == 3] == [0] * 67, "ena_rx returned a frame that was not there")
    need(len(posted) == RXN + len(injected), "%d RX descriptors posted" % len(posted))
    out = []                                    # ids the device holds, oldest first
    for i, d in enumerate(posted):
        if i >= RXN:
            out.pop(0)                          # one frame was delivered before each later post
        phase = 1 if (i // RXN) % 2 == 0 else 0
        need(d.length == 2048 and d.ctrl == (0x1C | phase), "RX descriptor %d: length %d ctrl %#x" % (i, d.length, d.ctrl))
        need(d.req_id < RXN and d.req_id not in out, "RX descriptor %d: buffer id %d reused while outstanding" % (i, d.req_id))
        need(d.reserved2 == 0 and d.reserved6 == 0 and d.reserved16_w3 == 0, "RX descriptor %d: reserved bits" % i)
        out.append(d.req_id)
        n += 1
    addrs = set((d.req_id, d.buff_addr_lo | d.buff_addr_hi << 32) for d in posted)
    need(len(addrs) == RXN and len(set(a for _, a in addrs)) == RXN, "buffer id <-> address not one to one")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--run", default="qemu-aarch64 -cpu max")
    args = ap.parse_args()
    fails = 0
    for mode in ("host", "llq", "llq256", "llqhost"):
        r = subprocess.run(shlex.split(args.run) + [args.bin, mode], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            need(r.returncode == 0, "exit %d" % r.returncode)
            n = check(mode, r.stdout)
            print("ok   ena %-7s %d checks (TX queue: %s)" % (mode, n, " -> ".join(
                "%s %d" % ("LLQ" if p == 3 else "host", d) for p, d in LADDER[mode])))
        except (Bad, IndexError, struct.error) as e:
            print("FAIL ena %s: %s" % (mode, e))
            sys.stderr.write(r.stderr.decode("latin1")[-1500:])
            fails += 1
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
