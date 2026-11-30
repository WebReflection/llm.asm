#!/usr/bin/env python3
"""
power_test.py -- platform/power.s's scan of the ACPI tables for the stop
signal source, without booting anything.

power_scan (tests/power_scan.s) links the scan as a Linux program. This
script builds DSDTs as AML bytes and checks what the scan finds in them:

  * QEMU virt's Generic Event Device (event register in an OperationRegion)
  * QEMU virt-4.1's PL061 with one event pin
  * the layout of a Google Cloud C4A DSDT (seen on c4a-standard-1): the same
    Generic Event Device at the same address, with a power and a sleep button
  * the layout of an AWS Graviton3 DSDT (seen on c7g.large): a PL061 with two
    GpioInt pins, 3 and 4, whose methods _E03 / _E04 notify a power button
    (PNP0C0C) and a sleep button (PNP0C0E), and a Generic Event Device with
    interrupts only
  * the same with the pins, the methods and the devices in other orders,
    EisaId instead of string _HIDs, level methods (_Lxx) and a scope prefix
    in the Notify target: the choice must follow the notified device, not
    the order
  * tables the scan must refuse or fall back on

--table FILE scans a real table (acpidump / /sys/firmware/acpi/tables/DSDT)
and prints the result.
"""

import argparse
import shlex
import struct
import subprocess
import sys

GED, PL061 = 1, 2


def pkg(body):
    """AML PkgLength + body (the length counts itself)."""
    n = len(body) + 1
    if n < 0x40:
        return bytes([n]) + body
    n += 1
    return bytes([0x40 | (n & 15), n >> 4]) + body


def name(n, obj):
    return b"\x08" + n + obj


def string(s):
    return b"\x0d" + s + b"\x00"


def eisa(s):
    """EisaId("PNP0C0C") as a DWord constant."""
    v = ((ord(s[0]) - 64) << 26) | ((ord(s[1]) - 64) << 21) | ((ord(s[2]) - 64) << 16) | int(s[3:], 16)
    return b"\x0c" + struct.pack(">I", v)


def buffer(data):
    return b"\x11" + pkg(b"\x0a" + bytes([len(data)]) + data) if len(data) < 256 else \
        b"\x11" + pkg(b"\x0b" + struct.pack("<H", len(data)) + data)


def device(n, body):
    return b"\x5b\x82" + pkg(n + body)


def method(n, body):
    return b"\x14" + pkg(n + b"\x00" + body)


def notify(target, value=0x80):
    return b"\x86" + target + b"\x0a" + bytes([value])


def mem32(base):
    return b"\x86\x09\x00\x01" + struct.pack("<II", base, 0x1000)


def interrupt(n):
    return b"\x89\x06\x00\x01\x01" + struct.pack("<I", n)


def gpio_int(pin, source=b"GPO0"):
    src = source + b"\x00"
    body = struct.pack("<BBHHBHHHBHHH", 1, 0, 1, 1, 1, 0, 0, 23, 0, 25, 25 + len(src), 0) + \
        struct.pack("<H", pin) + src
    return b"\x8c" + struct.pack("<H", len(body)) + body


END = b"\x79\x00"


def button(n, hid, as_eisa=False):
    return device(n, name(b"_HID", eisa(hid) if as_eisa else string(hid.encode())) +
                  name(b"_ADR", b"\x00") + name(b"_UID", b"\x00"))


def pl061(base, pins, methods, hid=b"ARMH0061"):
    return device(b"GPO0", name(b"_HID", string(hid)) + name(b"_UID", b"\x00") +
                  name(b"_CRS", buffer(mem32(base) + interrupt(0x27) + END)) +
                  name(b"_AEI", buffer(b"".join(gpio_int(p) for p in pins) + END)) + b"".join(methods))


def ged_irqs(n):
    return device(b"GED1", name(b"_HID", string(b"ACPI0013")) + name(b"_UID", b"\x00") +
                  name(b"_CRS", buffer(b"".join(interrupt(0x30 + i) for i in range(n)) + END)) +
                  method(b"_EVT", b"\xa4\x00"))


def ged_qemu(addr):
    return device(b"GED_", name(b"_HID", string(b"ACPI0013")) + name(b"_UID", string(b"GED")) +
                  name(b"_CRS", buffer(interrupt(0x29) + END)) +
                  b"\x5b\x80EREG\x00\x0c" + struct.pack("<I", addr) + b"\x0a\x04" +
                  b"\x5b\x81" + pkg(b"EREG\x03ESEL\x20") + method(b"_EVT", notify(b"PWRB")))


def ged_google(addr):
    """The device of a Google Cloud C4A DSDT: the interrupt comes out of a _CRS
    method, constants are named before _EVT, which notifies two buttons."""
    return device(b"GED0", name(b"_HID", string(b"ACPI0013")) + name(b"_UID", string(b"GED")) +
                  name(b"CRES", buffer(interrupt(0) + END)) + name(b"GINT", b"\x0c" + struct.pack("<I", 0x32)) +
                  method(b"_CRS", b"\xa4CRES") +
                  b"\x5b\x80EREG\x00\x0c" + struct.pack("<I", addr) + b"\x0a\x04" +
                  b"\x5b\x81" + pkg(b"EREG\x03ESEL\x20") +
                  name(b"FPWR", b"\x0a\x02") + name(b"FSLP", b"\x0a\x04") + name(b"FHED", b"\x0a\x08") +
                  method(b"_EVT", notify(b"PWRB") + notify(b"SLPB")))


def uart():
    return device(b"COM0", name(b"_HID", string(b"ARMH0011")) + name(b"_UID", b"\x00") +
                  name(b"_CRS", buffer(mem32(0x9000000) + interrupt(0x21) + END)))


def table(*devices):
    aml = b"\x10" + pkg(b"\\_SB_" + b"".join(devices))
    return b"DSDT" + struct.pack("<I", 36 + len(aml)) + b"\x02\x00" + b"TEST  " + b"TESTDSDT" + \
        struct.pack("<I", 1) + b"TEST" + struct.pack("<I", 1) + aml


PWRB = button(b"PWRB", "PNP0C0C")
SLPB = button(b"SLPB", "PNP0C0E")
E3P, E4S = method(b"_E03", notify(b"PWRB")), method(b"_E04", notify(b"SLPB"))

CASES = [
    ("QEMU virt: Generic Event Device with an event register",
     table(uart(), ged_qemu(0x09080000), PWRB), (GED, 0x09080000, -1, -1)),
    ("Google Cloud C4A layout: event register, power and sleep button devices, no PL061",
     table(ged_google(0x09080000), PWRB, SLPB, uart(), uart()), (GED, 0x09080000, -1, -1)),
    ("QEMU virt-4.1: PL061, one event pin",
     table(uart(), pl061(0x09030000, [3], [E3P]), PWRB), (PL061, 0x09030000, 3, -1)),
    ("Graviton3 layout: pins 3 (power) and 4 (sleep), GED without a register",
     table(uart(), pl061(0x09030000, [3, 4], [E3P, E4S]), PWRB, SLPB, ged_irqs(40)), (PL061, 0x09030000, 3, 4)),
    ("the same, GED before the PL061",
     table(ged_irqs(40), uart(), pl061(0x09030000, [3, 4], [E3P, E4S]), PWRB, SLPB), (PL061, 0x09030000, 3, 4)),
    ("sleep button on the lower pin, listed and defined first",
     table(pl061(0x09030000, [3, 4], [method(b"_E03", notify(b"SLPB")), method(b"_E04", notify(b"PWRB"))]),
           SLPB, PWRB), (PL061, 0x09030000, 4, 3)),
    ("pins 6 and 1 in that order, buttons defined before the PL061",
     table(SLPB, PWRB, pl061(0x0A040000, [6, 1], [method(b"_E01", notify(b"PWRB")),
                                                  method(b"_E06", notify(b"SLPB"))])), (PL061, 0x0A040000, 1, 6)),
    ("EisaId _HIDs, level methods, scoped Notify target",
     table(pl061(0x09030000, [4, 3], [method(b"_L04", notify(b"\\/\x02_SB_SLPB")),
                                      method(b"_L03", notify(b"^PWRB"))]),
           button(b"SLPB", "PNP0C0E", True), button(b"PWRB", "PNP0C0C", True)), (PL061, 0x09030000, 3, 4)),
    ("a third pin that notifies something else (0x80) first",
     table(pl061(0x09030000, [2, 3, 4], [method(b"_E02", notify(b"COM0")), E3P, E4S]), uart(), PWRB, SLPB),
     (PL061, 0x09030000, 3, 4)),
    ("a pin whose method notifies another value is not a button",
     table(pl061(0x09030000, [2, 3], [method(b"_E02", notify(b"PWRB", 0x01)), E3P]), PWRB), (PL061, 0x09030000, 3, -1)),
    ("only a sleep button",
     table(pl061(0x09030000, [4], [E4S]), SLPB), (PL061, 0x09030000, -1, 4)),
    ("no button devices: the first pin that notifies 0x80",
     table(pl061(0x09030000, [5, 6], [method(b"_E06", notify(b"XYZ_"))])), (PL061, 0x09030000, 6, -1)),
    ("one pin and no method: that pin",
     table(pl061(0x09030000, [7], [])), (PL061, 0x09030000, 7, -1)),
    ("two pins and no method: nothing",
     table(pl061(0x09030000, [5, 6], [])), (0, None, None, None)),
    ("a PL061 without event pins: nothing",
     table(uart(), pl061(0x09030000, [], [])), (0, None, None, None)),
    ("neither device: nothing", table(uart(), PWRB), (0, None, None, None)),
]


def scan(args, data):
    r = subprocess.run(shlex.split(args.run) + [args.bin], input=data, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, check=True)
    return struct.unpack("<qqqq", r.stdout), r.stderr.decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--run", default="qemu-aarch64")
    ap.add_argument("--table", help="scan this table file and print the result")
    args = ap.parse_args()
    if args.table:
        with open(args.table, "rb") as f:
            (kind, base, pin, sleep), err = scan(args, f.read())
        print("%s%s base 0x%x, power button pin %d, sleep button pin %d" %
              (err, {0: "nothing", GED: "event register", PL061: "PL061"}[kind], base, pin, sleep))
        return
    fails = 0
    for what, data, want in CASES:
        got, err = scan(args, data)
        ok = got[0] == want[0] and (want[0] == 0 or got == want)
        print("%s %s -> %s" % ("ok  " if ok else "FAIL", what,
                               "nothing" if got[0] == 0 else "kind %d base 0x%x power pin %d sleep pin %d" % got))
        if not ok:
            print("     wanted %r%s" % (want, "; " + err if err else ""))
        fails += not ok
    print("power scan: %s" % ("all passed" if not fails else "%d FAILED" % fails))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
