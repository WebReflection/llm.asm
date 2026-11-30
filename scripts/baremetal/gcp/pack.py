#!/usr/bin/env python3
"""pack.py DISK.img OUT.tar.gz -- a disk image as Compute Engine imports one:
a gzip tar archive in the GNU format holding one file, disk.raw, a whole
number of GiB long. The image is padded with zeros, and the backup GPT (its
header and partition entries) is written at the new end with the primary
header pointing at it; nothing else changes. Needs only python3.
"""
import struct
import sys
import tarfile
import zlib

SECTOR, GIB = 512, 1 << 30


def crc(b):
    return zlib.crc32(b) & 0xFFFFFFFF


def header(h, size, my_lba, alt_lba, entries_lba):
    """A GPT header of `size` bytes for this place on the disk, CRC redone."""
    h = bytearray(h[:size])
    struct.pack_into("<I", h, 16, 0)
    struct.pack_into("<QQ", h, 24, my_lba, alt_lba)
    struct.pack_into("<Q", h, 72, entries_lba)
    struct.pack_into("<I", h, 16, crc(bytes(h)))
    return bytes(h)


class Padded:
    """The image, read front to back, with the pieces in `patch` replaced and zeros to `total`."""

    def __init__(self, f, length, total, patch):
        self.f, self.length, self.total, self.patch, self.pos = f, length, total, patch, 0

    def read(self, n):
        n = min(n, self.total - self.pos)
        if n <= 0:
            return b""
        buf = bytearray(self.f.read(min(n, max(0, self.length - self.pos))))
        buf += bytes(n - len(buf))
        for off, data in self.patch:
            lo, hi = max(off, self.pos), min(off + len(data), self.pos + n)
            if lo < hi:
                buf[lo - self.pos:hi - self.pos] = data[lo - off:hi - off]
        self.pos += n
        return bytes(buf)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    with open(src, "rb") as f:
        f.seek(0, 2)
        length = f.tell()
        total = max(1, -(-length // GIB)) * GIB
        f.seek(SECTOR)
        prim = f.read(SECTOR)
        if prim[:8] != b"EFI PART":
            sys.exit("pack.py: %s has no GPT header in sector 1" % src)
        hsize, = struct.unpack_from("<I", prim, 12)
        first, last = struct.unpack_from("<QQ", prim, 40)
        entries_lba, count, esize = struct.unpack_from("<QII", prim, 72)
        f.seek(entries_lba * SECTOR)
        entries = f.read(count * esize)
        if crc(entries) != struct.unpack_from("<I", prim, 88)[0]:
            sys.exit("pack.py: partition entries of %s do not match their checksum" % src)
        esectors = -(-len(entries) // SECTOR)
        end = total // SECTOR - 1                       # last sector: the backup header
        if last >= end - esectors:
            sys.exit("pack.py: no room for the backup partition table")
        patch = [(SECTOR, header(prim, hsize, 1, end, entries_lba)),
                 ((end - esectors) * SECTOR, entries),
                 (end * SECTOR, header(prim, hsize, end, 1, end - esectors) + bytes(SECTOR - hsize))]
        f.seek(0)
        info = tarfile.TarInfo("disk.raw")
        info.size, info.mode, info.mtime = total, 0o644, 0
        with tarfile.open(dst, "w:gz", format=tarfile.GNU_FORMAT, compresslevel=6) as tar:
            tar.addfile(info, Padded(f, length, total, patch))
    print("%s: disk.raw of %d GiB from %s (%d bytes)" % (dst, total // GIB, src, length))


if __name__ == "__main__":
    main()
