#!/usr/bin/env python3
"""vhd.py DISK.img DISK.vhd -- a fixed-size VHD from a raw disk image: the
image, padded to a whole number of MiB (Azure wants that), and the 512-byte
footer of the VHD format ("conectix", disk type 2 = fixed), the same bytes
"qemu-img convert -O vpc -o subformat=fixed,force_size" writes apart from the
time stamp, creator and id."""
import struct
import sys
import time
import uuid

MIB = 1 << 20


def main():
    src, dst = sys.argv[1], sys.argv[2]
    size = 0
    with open(src, "rb") as i, open(dst, "wb") as o:
        while True:
            b = i.read(8 * MIB)
            if not b:
                break
            o.write(b)
            size += len(b)
        pad = -size % MIB
        o.write(bytes(pad))
        size += pad
        c, h, s = 0xFFFF, 16, 255       # as qemu-img's force_size: the size fields count, not CHS
        f = struct.pack(">8sIIQI4sI4sQQHBBII16sB", b"conectix", 2, 0x00010000, 0xFFFFFFFFFFFFFFFF,
                        int(time.time()) - 946684800, b"llma", 0x00010000, b"Wi2k", size, size, c, h, s, 2, 0,
                        uuid.uuid4().bytes, 0)
        f = f.ljust(512, b"\0")
        checksum = ~sum(f) & 0xFFFFFFFF
        o.write(f[:64] + struct.pack(">I", checksum) + f[68:])
    print("%s: %d MiB + footer" % (dst, size // MIB))


if __name__ == "__main__":
    main()
