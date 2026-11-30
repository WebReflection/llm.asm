#!/usr/bin/env python3
"""Release of the copied weights' file pages (q8il.inc q8_release_src).

  rss_test.py --bin build/a64/rt/asm-llm --model build/golden-rss/synth-rss-v2.asmbin
              [--run "qemu-aarch64 -cpu max"]

When the engine copies the layer matrices (NUMA copy, --numa-interleave=1,
or the interleaved repack of il16sdot / il8mmla, and of q4il for a model with
Q4 layers: --q4) it drops the file-mapping
pages lying wholly inside each copied matrix. The test starts the engine as
a worker, waits for READY (model loaded, copies made), reads VmRSS and VmHWM
from /proc/<pid>/status, and compares with --keep-mapped-weights (the test
hook that skips the release):
  - with a copy, current and peak RSS drop by about R, the page-aligned
    interior of every layer matrix computed from the file layout (the tied
    embedding is copied too but must stay: token lookups read it);
  - without a copy nothing changes;
  - stdout and stderr (timing masked) of a single-shot run are the same with
    and without the release.
The model (gen_synth_model.py --shapes rss) has large layers next to its
embedding, so R is about a third of the file. Under qemu-user the counts are
those of the qemu process; MADV_DONTNEED is passed to the host.
python3 stdlib only.
"""

import argparse
import os
import shlex
import struct
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e2e  # noqa: E402

HDR = "<4sIIIIIIIIIffIIIIQQQQQQI12s"
FLAG_FP16, FLAG_Q4_LAYERS = 4, 8


def align64(n):
    return (n + 63) & ~63


def released_bytes(path, page):
    """Bytes q8_release_src drops for every layer matrix of the model."""
    with open(path, "rb") as f:
        h = struct.unpack(HDR, f.read(struct.calcsize(HDR)))
    (_, ver, dim, hid, L, H, KV, hd, _, _, _, _, _, _, _, flags,
     _, _, off_layers, stride, _, _, q4_mask, _) = h
    fp16 = ver >= 2 or (flags & FLAG_FP16)
    q4_mask = ((q4_mask & 0x7F) or 0x7F) if (ver == 3 and flags & FLAG_Q4_LAYERS) else 0
    # row stride of projection i (q,k,v,o,gate,up,down): Q4 rows hold K/2 code bytes
    rs = lambda K, i: (K >> 1 if q4_mask >> i & 1 else K) + (K >> 4 if fp16 else K >> 3)
    qd, kvd = H * hd, KV * hd
    total = 0
    for l in range(L):
        o = align64(off_layers + l * stride + 4 * (2 * dim + 2 * hd))
        ranges = []
        ranges.append((o, (qd + 2 * kvd) * rs(dim, 0)))    # fused q/k/v
        o = align64(align64(align64(o + qd * rs(dim, 0)) + kvd * rs(dim, 1)) + kvd * rs(dim, 2))
        ranges.append((o, dim * rs(qd, 3)))                # o_proj
        o = align64(o + dim * rs(qd, 3))
        ranges.append((o, 2 * hid * rs(dim, 4)))           # gate/up
        o = align64(align64(o + hid * rs(dim, 4)) + hid * rs(dim, 5))
        ranges.append((o, dim * rs(hid, 6)))               # down_proj
        for start, size in ranges:
            a = -(-start // page) * page
            b = (start + size) // page * page
            total += max(0, b - a)
    return total


def status_kb(pid):
    d = {}
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            k, _, v = line.partition(":")
            if k in ("VmRSS", "VmHWM"):
                d[k] = int(v.split()[0]) * 1024
    return d


def idle_rss(run, binary, model, extra):
    cmd = run + [binary, "-m", model, "--worker", "-t", "1"] + extra
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        hdr = p.stdout.read(8)
        if len(hdr) != 8 or hdr[5] != 0x81:
            raise RuntimeError(f"{extra}: no READY frame ({hdr!r}) {p.stderr.read()!r}")
        p.stdout.read(struct.unpack("<I", hdr[:4])[0])
        return status_kb(p.pid)
    finally:
        p.stdin.close()
        p.wait(timeout=120)


def single(run, binary, model, extra):
    cmd = run + [binary, "-m", model, "-p", "hello", "-n", "8", "-t", "2"] + extra
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=600)
    return p.returncode, p.stdout, e2e.mask_timing(p.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--q4", action="store_true",
                    help="the model has Q4 layers: test the Q4 kernels' copies (q4il, NUMA copy for q4r1)")
    a = ap.parse_args()
    run = shlex.split(a.run)
    page = 4096 if run else os.sysconf("SC_PAGE_SIZE")   # qemu-user: 4 KiB target pages
    R = released_bytes(a.model, page)
    fsize = os.path.getsize(a.model)
    print(f"INFO  model {fsize / 1e6:.1f} MB, layer pages to release {R / 1e6:.1f} MB (page {page})")
    fails = []

    def check(desc, ok):
        print(f"{'PASS' if ok else 'FAIL'}  {desc}")
        if not ok:
            fails.append(desc)

    have_i8mm = True
    if not run:
        try:
            have_i8mm = " i8mm" in open("/proc/cpuinfo").read()
        except OSError:
            pass
    copy_cases = [["--kernel", "r2pf512", "--numa-interleave=1"], ["--kernel", "r1legacy", "--numa-interleave=1"],
                  ["--kernel", "il16sdot", "--numa-interleave=0"], ["--kernel", "il16sdot", "--numa-interleave=1"]]
    if have_i8mm:
        copy_cases.append(["--kernel", "il8mmla", "--numa-interleave=0"])
    else:
        print("SKIP  il8mmla (CPU without i8mm)")
    nocopy = ["--kernel", "r2pf512", "--numa-interleave=0"]
    if a.q4:
        # every layer matrix is Q4: its copies follow the Q4 kernel
        copy_cases = [["--q4-kernel", "q4r1", "--numa-interleave=1"], ["--q4-kernel", "q4il", "--numa-interleave=0"],
                      ["--q4-kernel", "q4il", "--numa-interleave=1"],
                      ["--q4-kernel", "q4il", "--kernel", "r2pf512", "--numa-interleave=0"]]
        nocopy = ["--kernel", "r2pf512", "--q4-kernel", "q4r1", "--numa-interleave=0"]
    for extra in copy_cases:
        rel = idle_rss(run, a.bin, a.model, extra)
        keep = idle_rss(run, a.bin, a.model, extra + ["--keep-mapped-weights"])
        d, dh = keep["VmRSS"] - rel["VmRSS"], keep["VmHWM"] - rel["VmHWM"]
        tag = " ".join(extra)
        check(f"{tag}: idle RSS {rel['VmRSS'] / 1e6:.1f} MB vs {keep['VmRSS'] / 1e6:.1f} MB kept "
              f"(drop {d / 1e6:.1f} MB, expected {R / 1e6:.1f})", 0.9 * R <= d <= 1.1 * R + (1 << 20))
        check(f"{tag}: peak RSS {rel['VmHWM'] / 1e6:.1f} MB vs {keep['VmHWM'] / 1e6:.1f} MB kept "
              f"(drop {dh / 1e6:.1f} MB)", dh >= 0.5 * R)
        # the copy itself (anonymous) is still there: RSS well above the no-copy case
    rel = idle_rss(run, a.bin, a.model, nocopy)
    keep = idle_rss(run, a.bin, a.model, nocopy + ["--keep-mapped-weights"])
    d = keep["VmRSS"] - rel["VmRSS"]
    check(f"no copy: --keep-mapped-weights changes nothing (RSS diff {d / 1e6:+.1f} MB)", abs(d) < (2 << 20))
    copy = idle_rss(run, a.bin, a.model, copy_cases[0])
    check(f"copy still resident: {copy['VmRSS'] / 1e6:.1f} MB vs no copy {rel['VmRSS'] / 1e6:.1f} MB",
          copy["VmRSS"] - rel["VmRSS"] > 0.3 * fsize)

    for extra in copy_cases + [nocopy]:
        r1 = single(run, a.bin, a.model, extra)
        r2 = single(run, a.bin, a.model, extra + ["--keep-mapped-weights"])
        check(f"{' '.join(extra)}: same output with and without the release (rc {r1[0]})",
              r1[0] == 0 and r1 == r2)
    print(f"rss_test: {len(fails)} failure(s)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
