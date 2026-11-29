#!/usr/bin/env python3
"""Compare the AArch64 kernel port against shipped x86 golden vectors.

Pure standard library (no numpy), so it runs on a bare aarch64 box.

Usage:
  cmp_golden.py --a64 build/a64/kt_a64 --test-math build/a64/test_math \
                --golden build/golden [--a64-run "qemu-aarch64 -cpu max"]
                [--kernel name[,name...]] [--list]

For every selected kernel chunk it feeds <chunk>.in to the A64 driver and
compares stdout byte-for-byte with <chunk>.out (for "records" kernels each
case is located and reported individually). Exit status 1 on any mismatch,
driver failure, or a corrupted golden file.
"""

import argparse
import hashlib
import json
import os
import shlex
import struct
import subprocess
import sys
import time


def describe(exp, got, maxshow=4):
    """Show the first differing 4-byte words."""
    lines = []
    for off in range(0, max(len(exp), len(got)), 4):
        e, g = exp[off:off + 4], got[off:off + 4]
        if e != g:
            ef = struct.unpack("<f", e)[0] if len(e) == 4 else None
            gf = struct.unpack("<f", g)[0] if len(g) == 4 else None
            lines.append(f"      +{off}: x86 {e.hex()} ({ef!r})  a64 {g.hex()} ({gf!r})")
            if len(lines) >= maxshow:
                break
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a64", required=True)
    ap.add_argument("--a64-run", default="")
    ap.add_argument("--test-math", default="", help="A64 test_math binary")
    ap.add_argument("--golden", required=True)
    ap.add_argument("--kernel", default="")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--max-report", type=int, default=5)
    args = ap.parse_args()

    with open(os.path.join(args.golden, "MANIFEST.json")) as f:
        man = json.load(f)
    if args.list:
        for k in man["kernels"]:
            print(f"{k['name']:20s} {k['cases']:6d} cases  {len(k['chunks'])} chunk(s)")
        return 0
    want = [w for w in args.kernel.replace(" ", ",").split(",") if w]
    names = [k["name"] for k in man["kernels"]]
    for w in want:
        if w not in names:
            sys.exit(f"unknown kernel {w!r}; known: {', '.join(names)}")

    work = os.path.join(os.path.dirname(os.path.abspath(args.a64)), "work")
    os.makedirs(work, exist_ok=True)
    cmd = shlex.split(args.a64_run) + [os.path.abspath(args.a64)]
    total_bad = 0
    total_cases = 0
    for k in man["kernels"]:
        if want and k["name"] not in want:
            continue
        t0 = time.time()
        bad_cases = 0
        reports = []
        for ch in k["chunks"]:
            with open(os.path.join(args.golden, ch["base"] + ".in"), "rb") as f:
                blob = f.read()
            with open(os.path.join(args.golden, ch["base"] + ".out"), "rb") as f:
                exp = f.read()
            if hashlib.sha256(blob).hexdigest() != ch["sha256_in"] or \
                    hashlib.sha256(exp).hexdigest() != ch["sha256_out"]:
                print(f"{ch['base']}: golden file checksum mismatch (corrupt copy?)")
                return 1
            if k.get("driver") == "test_math":
                if not args.test_math:
                    print("test_math group selected but --test-math not given")
                    return 1
                tcmd = shlex.split(args.a64_run) + [os.path.abspath(args.test_math)]
                n = k["in_len"]
                got, rc, err = b"", 0, b""
                for j in range(0, len(blob), n):
                    q = subprocess.run(tcmd, input=blob[j:j + n], capture_output=True, cwd=work)
                    got += q.stdout
                    if q.returncode:
                        rc, err = q.returncode, q.stderr
                p = subprocess.CompletedProcess(tcmd, rc, got, err)
            else:
                p = subprocess.run(cmd, input=blob, capture_output=True, cwd=work)
            got = p.stdout
            if p.returncode != 0:
                reports.append(f"  {ch['base']}: driver exit {p.returncode}: {p.stderr[:300]!r}")
                bad_cases += ch["cases"]
                continue
            if ch["out_lens"] is None:              # stream mode
                if got != exp:
                    i = next((j for j in range(min(len(got), len(exp))) if got[j] != exp[j]),
                             min(len(got), len(exp)))
                    reports.append(f"  {ch['base']}: stream differs at byte {i} "
                                   f"(x86 {exp[i:i+24]!r} / a64 {got[i:i+24]!r})")
                    bad_cases += 1
                continue
            if len(got) != len(exp):
                reports.append(f"  {ch['base']}: output length {len(got)} != {len(exp)}")
            off = 0
            for lab, n in zip(ch["labels"], ch["out_lens"]):
                e, g = exp[off:off + n], got[off:off + n]
                if e != g:
                    bad_cases += 1
                    if len(reports) < args.max_report:
                        reports.append(f"  MISMATCH {lab}\n{describe(e, g)}")
                off += n
        dt = time.time() - t0
        status = "PASS" if bad_cases == 0 else "FAIL"
        print(f"{status}  {k['name']:20s} {k['cases']:6d} cases  "
              f"{bad_cases:5d} differing  ({dt:.1f}s)", flush=True)
        for r in reports:
            print(r)
        total_bad += bad_cases
        total_cases += k["cases"]
    for f in os.listdir(work):
        os.remove(os.path.join(work, f))
    print(f"{'ALL PASS' if total_bad == 0 else 'FAILURES'}: {total_cases} cases, "
          f"{total_bad} differing")
    return 0 if total_bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
