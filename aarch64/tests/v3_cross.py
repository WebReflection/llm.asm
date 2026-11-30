#!/usr/bin/env python3
"""The two .asmbin version 3 layouts against every engine.

Version 3 is used by two layouts (aarch64/DESIGN.md, "The two version 3
layouts"): Qwen3.5 (layer stride 0, layer table, 256-byte header) and Qwen3
with Q4 tensors (uniform layer stride, 128-byte header, Q4 flags). The header
decides which one a file is. This test gives each engine the files of the
layout it does not read, and files that mix the two, and expects exit status
2 and exactly one error line, never a crash:

  x86 default build   reads Q4; a Qwen3.5 file names the qwen35 build
  x86 qwen35 build    reads Qwen3.5; a Q4 file names the default build
  ARM                 reads both; only the mixed files are errors

The x86 engines are optional (--x86, --x86-q35), so the ARM part runs natively
from a golden pack.
"""
import argparse
import os
import shlex
import struct
import subprocess
import sys
import tempfile

E_Q35 = "error: this is a Qwen3.5 model file (.asmbin v3 with a layer table); use the qwen35 build (make inference-qwen35)\n"
E_Q4 = "error: this is a Q4 model file (.asmbin v3 with a uniform layer stride); use the default build (make inference)\n"
E_Q35Q4 = "error: Qwen3.5 model file with Q4 flags, which is not supported\n"
E_Q4TAB = "error: .asmbin v3 with a uniform layer stride and a 256-byte header: neither a Q4 nor a Qwen3.5 file\n"

Q4_MODEL = "synth-q0-q40e.asmbin"
Q35_MODEL = "synth-q3-v3.asmbin"
RUN_ARGS = ["--raw", "--tokens", "9707,17,42", "-n", "4", "-t", "2", "--print-tokens"]

fails = 0


def check(ok, what):
    global fails
    print(("PASS  " if ok else "FAIL  ") + what)
    if not ok:
        fails += 1


def run(cmd, model, timeout):
    p = subprocess.run(cmd + ["-m", model] + RUN_ARGS, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       stdin=subprocess.DEVNULL, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def expect_error(name, cmd, model, line, timeout):
    rc, out, err = run(cmd, model, timeout)
    ok = rc == 2 and out == b"" and err == line.encode()
    check(ok, "%-10s %-28s exit 2, one line: %s" % (name, os.path.basename(model), line.split(";")[0].strip()))
    if not ok:
        print("      got exit %d, stdout %r, stderr %r" % (rc, out[:200], err[:300]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--x86", default="", help="x86 default build (reads the Q4 layout)")
    ap.add_argument("--x86-q35", default="", help="x86 qwen35 build")
    ap.add_argument("--x86-run", default="")
    ap.add_argument("--a64", action="append", default=[], help="name=binary, ARM engine (repeatable)")
    ap.add_argument("--a64-run", default="")
    ap.add_argument("--models", required=True, help="directory with " + Q4_MODEL)
    ap.add_argument("--models35", required=True, help="directory with " + Q35_MODEL)
    ap.add_argument("--timeout", type=float, default=300)
    args = ap.parse_args()

    q4 = os.path.join(args.models, Q4_MODEL)
    q35 = os.path.join(args.models35, Q35_MODEL)
    q4_tab = os.path.join(args.models, "bad_q4_layer_table.asmbin")
    q35_flags = os.path.join(args.models35, "bad35_q4_flags.asmbin")
    for p in (q4, q35, q4_tab, q35_flags):
        if not os.path.exists(p):
            sys.exit("missing %s" % p)

    with tempfile.TemporaryDirectory() as tmp:
        # the two edits no shared matrix can hold, because each x86 build answers
        # them with the other build's name: a Q4 file with layer stride 0, and
        # a Qwen3.5 file with a layer stride
        with open(q4, "rb") as f:
            b = bytearray(f.read())
        struct.pack_into("<Q", b, 88, 0)
        q4_stride0 = os.path.join(tmp, "q4_stride_0.asmbin")
        with open(q4_stride0, "wb") as f:
            f.write(b)
        with open(q35, "rb") as f:
            b = bytearray(f.read())
        struct.pack_into("<Q", b, 88, 4096)
        q35_stride = os.path.join(tmp, "q35_with_stride.asmbin")
        with open(q35_stride, "wb") as f:
            f.write(b)

        xrun = shlex.split(args.x86_run)
        arun = shlex.split(args.a64_run)
        ref = {}
        if args.x86:
            cmd = xrun + [args.x86]
            rc, out, err = run(cmd, q4, args.timeout)
            check(rc == 0 and out != b"", "x86        %-28s runs" % Q4_MODEL)
            ref[q4] = (out, err.split(b"\n[")[0])
            expect_error("x86", cmd, q35, E_Q35, args.timeout)
            expect_error("x86", cmd, q35_flags, E_Q35, args.timeout)
            expect_error("x86", cmd, q4_stride0, E_Q35, args.timeout)
            expect_error("x86", cmd, q4_tab, E_Q4TAB, args.timeout)
            expect_error("x86", cmd, q35_stride, E_Q4TAB, args.timeout)
        if args.x86_q35:
            cmd = xrun + [args.x86_q35]
            rc, out, err = run(cmd, q35, args.timeout)
            check(rc == 0 and out != b"", "x86-q35    %-28s runs" % Q35_MODEL)
            ref[q35] = (out, err.split(b"\n[")[0])
            expect_error("x86-q35", cmd, q4, E_Q4, args.timeout)
            expect_error("x86-q35", cmd, q4_tab, E_Q4, args.timeout)
            expect_error("x86-q35", cmd, q35_stride, E_Q4, args.timeout)
            expect_error("x86-q35", cmd, q35_flags, E_Q35Q4, args.timeout)
            expect_error("x86-q35", cmd, q4_stride0, E_Q35Q4, args.timeout)
        for spec in args.a64:
            name, _, binary = spec.partition("=")
            cmd = arun + [binary]
            for model in (q4, q35):
                rc, out, err = run(cmd, model, args.timeout)
                ok = rc == 0 and out != b""
                if ok and model in ref and name.endswith("exact"):
                    ok = (out, err.split(b"\n[")[0]) == ref[model]
                    what = "runs, same bytes as x86"
                else:
                    what = "runs"
                check(ok, "%-10s %-28s %s" % (name, os.path.basename(model), what))
            expect_error(name, cmd, q35_flags, E_Q35Q4, args.timeout)
            expect_error(name, cmd, q4_stride0, E_Q35Q4, args.timeout)
            expect_error(name, cmd, q4_tab, E_Q4TAB, args.timeout)
            expect_error(name, cmd, q35_stride, E_Q4TAB, args.timeout)

    print("FAILED: %d" % fails if fails else "ALL PASS")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
