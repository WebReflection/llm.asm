#!/usr/bin/env python3
"""
bigfile_test.py -- a model FILE larger than 4 GiB, without 4 GiB of weights.

Writes a sparse copy of a small synthetic model (default synth-s1-v2.asmbin)
whose sections are moved up in the file through the u64 header offsets: the
tokenizer stays near the start, the embedding / LM head matrix straddles the
2^32-byte mark (some rows below it, most above), the layers and the final norm
lie wholly above it. The gap is a hole (no disk blocks). Every engine run on
the big file must print exactly what it prints on the original file
(stdout, exit status, --dump-logits bytes): any 32-bit truncation of an
offset, a pointer sum or the mapping length reads other bytes or faults.

Also checks that the big file cut short by 4 KiB is rejected with the
"shorter than its header says" message (exit 2).

Usage: bigfile_test.py --src MODEL --dir DIR --bin NAME=PATH[:RUNPREFIX] ...
       [--args-extra NAME="--kernel x"] (repeatable per NAME via a second --bin)
"""

import argparse
import hashlib
import os
import shlex
import struct
import subprocess
import sys
import tempfile

HDR = struct.Struct("<4sIIIIIIIIIffIIIIQQQQQQ16s")
TRUNC_MSG = b"error: model file is shorter than its header says (truncated or incomplete copy)\n"


def make_big(src, dst):
    with open(src, "rb") as f:
        b = f.read()
    h = list(HDR.unpack_from(b, 0))
    (dim, hid, L, nh, nkv, hd, vocab) = h[2:9]
    flags = h[15]
    off_tok, off_emb, off_lay, stride, off_fn, fsize = h[16:22]
    shift = 4 if (h[1] == 2 or flags & 4) else 3
    rs = dim + (dim >> shift)
    emb_len = vocab * rs
    # embedding: 1/8 of its rows below 2^32, the rest above (64-byte aligned)
    new_emb = ((1 << 32) - (vocab // 8) * rs) & ~63
    new_lay = (new_emb + emb_len + 4096 + 63) & ~63
    new_fn = (new_lay + L * stride + 63) & ~63
    new_size = (new_fn + 4 * dim + 63) & ~63
    assert new_emb < (1 << 32) < new_emb + emb_len and new_lay > (1 << 32)
    h[17], h[18], h[20], h[21] = new_emb, new_lay, new_fn, new_size
    with open(dst, "wb") as f:
        f.write(b[:off_emb])                                  # header + tokenizer as they are
        f.seek(0)
        f.write(HDR.pack(*h))
        f.seek(new_emb)
        f.write(b[off_emb:off_emb + emb_len])
        f.seek(new_lay)
        f.write(b[off_lay:off_lay + L * stride])
        f.seek(new_fn)
        f.write(b[off_fn:off_fn + 4 * dim])
        f.truncate(new_size)
    return new_size, new_emb, new_lay


def run(cmd, timeout):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--bin", action="append", required=True,
                    help='NAME=PATH, optionally followed by "|RUN PREFIX|EXTRA ARGS"')
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--keep", action="store_true", help="keep the big file")
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    big = os.path.join(a.dir, "big-" + os.path.basename(a.src))
    size, oe, ol = make_big(a.src, big)
    st = os.stat(big)
    print(f"big file {big}: {size:,} bytes (> 2^32: {size > 1 << 32}), {st.st_blocks * 512:,} bytes on disk; "
          f"embedding at {oe:#x} (straddles 2^32), layers at {ol:#x}")
    if size <= 1 << 32:
        sys.exit("FAIL big file is not larger than 4 GiB")
    short = os.path.join(a.dir, "big-short.asmbin")
    with open(big, "rb") as f, open(short, "wb") as g:
        g.write(f.read(1 << 20))
        g.truncate(size - 4096)

    fails = 0
    cases = [["-p", "The capital of France is", "-n", "8", "-t", "1", "--print-tokens"],
             ["-p", "Write a short poem about the sea.", "-n", "8", "-t", "3", "--temp", "0.8",
              "--seed", "7", "--print-tokens"],
             ["--tokens", "151644,872,198,9707,151645,198", "-n", "4", "-t", "2", "--dump-logits", "@DUMP@"]]
    with tempfile.TemporaryDirectory() as td:
        for spec in a.bin:
            name, rest = spec.split("=", 1)
            parts = rest.split("|")
            path = parts[0]
            prefix = shlex.split(parts[1]) if len(parts) > 1 else []
            extra = shlex.split(parts[2]) if len(parts) > 2 else []
            for i, args in enumerate(cases):
                outs = []
                for m in (a.src, big):
                    dump = os.path.join(td, f"d{i}-{len(outs)}.bin")
                    cmd = prefix + [path, "-m", m] + extra + [x.replace("@DUMP@", dump) for x in args]
                    rc, so, se = run(cmd, a.timeout)
                    d = open(dump, "rb").read() if os.path.exists(dump) else b""
                    outs.append((rc, so, hashlib.sha256(d).hexdigest()))
                ok = outs[0] == outs[1] and outs[0][0] == 0
                fails += not ok
                print(f"{'PASS' if ok else 'FAIL'}  {name} {' '.join(extra)} case {i}: big file == original"
                      + ("" if ok else f" (rc {outs[0][0]} / {outs[1][0]})"))
            rc, so, se = run(prefix + [path, "-m", short] + extra + ["-n", "1", "-t", "1"], a.timeout)
            ok = rc == 2 and se == TRUNC_MSG and so == b""
            fails += not ok
            print(f"{'PASS' if ok else 'FAIL'}  {name} {' '.join(extra)}: big file cut short -> truncated error, exit 2")
    os.remove(short)
    if not a.keep:
        os.remove(big)
    print("ALL PASS" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
