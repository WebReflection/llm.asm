#!/usr/bin/env python3
"""Fast-mode kernel tests for Q4_0 / Q4_K weights (q4.inc, q4il.inc).

Pure standard library (runs natively on a bare aarch64 box). Same idea as
fast_kernels.py for Q8.

Drivers: the exact golden driver (build/a64/kt_a64, byte-exact with x86 by
test-kernels-a64) and one or more fast drivers "name:path": kt_a64 linked with
a fast matmul.o (any fixed variant: the plain Q4 kernels), or with the
run-time selection build forced to a Q4 kernel by tests/kt_sel.s (q4r1, q4il;
q4il repacks every matrix per call into the interleaved layout).

Part A, golden inputs: the matmul_q4_0_range and matmul_q4k_range records of
build/golden (recorded with the x86 engine). For every fast driver:
  * bytes outside [r0, r1) keep the golden fill pattern;
  * every row is within the bound below of the golden (= exact) output;
  * all fast drivers give identical bytes.
Part B, row independence: random Q4_0 / Q4_K matrices (several K, with and
without the Q4_0 64-weight tail, saturated codes); each row alone, the whole
range, every length 1..9 at offsets 0..3 and end-aligned, random, empty and
reversed ranges. Per driver every row must be BYTE-identical to its single-row
result, rows outside the range untouched; all drivers identical; bound vs
exact.

Error bound (float summation order only; DESIGN.md "Q4 weights"). All modes
compute the same per-block factors with the same operations:
  Q4_0: s_b = fl(ws_b * xs_b)
  Q4_K: S_j = fl(fl(float(sc_j) * d) * xs_j), M_j = fl(float(m_j) * dmin),
        xsum_j = fl(float(sum of the block's xq) * xs_j)
and the same real number
  Q4_0: R = sum_b s_b * sum_l d_{b,l}
  Q4_K: R = sum_j S_j * sum_l d_{j,l} - sum_j M_j * xsum_j
with d_{.,l} the exact int dots of 4 adjacent products (8 per block). Integer
parts are exact (|block total| <= 32 * 15 * 127 < 2^24, so scvtf is exact).
The float part is a sum of terms accumulated with fmla (one rounding, product
exact) and fadd / fsub / faddp (one rounding each). With h the most roundings
any term passes through and N the number of rounded operations:
    |computed - R| <= gamma_h * T + N * 2^-150,  gamma_h = h*u/(1 - h*u), u = 2^-24
    T = sum |factor| * sum_l |d_l|  (+ sum_j |M_j * xsum_j| for Q4_K)
    h <= ceil(nb/4) + 8 (accumulator chain, tail, row reduction) in every mode,
    N <= 10*nb + 16
    |fast - exact| <= 2 * gamma_h * T + 2 * N * 2^-150
Rows whose exact result is not finite, whose factors are not finite, or where
T * (1 + gamma_h) overflows float32 are excluded from the bound check and
counted.
"""

import argparse
import json
import math
import os
import random
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fast_kernels import (FILL, FLT_MAX, U, Rec, Report, f32, f32s, ranges_for, run_driver,  # noqa: E402
                          split_records)

OP_QUANT4, OP_MATMUL4 = 26, 28
NAME = {1: "Q4_0", 2: "Q4_K"}


def stride4(K):
    return K // 2 + K // 16


def quant4_rec(xbytes, K):
    r = Rec(OP_QUANT4)
    r.args[0] = r.add(xbytes)
    r.args[1] = K
    r.out_new(K + K // 8 + K // 8, b"\xA5")
    return r


def matmul4_rec(wtype, W, xbytes, K, M, r0, r1):
    r = Rec(OP_MATMUL4)
    r.args[:6] = [wtype, r.add(W), r.add(xbytes), K, r0, r1]
    r.out_new(M * 4, FILL)
    return r


def unq4(q, K):
    nb = K // 32
    return (struct.unpack(f"<{K}b", q[:K]), struct.unpack(f"<{nb}f", q[K:K + 4 * nb]),
            struct.unpack(f"<{nb}f", q[K + 4 * nb:K + 8 * nb]))


def codes_of(row, K):
    """Unsigned 4-bit codes of a row in weight order."""
    c = [0] * K
    for g in range(K // 64):
        p = row[32 * g:32 * g + 32]
        o = 64 * g
        for j in range(32):
            c[o + j] = p[j] & 15
            c[o + 32 + j] = p[j] >> 4
    return c


def abs_lanes(c, xq, o, off):
    """sum over the 8 lanes of block at o of |sum of 4 products (c - off) * xq|."""
    a = 0
    for j in range(8):
        q = o + 4 * j
        a += abs((c[q] - off) * xq[q] + (c[q + 1] - off) * xq[q + 1] + (c[q + 2] - off) * xq[q + 2]
                 + (c[q + 3] - off) * xq[q + 3])
    return a


def row_bound(wtype, row, K, xq, xs, xsum):
    """|fast - exact| bound for one row, or None if not applicable."""
    nb = K // 32
    c = codes_of(row, K)
    T = 0.0
    if wtype == 1:
        ws = struct.unpack(f"<{nb}e", row[K // 2:K // 2 + 2 * nb])
        for b in range(nb):
            s = f32(ws[b] * xs[b])
            if not math.isfinite(s):
                return None
            if s != 0.0:
                T += abs(s) * abs_lanes(c, xq, 32 * b, 8)
    else:
        for sb in range(K // 256):
            h = row[K // 2 + 16 * sb:K // 2 + 16 * sb + 16]
            d, dmin = struct.unpack("<2e", h[:4])
            hb = struct.unpack("<I", h[12:16])[0]
            for j in range(8):
                sc = (h[4 + j] & 15) | (((hb >> (2 * j)) & 3) << 4)
                mn = (h[4 + j] >> 4) | (((hb >> (16 + 2 * j)) & 3) << 4)
                b = 8 * sb + j
                S = f32(f32(sc * d) * xs[b])
                Mm = f32(mn * dmin)
                if not (math.isfinite(S) and math.isfinite(Mm) and math.isfinite(xsum[b])):
                    return None
                if S != 0.0:
                    T += abs(S) * abs_lanes(c, xq, 32 * b, 0)
                T += abs(Mm * xsum[b])
    hh = -(-nb // 4) + 8
    gamma = hh * U / (1 - hh * U)
    if not math.isfinite(T) or T * (1 + gamma) >= FLT_MAX:
        return None
    N = 10 * nb + 16
    return 2 * gamma * T * (1 + 2.0 ** -40) + 2 * N * 2.0 ** -150


def check_out(rep, name, label, got, fill, r0, r1, M, ref_bytes, ref_kind, bounds, ref_vals):
    """Rows outside [r0, r1) untouched; rows inside equal ref_bytes (if given)
    and within bounds of ref_vals (if given). Returns max |diff| / bound."""
    worst = 0.0
    for r in range(M):
        g = got[4 * r:4 * r + 4]
        if not (r0 <= r < r1):
            if g != fill[4 * r:4 * r + 4]:
                rep.fail(f"{name} {label}: row {r} outside [{r0},{r1}) was written ({g.hex()})")
            continue
        if ref_bytes is not None and g != ref_bytes[4 * r:4 * r + 4]:
            rep.fail(f"{name} {label}: row {r} {g.hex()} != {ref_kind} {ref_bytes[4 * r:4 * r + 4].hex()}")
        if bounds is not None and bounds[r] is not None:
            e = ref_vals[r]
            f = struct.unpack("<f", g)[0]
            if not (abs(f - e) <= bounds[r]):
                rep.fail(f"{name} {label}: row {r} fast {f!r} exact {e!r} |diff| {abs(f - e):.3g} "
                         f"> bound {bounds[r]:.3g}")
            elif bounds[r] > 0:
                worst = max(worst, abs(f - e) / bounds[r])
    return worst


# ----------------------------------------------------------------------------
def part_a(args, kts):
    man = json.load(open(os.path.join(args.golden, "MANIFEST.json")))
    cases = []
    for kname in ("matmul_q4_0_range", "matmul_q4k_range"):
        k = next((k for k in man["kernels"] if k["name"] == kname), None)
        if k is None:
            sys.exit(f"{args.golden}: no {kname} group (goldens recorded before the Q4 kernels: make golden-x86)")
        for ch in k["chunks"]:
            blob = open(os.path.join(args.golden, ch["base"] + ".in"), "rb").read()
            out = open(os.path.join(args.golden, ch["base"] + ".out"), "rb").read()
            o = 0
            for rec, lab, n in zip(split_records(blob), ch["labels"], ch["out_lens"]):
                exp = out[o:o + n]
                o += n
                a = rec["args"]
                wtype, K, r0, r1 = a[0], a[3], a[4], a[5]
                M = rec["out_len"] // 4
                raw = rec["raw"]
                cases.append(dict(label=lab, raw=raw, exp=exp, fill=raw[rec["out_off"]:rec["out_off"] + n],
                                  wtype=wtype, K=K, r0=r0, r1=r1, M=M, W=raw[a[1]:a[1] + M * stride4(K)],
                                  x=raw[a[2]:a[2] + 4 * K]))
    need = [c for c in cases if c["r0"] < c["r1"]]
    qouts = run_driver(args.exact_kt, args.a64_run,
                       [(quant4_rec(c["x"], c["K"]).bytes(), c["K"] + c["K"] // 4) for c in need])
    n_skip = n_rows = 0
    for c, q in zip(need, qouts):
        xq, xs, xsum = unq4(q, c["K"])
        ev = f32s(c["exp"])
        st = stride4(c["K"])
        c["bounds"] = [None] * c["M"]
        for r in range(c["r0"], c["r1"]):
            b = None
            if math.isfinite(ev[r]):
                b = row_bound(c["wtype"], c["W"][r * st:(r + 1) * st], c["K"], xq, xs, xsum)
            n_rows += 1
            n_skip += b is None
            c["bounds"][r] = b
    print(f"part A (golden inputs): {len(cases)} Q4 matmul records ({n_rows} rows, {n_skip} excluded from the "
          f"bound: non-finite exact result or factors, or float32 overflow possible)")
    total_bad = 0
    first = None
    for name, kt in kts:
        rep = Report(args.max_report)
        outs = run_driver(kt, args.a64_run, [(c["raw"], len(c["exp"])) for c in cases])
        worst = 0.0
        for c, got in zip(cases, outs):
            worst = max(worst, check_out(rep, name, c["label"], got, c["fill"], c["r0"], c["r1"], c["M"], None,
                                         "", c.get("bounds"), f32s(c["exp"])))
        if first is None:
            first = (name, outs)
        else:
            for c, got, ref in zip(cases, outs, first[1]):
                if got != ref:
                    rep.fail(f"{name} {c['label']}: differs from {first[0]}")
        st = "PASS" if rep.bad == 0 else "FAIL"
        print(f"{st}  A {name:10s} {len(cases):5d} cases  {rep.bad:4d} problems  (max |diff|/bound {worst:.3f})")
        for l in rep.lines:
            print(l)
        total_bad += rep.bad
    return total_bad


# ----------------------------------------------------------------------------
def gen_x(rng, K):
    scale = rng.choice([1e-3, 0.5, 3.0, 100.0])
    x = [rng.gauss(0, scale) for _ in range(K)]
    for _ in range(rng.randint(0, 3)):
        x[rng.randrange(K)] *= 1000.0
    if rng.random() < 0.2:
        b = rng.randrange(K // 32)
        x[32 * b:32 * b + 32] = [0.0] * 32
    return struct.pack(f"<{K}f", *x)


def gen_q4_0(rng, K, M, sat=False):
    rows = bytearray()
    nb = K // 32
    for r in range(M):
        if sat:
            rows += bytes([0xFF if r % 2 == 0 else 0x00]) * (K // 2)
            rows += struct.pack(f"<{nb}e", *[0.125] * nb)
        else:
            rows += bytes(rng.getrandbits(8) for _ in range(K // 2))
            s = [rng.gauss(0, 0.01) if rng.random() > 0.05 else 0.0 for _ in range(nb)]
            rows += struct.pack(f"<{nb}e", *s)
    return bytes(rows)


def gen_q4k(rng, K, M, sat=False):
    rows = bytearray()
    for r in range(M):
        rows += (bytes([0xFF]) * (K // 2)) if sat else bytes(rng.getrandbits(8) for _ in range(K // 2))
        for _ in range(K // 256):
            if sat:
                rows += struct.pack("<2e", 0.01, 0.01) + b"\xFF" * 12
            else:
                d = abs(rng.gauss(0, 0.002)) if rng.random() > 0.05 else 0.0
                dm = abs(rng.gauss(0, 0.01)) if rng.random() > 0.1 else 0.0
                rows += struct.pack("<2e", d, dm) + bytes(rng.getrandbits(8) for _ in range(12))
    return bytes(rows)


def part_b(args, kts):
    rng = random.Random(args.seed)
    mats = []
    for wtype, Ks, gen in ((1, [64, 128, 192, 256, 320, 448, 1024, 1088, 3072, 2560, 4096, 6144, 9728], gen_q4_0),
                           (2, [256, 512, 768, 1024, 2048, 3072, 2560, 4096, 6144, 9728], gen_q4k)):
        for i, K in enumerate(Ks):
            M = rng.randint(1, 13) if K < 2560 else rng.randint(5, 9)
            if i == 3:
                M = 37
            mats.append(dict(wtype=wtype, K=K, M=M, W=gen(rng, K, M), x=gen_x(rng, K), ranges=ranges_for(rng, M)))
        mats.append(dict(wtype=wtype, K=16384, M=5, W=gen(rng, 16384, 5), x=gen_x(rng, 16384),
                         ranges=ranges_for(rng, 5)))
        # saturated: every code at an extreme, every |xq| = 127
        K = 1088 if wtype == 1 else 16384
        x = struct.pack(f"<{K}f", *[(-1.0) ** (i // 32) for i in range(K)])
        mats.append(dict(wtype=wtype, K=K, M=6, W=gen(rng, K, 6, sat=True), x=x, ranges=ranges_for(rng, 6)))
        x = struct.pack(f"<{K}f", *[1.0] * K)
        mats.append(dict(wtype=wtype, K=K, M=5, W=gen(rng, K, 5, sat=True), x=x, ranges=ranges_for(rng, 5)))
    recs = []
    for m in mats:
        for (r0, r1) in m["ranges"]:
            recs.append((matmul4_rec(m["wtype"], m["W"], m["x"], m["K"], m["M"], r0, r1).bytes(), 4 * m["M"]))
    ex = run_driver(args.exact_kt, args.a64_run,
                    [(matmul4_rec(m["wtype"], m["W"], m["x"], m["K"], m["M"], 0, m["M"]).bytes(), 4 * m["M"])
                     for m in mats])
    qs = run_driver(args.exact_kt, args.a64_run,
                    [(quant4_rec(m["x"], m["K"]).bytes(), m["K"] + m["K"] // 4) for m in mats])
    n_skip = 0
    for m, e, q in zip(mats, ex, qs):
        xq, xs, xsum = unq4(q, m["K"])
        st = stride4(m["K"])
        m["exact"] = e
        ev = f32s(e)
        m["bounds"] = [row_bound(m["wtype"], m["W"][r * st:(r + 1) * st], m["K"], xq, xs, xsum)
                       if math.isfinite(ev[r]) else None for r in range(m["M"])]
        n_skip += sum(b is None for b in m["bounds"])
    print(f"part B (row independence): {len(mats)} random matrices, {len(recs)} range calls per driver "
          f"({n_skip} rows excluded from the bound)")
    total_bad = 0
    first = None
    for name, kt in kts:
        rep = Report(args.max_report)
        outs = run_driver(kt, args.a64_run, recs)
        i = 0
        singles_all = []
        worst = 0.0
        for m in mats:
            M = m["M"]
            fill = FILL * M
            singles = bytearray(fill)
            by_range = {}
            for (r0, r1) in m["ranges"]:
                by_range[(r0, r1)] = outs[i]
                if r1 == r0 + 1:
                    singles[4 * r0:4 * r0 + 4] = outs[i][4 * r0:4 * r0 + 4]
                i += 1
            singles = bytes(singles)
            singles_all.append(singles)
            lab = f"{NAME[m['wtype']]} K={m['K']} M={M}"
            worst = max(worst, check_out(rep, name, lab + " singles", singles, fill, 0, M, M, None, "",
                                         m["bounds"], f32s(m["exact"])))
            for (r0, r1), got in by_range.items():
                check_out(rep, name, lab + f" rows=[{r0},{r1})", got, fill, r0, r1, M, singles,
                          "single-row result", None, None)
        if first is None:
            first = (name, singles_all)
        else:
            for m, a, b in zip(mats, singles_all, first[1]):
                if a != b:
                    rep.fail(f"{name} {NAME[m['wtype']]} K={m['K']} M={m['M']}: differs from {first[0]}")
        st = "PASS" if rep.bad == 0 else "FAIL"
        print(f"{st}  B {name:10s} {len(recs):5d} calls  {rep.bad:4d} problems  (max |diff|/bound {worst:.3f})")
        for l in rep.lines:
            print(l)
        total_bad += rep.bad
    return total_bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exact-kt", required=True)
    ap.add_argument("--kt", action="append", required=True, metavar="NAME:PATH",
                    help="fast driver; all must give identical bytes")
    ap.add_argument("--a64-run", default="")
    ap.add_argument("--golden", required=True)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--parts", default="AB")
    ap.add_argument("--max-report", type=int, default=6)
    args = ap.parse_args()
    kts = [tuple(k.split(":", 1)) for k in args.kt]
    for _, kt in kts + [("exact", args.exact_kt)]:
        if not os.path.isfile(kt):
            sys.exit(f"missing driver {kt}")
    bad = 0
    if "A" in args.parts:
        bad += part_a(args, kts)
    if "B" in args.parts:
        bad += part_b(args, kts)
    print(f"{'ALL PASS' if bad == 0 else 'FAILURES'}: fast Q4 kernels ({len(kts)} drivers), {bad} problems")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
