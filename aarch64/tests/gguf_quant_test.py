#!/usr/bin/env python3
"""gguf_quant_test.py -- the conversions of scripts/gguf_to_asmbin.py (the reference of the engine's GGUF
loader) against other implementations. No engine is run; gguf_test.py compares the engine with the script.

  gguf_quant_test.py [--seed N]

Random blocks of every matrix type the loader reads:
  1. the weights the script decodes equal those of the `gguf` Python package (gguf.quants.dequantize):
     bit for bit, or within 2 units in the last place where the package multiplies in another order
     (Q3_K, Q6_K). Without the package this part prints SKIP.
  2. the Q8_0 rows the script makes of a type without a kernel stay within half a quantization step
     of the decoded weights, block by block (plus the rounding of the block's scale to fp16).
  3. float32 weights give the bytes scripts/export_weights.py writes for them.
Needs python3 + numpy.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
import export_weights  # noqa: E402
import gguf_to_asmbin as ga  # noqa: E402

K, ROWS = 512, 24
HALVES = {ga.T_Q2_K: (80, 82), ga.T_Q3_K: (108,), ga.T_Q4_K: (0, 2), ga.T_Q5_K: (0, 2), ga.T_Q6_K: (208,),
          ga.T_Q8_0: (0,)}


def blocks(rng, t):
    """ROWS rows of K weights of type t as the file has them: random codes, plausible fp16 scales."""
    rs = ga.SRC_ROW[t](K)
    if t in HALVES:
        b = rng.integers(0, 256, (ROWS, rs // ga.BLOCK[t][0], ga.BLOCK[t][0]), dtype=np.uint8)
        for p in HALVES[t]:
            d = rng.uniform(1e-4, 1e-2, b.shape[:2] + (1,)).astype("<f2")
            b[:, :, p:p + 2] = d.view(np.uint8).reshape(b.shape[:2] + (2,))
        b[0, 0, HALVES[t][0]:HALVES[t][0] + 2] = 0              # a block whose scale is zero
        return b.reshape(ROWS, rs)
    w = (rng.standard_normal((ROWS, K)) * rng.uniform(1e-3, 3, (ROWS, 1))).astype(np.float32)
    w[1, :64] = 0
    w[2, :32] *= np.float32(1e-12)
    if t == ga.T_BF16:
        return (w.view(np.uint32) >> 16).astype("<u2").view(np.uint8).reshape(ROWS, rs)
    return w.astype({ga.T_F32: "<f4", ga.T_F16: "<f2"}[t]).view(np.uint8).reshape(ROWS, rs)


def decoded(blk, t):
    """The float32 weights of the file's blocks, as the script has them."""
    if t == ga.T_Q8_0:
        return ga.dequant(ga.q8_rows(blk.reshape(ROWS, -1, 34)), 0, K)
    if t in (ga.T_Q6_K, ga.T_Q3_K):
        v, d = (ga.q6k_ints if t == ga.T_Q6_K else ga.q3k_ints)(blk.reshape(ROWS, -1, ga.BLOCK[t][0]))
        return d.astype("<u2").view("<f2").astype(np.float32).repeat(256, axis=1) * v.astype(np.float32)
    return ga.float_rows(blk, t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    fails = 0

    def check(desc, ok):
        nonlocal fails
        print("%s  %s" % ("PASS" if ok else "FAIL", desc))
        fails += not ok

    try:
        from gguf import quants, GGMLQuantizationType
    except ImportError:
        quants = None
        print("SKIP  decoded weights against the gguf package (pip install gguf)")
    for t in sorted(ga.BLOCK):
        name = ga.TYPE_NAMES[t]
        blk = blocks(rng, t)
        w = decoded(blk, t)
        if quants:
            ref = quants.dequantize(blk.reshape(-1), GGMLQuantizationType[name]).reshape(ROWS, K) \
                if t != ga.T_F32 else blk.view("<f4")
            ulp = np.spacing(np.abs(ref).astype(np.float32))
            exact = np.array_equal(w, ref)
            check("%-5s decoded weights equal the gguf package's (%s)" % (name, "bit for bit" if exact else
                  "largest difference %.2g units in the last place" % (np.abs(w - ref) / ulp).max()),
                  exact or (t in (ga.T_Q3_K, ga.T_Q6_K) and bool((np.abs(w - ref) <= 2 * ulp).all())))
        if t in (ga.T_Q8_0, ga.T_Q4_K):
            continue                                # moved, not recomputed (Q4_K to Q8_0: below)
        rows = (ga.ROWS[t](blk.reshape(ROWS, -1, ga.BLOCK[t][0])) if t in ga.ROWS else ga.f32_q8_rows(w))
        got = ga.dequant(rows, 0, K)
        scale = rows[:, K:].copy().view("<f2").astype(np.float32).repeat(32, axis=1)
        amax = np.abs(w).reshape(ROWS, K // 32, 32).max(axis=2).repeat(32, axis=1)
        # half a step; where fp16 rounded the scale down the largest weights are cut at 127 steps; and the
        # integer rule (Q6_K, Q3_K) rounds against the exact scale, so fp16's rounding of it (2^-11) adds
        bound = scale * np.float32(0.5) + np.maximum(amax - scale * np.float32(127), 0) + np.spacing(amax)
        if t in ga.ROWS:
            bound += amax * np.float32(2.0 ** -10)
        zero = scale == 0
        ok = bool((np.abs(got - w)[~zero] <= bound[~zero]).all()) and bool((got[zero] == 0).all()) \
            and bool((amax[zero] < 127 * 6e-8).all())
        check("%-5s Q8_0 rows within half a step of the decoded weights (largest error %.3f steps)"
              % (name, (np.abs(got - w)[~zero] / scale[~zero]).max()), ok)
    blk = blocks(rng, ga.T_Q4_K)
    w = ga.float_rows(blk, ga.T_Q4_K)
    check("Q4_K  float form (Qwen3.5 files) agrees with the engine's Q4_K rows decoded",
          np.allclose(w, ga.dequant(ga.q4k_rows(blk.reshape(ROWS, -1, 144)), 2, K), rtol=1e-5, atol=1e-9))
    w = decoded(blocks(rng, ga.T_F32), ga.T_F32)
    with np.errstate(divide="ignore"):
        want = export_weights.quantize_matrix_q8_0_row_split(w)
    check("F32   Q8_0 rows are the bytes of export_weights.py", ga.f32_q8_rows(w).tobytes() == want)
    print("gguf_quant_test: %d failure(s)" % fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
