#!/usr/bin/env python3
"""plant_matmul_bugs.py -- mutation check of the fast-mode tests (make test-fast-bugs-a64).

Each mutant is aarch64/matmul.s with one planted bug in one fast variant
(textual patch; the patch must apply exactly once, otherwise the harness
fails so the list is kept in step with the source). For every mutant the
kernel driver kt_a64 is linked against it and fast_kernels.py must FAIL; for
mutants marked e2e the full asm-llm is linked too and fast_e2e.py must FAIL on
a subset of the end-to-end matrix. Exit 0 only if every planted bug is caught
where it is expected to be caught.
"""

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# name, variant, old text, new text, expected to be caught end to end, what
MUTANTS = [
    ("multirow-wrong-accumulator", 15,
     "        fmla    v\\a1\\().4s, v7.4s, v9.s[\\lane]\n",
     "        fmla    v\\a0\\().4s, v7.4s, v9.s[\\lane]\n", True,
     "2-row pass: row 1's products go into row 0's accumulator"),
    ("multirow-tail-dropped", 16,
     "        cbz     x26, 51f\n50:\n        SCALE1  \\fp16, 15, 14, \\sr, x25\n"
     "        ldp     q0, q1, [x0], #32\n        ldp     q2, q3, [\\wr], #32\n"
     "        movi    v4.4s, #0\n        sdot    v4.4s, v0.16b, v2.16b\n"
     "        sdot    v4.4s, v1.16b, v3.16b\n        scvtf   v4.4s, v4.4s\n",
     "        b       51f\n50:\n        SCALE1  \\fp16, 15, 14, \\sr, x25\n"
     "        ldp     q0, q1, [x0], #32\n        ldp     q2, q3, [\\wr], #32\n"
     "        movi    v4.4s, #0\n        sdot    v4.4s, v0.16b, v2.16b\n"
     "        sdot    v4.4s, v1.16b, v3.16b\n        scvtf   v4.4s, v4.4s\n", True,
     "4-row pass: tail blocks (K % 128) never accumulated"),
    ("v2-scales-read-as-v1", 2,
     "        ldr     d24, [x15, x4]\n        fcvtl   v24.4s, v24.4h\n",
     "        ldr     q24, [x15, x4]\n", True,
     "single row, fp16 layout: block scales loaded as fp32"),
    ("grouping-dependent-rounding", 15,
     "        RED2    \\a0, \\a1, \\a2, \\a3\n        FSTORE  \\a0\n",
     "        RED2    \\a0, \\a2, \\a1, \\a3\n        FSTORE  \\a0\n", False,
     "2-row pass reduces (a0+a2)+(a1+a3): within the error bound, but not "
     "byte-identical with the single-row path"),
    ("multirow-xs-not-rewound", 19,
     "        SCALE4  \\fp16, 26, 24, \\sr, x25         // x25 = copy of the xs ptr\n"
     "        sub     x25, x25, #16\n",
     "        SCALE4  \\fp16, 26, 24, \\sr, x25         // x25 = copy of the xs ptr\n", True,
     "4-row addp pass: rows 1-3 use the activation scales of later blocks"),
    ("v1-hi-into-lo", 1,
     "        fmla    v\\hi\\().4s, v7.4s, v\\s\\().s[\\lane]\n",
     "        fmla    v\\lo\\().4s, v7.4s, v\\s\\().s[\\lane]\n", False,
     "x86-order variant: high half accumulated into the low accumulator "
     "(same sum, different rounding; e2e only bounds logits, V1 identity is a kernel check)"),
]


def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"{cmd}\n{p.stdout}{p.stderr}")


def main():
    ap = argparse.ArgumentParser()
    for k in ("src", "out", "as", "ld", "objcopy", "kt-objs", "llm-objs", "llm-ldflags", "exact-kt",
              "exact", "golden", "golden-e2e"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--a64-run", default="")
    ap.add_argument("--timeout", default="600")
    ap.add_argument("--e2e-filter", default=r"dump-logits$|greedy-default-prompt|usage-h$")
    a = ap.parse_args()
    src = open(a.src).read()
    shutil.rmtree(a.out, ignore_errors=True)
    rows, missed = [], 0
    for name, v, old, new, e2e_expected, what in MUTANTS:
        d = os.path.join(a.out, name)
        os.makedirs(d)
        n = src.count(old)
        if n != 1:
            print(f"ERROR {name}: patch matches {n} times (update plant_bugs.py)")
            return 1
        ms = os.path.join(d, "matmul.s")
        open(ms, "w").write(src.replace(old, new))
        inc = os.path.dirname(os.path.abspath(a.src))
        sh(f"{getattr(a, 'as')} -I{inc} --defsym A64_EXACT=0 --defsym Q8_VARIANT={v} {ms} -o {d}/matmul.o")
        sh(f"{a.objcopy} {d}/matmul.o {d}/matmul_t.o")
        sh(f"{a.ld} -static -z noexecstack {a.kt_objs} {d}/matmul_t.o -o {d}/kt_a64-v{v}")
        p = subprocess.run([sys.executable, os.path.join(HERE, "fast_kernels.py"), "--exact-kt", a.exact_kt,
                            "--var-dir", d, "--variants", str(v), "--a64-run", a.a64_run,
                            "--golden", a.golden], capture_output=True, text=True)
        parts = sorted(set(re.findall(r"^FAIL  ([AB]) ", p.stdout, re.M)))
        k_caught = p.returncode != 0
        e_res = "-"
        if e2e_expected:
            sh(f"{a.ld} {a.llm_ldflags} {a.llm_objs} {d}/matmul.o -o {d}/asm-llm")
            q = subprocess.run([sys.executable, os.path.join(HERE, "fast_e2e.py"), "--fast", f"{d}/asm-llm",
                                "--exact", a.exact, "--run", a.a64_run, "--golden", a.golden_e2e,
                                "--filter", a.e2e_filter, "--timeout", a.timeout],
                               capture_output=True, text=True)
            e_res = "caught" if q.returncode != 0 else "MISSED"
            if q.returncode == 0:
                missed += 1
        if not k_caught:
            missed += 1
        rows.append((name, v, "caught (" + "+".join(f"part {x}" for x in parts) + ")" if k_caught else "MISSED",
                     e_res, what))
    print(f"{'mutant':30s} {'var':>3s}  {'kernel tests':24s} {'e2e':7s} bug")
    for name, v, k, e, what in rows:
        print(f"{name:30s} v{v:<3d} {k:24s} {e:7s} {what}")
    print("ALL PLANTED BUGS CAUGHT" if missed == 0 else f"{missed} PLANTED BUG CHECK(S) MISSED")
    return 0 if missed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
