#!/usr/bin/env python3
"""
plant_bugs.py -- build tp_stress against deliberately broken copies of
aarch64/threads.s, to check that the stress driver (and its watchdog) catch
each class of thread-pool bug.

  plant_bugs.py --list
  plant_bugs.py --build --src aarch64/threads.s --out build/a64/plant \
      --as "<as + flags>" --ld "<ld + flags>" --objs "<tp_stress.o and kernels>"
      [--only name,name]

Each bug is a list of exact (old, new) text replacements; a replacement that
does not match exactly once is an error (the patch table must track the
source). Every copy is assembled with A64_TP_DEBUG=1 plus the bug's extra
defsyms. "pure ordering" bugs only remove a barrier or weaken an acquire /
release: under qemu on an x86 host they cannot fail (the host gives TSO and
turns every LSE atomic into a full barrier); on real ARM they may.
"""
import argparse
import os
import shlex
import subprocess
import sys

SLEEP_W = """        ldaddal w9, w10, [x26]
        dmb     ish
        ldar    w0, [x20]"""

BUGS = {
    # --- pure ordering (expected to pass under qemu) ---
    "b1a_no_dmb_worker_sleep": dict(kind="ordering", desc="no dmb between waiters++ and gen re-read",
        patches=[(SLEEP_W, SLEEP_W.replace("        dmb     ish\n", ""))]),
    "b1b_no_dmb_main_publish": dict(kind="ordering", desc="no dmb between gen publish and the waiters read",
        patches=[("        dmb     ish                             // Dekker side B (worker sleep)\n", "")]),
    "b6_no_dmb_join_completer": dict(kind="ordering", desc="no dmb before the completer reads JOIN_WAIT",
        patches=[(".Lw_signal_join:\n        dmb     ish\n", ".Lw_signal_join:\n")]),
    "b7_no_dmb_join_main": dict(kind="ordering", desc="no dmb between JOIN_WAIT=1 and the completion re-read",
        patches=[("        swpal   w12, w12, [x15]\n        dmb     ish\n", "        swpal   w12, w12, [x15]\n", 2)]),
    "b14_publish_plain_store": dict(kind="ordering", desc="claim word published with str instead of stlr",
        patches=[("        stlr    x12, [x11]                      // CLAIM_WORD (offset 0)",
                  "        str     x12, [x11]                      // BUG: plain store")]),
    "b15_fields_before_casal": dict(kind="ordering+logic",
        desc="job fields read before the claiming casal (may see the next job's fields)",
        patches=[("""        mov     x22, #A64_ATTN_CHUNK
        tbnz    x10, #CW_TYPE_BIT, 3f""", """        ldr     x6, [x19, #CTL_W]               // BUG: fields before the casal
        ldr     x7, [x19, #CTL_OUT]
        mov     x22, #A64_ATTN_CHUNK
        tbnz    x10, #CW_TYPE_BIT, 3f"""),
                 ("""        ldr     x0, [x19, #CTL_W]               // job fields: AFTER the casal
        ldr     x1, [x19, #CTL_X]
        ldr     x2, [x19, #CTL_OUT]""", """        mov     x0, x6
        ldr     x1, [x19, #CTL_X]
        mov     x2, x7""")]),
    # --- the bug found on Apple M5 hardware (fix 1), reintroduced ---
    "b13_claim_trusts_ctl_M": dict(kind="ordering+logic",
        desc="claimant takes M (and so the chunk) from tp_ctl instead of the claim word, "
             "and the word is published with a plain store (pre-fix protocol)",
        patches=[("        ldr     x26, [x19, #CTL_N]              // constant while the pool runs\n",
                  "        ldr     x26, [x19, #CTL_N]              // constant while the pool runs\n"
                  "        ldr     x21, [x19, #CTL_M]              // BUG: M from tp_ctl (plain load)\n"),
                 ("        ubfx    x21, x10, #CW_M_SHIFT, #24      // M of this job\n", ""),
                 ("        stlr    x12, [x11]                      // CLAIM_WORD (offset 0)",
                  "        str     x12, [x11]                      // BUG: plain store")]),
    "b13w_claim_trusts_ctl_M_widened": dict(kind="ordering+logic (window widened for qemu)",
        desc="b13 plus a delay between main's job-field stores and the claim-word store, "
             "so a late worker sees the new M with the old claim word even on a TSO host",
        patches="b13+delay"),
    "b13w_fixed_widened": dict(kind="control (must pass)",
        desc="the FIXED protocol with the same widening delay: shows the delay alone does not fail",
        patches="delay"),
    # --- logic bugs (must be caught under qemu) ---
    "b2_main_skips_join": dict(kind="logic", desc="main does not wait for the other claimants",
        patches=[("        mov     x0, x22\n        bl      tp_wait_rows                    // every claimed chunk completed\n",
                  "        // BUG: no join\n")]),
    "b3b_chunk_run_twice": dict(kind="logic", desc="a chunk is recomputed after it was reported done",
        patches=[("""        ldaddal x10, x11, [x9]                  // release: this chunk is written
        add     x11, x11, x10
        cmp     x11, x21
        b.ne    1b""", """        ldaddal x10, x11, [x9]                  // release: this chunk is written
        ldr     x0, [x19, #CTL_W]               // BUG: run the chunk again
        ldr     x1, [x19, #CTL_X]
        ldr     x2, [x19, #CTL_OUT]
        ldr     x3, [x19, #CTL_K]
        mov     x4, x23
        mov     x5, x24
        cbz     x3, 51f
        bl      matmul_q8_0_range
        b       52f
51:     mov     x3, x23
        mov     x4, x24
        bl      gqa_attn_range
52:     b       1b""")]),
    "b4_lost_completion_job50": dict(kind="logic", desc="completion of generation 50 is never counted",
        patches=[("        ldaddal x10, x11, [x9]                  // release: this chunk is written",
                  "        cmp     w20, #50                        // BUG\n        b.eq    1b\n"
                  "        ldaddal x10, x11, [x9]")]),
    "b5_no_join_wake": dict(kind="logic", desc="completer bumps JOIN_WORD but never calls FUTEX_WAKE",
        patches=[("""        mov     x0, x11
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     w2, #1                          // only the main thread waits here
        mov     x3, #0
        mov     x4, #0
        mov     x5, #0
        mov     x8, #SYS_futex
        svc     #0
1:      ret""", """1:      ret                                     // BUG: no FUTEX_WAKE""")]),
    "b8_join_no_recheck": dict(kind="logic", desc="main sleeps in the join without re-checking completion",
        patches=[("""        dmb     ish
        ldar    x12, [x11]
        cmp     x12, x6
        b.eq    5f
        mov     x0, x16""", """        dmb     ish                             // BUG: no re-check
        mov     x0, x16""")]),
    "b9_claim_no_tag_check": dict(kind="logic", desc="claim word tag not checked",
        patches=[("""        lsr     x11, x10, #CW_TAG_SHIFT
        cmp     w11, w20
        b.ne    9f                              // another job: ours is over
""", "")]),
    "b10_count_before_compute": dict(kind="logic", desc="rows reported done before they are computed",
        patches=[("        mov     x23, x12                        // lo\n",
                  """        mov     x23, x12                        // lo
        add     x24, x12, x22                   // BUG: count first
        cmp     x24, x21
        csel    x24, x21, x24, hi
        ADDR    x9, tp_claim
        add     x9, x9, #CLAIM_DONE
        sub     x10, x24, x23
        ldaddal x10, x11, [x9]
"""),
                 ("""        ldaddal x10, x11, [x9]                  // release: this chunk is written
        add     x11, x11, x10""", """        mov     x10, #0
        ldaddal x10, x11, [x9]
        add     x11, x11, x10""")]),
    "b12_ack_latched_gen": dict(kind="logic", desc="shutdown ack uses the generation just read, not G_s",
        patches=[("        mov     w0, w9\n        DBG_ST  x19, ST_EXITED, x16, x17\n",
                  "        DBG_ST  x19, ST_EXITED, x16, x17        // BUG: ack with w0\n")]),
    # --- static partition mode ---
    "b2s_static_skip_join_tid1": dict(kind="logic", desc="static mode: main never waits for tid 1",
        defs=["A64_STATIC_PARTITION=1"],
        patches=[("""        ADDR    x9, tp_done_arr
        mov     x10, #1
1:
        cmp     x10, x7""", """        ADDR    x9, tp_done_arr
        mov     x10, #2                         // BUG
1:
        cmp     x10, x7""")]),
}


DELAY = ("        ADDR    x11, tp_claim\n        str     xzr, [x11, #CLAIM_DONE]\n",
         "        ADDR    x11, tp_claim\n        str     xzr, [x11, #CLAIM_DONE]\n"
         "        mov     x13, #3000                      // WIDEN: delay before the claim word\n"
         "91:     subs    x13, x13, #1\n        b.ne    91b\n")


def patch_list(bug):
    p = bug["patches"]
    if p == "b13+delay":
        return BUGS["b13_claim_trusts_ctl_M"]["patches"] + [DELAY]
    if p == "delay":
        return [DELAY]
    return p


def patched(src, bug):
    s = src
    for p in patch_list(bug):
        old, new = p[0], p[1]
        cnt = p[2] if len(p) > 2 else 1
        n = s.count(old)
        if n != cnt:
            raise SystemExit(f"patch does not apply ({n} matches, want {cnt}):\n{old}")
        s = s.replace(old, new)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--src", default="aarch64/threads.s")
    ap.add_argument("--out", default="build/a64/plant")
    ap.add_argument("--as", dest="asm", default="aarch64-linux-gnu-as -march=armv8.2-a+dotprod+lse -Iaarch64")
    ap.add_argument("--ld", default="aarch64-linux-gnu-ld -static -z noexecstack")
    ap.add_argument("--objs", default="")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    if a.list or not a.build:
        for k, v in BUGS.items():
            print(f"{k:28s} [{v['kind']}] {v['desc']}")
        return
    src = open(a.src).read()
    names = [n for n in a.only.split(",") if n] or list(BUGS)
    for n in names:
        bug = BUGS[n]
        d = os.path.join(a.out, n)
        os.makedirs(d, exist_ok=True)
        sp = os.path.join(d, "threads.s")
        s = patched(src, bug)
        if not os.path.exists(sp) or open(sp).read() != s:
            open(sp, "w").write(s)
        obj = os.path.join(d, "threads.o")
        defs = ["A64_TP_DEBUG=1"] + bug.get("defs", [])
        cmd = shlex.split(a.asm) + sum([["--defsym", x] for x in defs], []) + [sp, "-o", obj]
        subprocess.run(cmd, check=True)
        objs = shlex.split(a.objs)
        cmd = shlex.split(a.ld) + [objs[0], obj] + objs[1:] + ["-o", os.path.join(d, "tp_stress")]
        subprocess.run(cmd, check=True)
        print(f"plant: {d}/tp_stress  [{bug['kind']}] {bug['desc']}", file=sys.stderr)


if __name__ == "__main__":
    main()
