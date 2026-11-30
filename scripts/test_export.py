#!/usr/bin/env python3
"""
test_export.py -- scripts/export_weights.py on fabricated checkpoints
(scripts/make_synth_hf.py), no real weights needed:

  1. single model.safetensors: output byte-identical to the exporter before
     sharded-checkpoint support (--old, a copy of that version), v2 and v1
  2. the same tensors in 3 shards with model.safetensors.index.json, in 2
     shards without the index, with a tied lm_head.weight in the last shard,
     and with list-style tokenizer merges: identical to (1)
  3. untied lm_head (tie_word_embeddings false, as in Qwen3-8B+): refused, exit 2
  4. a second shape (dim 160, hidden 608: K not a multiple of 128) single vs
     sharded
  5. optionally (--engines X86 A64 [--run PREFIX]): both engines load the
     exported file and print the same bytes
  6. Qwen3.5 (.asmbin v3): a fabricated hybrid checkpoint, fp16 and fp32
     scales: byte-identical to the upstream exporter that defined the format
     (--old35, optional), single file == shards == with a tied lm_head.weight;
     header fields; untied lm_head and a DeltaNet head dim other than 128
     refused; optionally (--engines35 X86_QWEN35 A64) both engines print the
     same bytes on the exported files

Usage: test_export.py --work DIR --old OLD_EXPORTER.py [--engines BIN_X86 BIN_A64 --run "qemu-aarch64"]
                      [--old35 UPSTREAM_V3_EXPORTER.py] [--engines35 BIN_X86_QWEN35 BIN_A64]
"""

import argparse
import filecmp
import os
import shlex
import shutil
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXPORT = os.path.join(HERE, "export_weights.py")
MAKE = os.path.join(HERE, "make_synth_hf.py")

fails = []


def run(cmd, **kw):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kw)


def make(d, *args):
    if os.path.exists(d):
        shutil.rmtree(d)
    r = run([sys.executable, MAKE, "--out", d, *args])
    if r.returncode:
        sys.exit(f"make_synth_hf failed: {r.stderr.decode()}")


def export(exporter, d, out, scale="fp16"):
    r = run([sys.executable, exporter, "--model-dir", d, "--out", out, "--scale-dtype", scale])
    return r


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}{(': ' + detail) if detail and not ok else ''}")
    if not ok:
        fails.append(name)


def same(a, b):
    return os.path.exists(a) and os.path.exists(b) and filecmp.cmp(a, b, shallow=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--old", required=True, help="exporter before sharded support (git show <rev>:scripts/export_weights.py)")
    ap.add_argument("--engines", nargs=2, metavar=("X86", "A64"))
    ap.add_argument("--run", default="", help="prefix for the A64 binary (e.g. qemu-aarch64)")
    ap.add_argument("--old35", help="upstream exporter that introduced .asmbin v3 (git show <rev>:scripts/export_weights.py)")
    ap.add_argument("--engines35", nargs=2, metavar=("X86_QWEN35", "A64"))
    a = ap.parse_args()
    w = a.work
    os.makedirs(w, exist_ok=True)

    single = os.path.join(w, "tiny-single")
    make(single, "--shape", "tiny")
    outs = {}
    for scale in ("fp16", "fp32"):
        old = os.path.join(w, f"old-{scale}.asmbin")
        new = os.path.join(w, f"new-{scale}.asmbin")
        r1, r2 = export(a.old, single, old, scale), export(EXPORT, single, new, scale)
        check(f"single-file {scale}: both exporters succeed", r1.returncode == 0 and r2.returncode == 0,
              (r1.stderr + r2.stderr).decode()[-400:])
        check(f"single-file {scale}: byte-identical to the previous exporter", same(old, new))
        outs[scale] = new

    variants = [
        ("3 shards + index", ["--shards", "3"]),
        ("2 shards, no index", ["--shards", "2", "--no-index"]),
        ("4 shards + tied lm_head.weight", ["--shards", "4", "--lm-head"]),
        ("1 file + tied lm_head.weight", ["--lm-head"]),
        ("list-style merges, 3 shards", ["--shards", "3", "--merges", "list"]),
    ]
    for label, args in variants:
        d = os.path.join(w, "tiny-v")
        make(d, "--shape", "tiny", *args)
        for scale in ("fp16", "fp32"):
            o = os.path.join(w, f"v-{scale}.asmbin")
            r = export(EXPORT, d, o, scale)
            check(f"{label} {scale}: identical to single-file", r.returncode == 0 and same(o, outs[scale]),
                  r.stderr.decode()[-400:])
            if "lm_head" in label and scale == "fp16" and "1 file" in label:
                o2 = os.path.join(w, "v-old.asmbin")
                r = export(a.old, d, o2, scale)
                check(f"{label}: previous exporter gives the same bytes", r.returncode == 0 and same(o2, o))

    d = os.path.join(w, "tiny-untied")
    make(d, "--shape", "tiny", "--untied", "--shards", "2")
    o = os.path.join(w, "untied.asmbin")
    if os.path.exists(o):
        os.remove(o)
    r = export(EXPORT, d, o)
    msg = r.stderr.decode()
    check("untied lm_head refused (exit 2, message, no output)",
          r.returncode == 2 and "tie_word_embeddings is false" in msg and not os.path.exists(o), msg[-300:])

    s4a, s4b = os.path.join(w, "s4-single"), os.path.join(w, "s4-sharded")
    make(s4a, "--shape", "s4")
    make(s4b, "--shape", "s4", "--shards", "3")
    oa, ob = os.path.join(w, "s4a.asmbin"), os.path.join(w, "s4b.asmbin")
    ra, rb = export(EXPORT, s4a, oa), export(EXPORT, s4b, ob)
    check("shape s4 (K = 160, 608): single == sharded", ra.returncode == 0 and rb.returncode == 0 and same(oa, ob),
          (ra.stderr + rb.stderr).decode()[-400:])
    ro = export(a.old, s4a, os.path.join(w, "s4-old.asmbin"))
    check("shape s4: single == previous exporter", ro.returncode == 0 and same(oa, os.path.join(w, "s4-old.asmbin")))

    if a.engines:
        x86, a64 = a.engines
        run_a64 = shlex.split(a.run) + [a64]
        for model in (outs["fp16"], outs["fp32"], oa):
            for t in ("1", "3"):
                args = ["-m", model, "-p", "Hello there", "-n", "12", "-t", t, "--print-tokens"]
                rx = run([x86] + args)
                ra_ = run(run_a64 + args)
                ok = rx.returncode == 0 and rx.stdout == ra_.stdout and ra_.returncode == 0
                check(f"engines on {os.path.basename(model)} -t {t}: same stdout", ok,
                      f"x86 rc={rx.returncode} a64 rc={ra_.returncode}")

    qwen35(a, w)

    print(f"\n{'ALL PASS' if not fails else str(len(fails)) + ' FAILED'}")
    return 1 if fails else 0


def qwen35(a, w):
    """Part 6: .asmbin v3."""
    single = os.path.join(w, "q35a-single")
    make(single, "--shape", "q35a")
    outs = {}
    for scale in ("fp16", "fp32"):
        new = os.path.join(w, f"q35a-{scale}.asmbin")
        r = export(EXPORT, single, new, scale)
        check(f"qwen35 single-file {scale}: exported", r.returncode == 0, r.stderr.decode()[-400:])
        outs[scale] = new
        if a.old35:
            old = os.path.join(w, f"q35a-up-{scale}.asmbin")
            r = export(a.old35, single, old, scale)
            check(f"qwen35 single-file {scale}: byte-identical to the upstream v3 exporter",
                  r.returncode == 0 and same(old, new), r.stderr.decode()[-400:])
    if not a.old35:
        print("SKIP qwen35: comparison with the upstream v3 exporter (no --old35)")
    if os.path.exists(outs["fp16"]):
        with open(outs["fp16"], "rb") as f:
            h = f.read(256)
        u = lambda o: struct.unpack_from("<I", h, o)[0]
        got = dict(version=u(4), dim=u(8), layers=u(16), rot=u(164), flags2=u(168), mask=struct.unpack_from("<Q", h, 136)[0],
                   lin=(u(144), u(148), u(152), u(156), u(160)), eos=(u(48), u(52)), ids=struct.unpack_from("<10I", h, 176))
        want = dict(version=3, dim=64, layers=4, rot=16, flags2=3, mask=0b0111, lin=(2, 2, 128, 128, 4), eos=(8002, 8000),
                    ids=(8000, 8001, 8002, 8024, 8025, 846, 5455, 198, 271, 8033))
        check("qwen35 header fields (dims, rotary dims, layer mask, DeltaNet shape, token ids, sampling limit)",
              got == want, f"{got} != {want}")
    for label, args in (("3 shards + index", ["--shards", "3"]), ("2 shards, no index", ["--shards", "2", "--no-index"]),
                        ("4 shards + tied lm_head.weight", ["--shards", "4", "--lm-head"]),
                        ("list-style merges", ["--merges", "list"])):
        d = os.path.join(w, "q35a-v")
        make(d, "--shape", "q35a", *args)
        for scale in ("fp16", "fp32"):
            o = os.path.join(w, f"q35v-{scale}.asmbin")
            r = export(EXPORT, d, o, scale)
            check(f"qwen35 {label} {scale}: identical to single-file", r.returncode == 0 and same(o, outs[scale]),
                  r.stderr.decode()[-400:])
    for label, args, text in (("untied lm_head", ["--untied"], "tie_word_embeddings is false"),
                              ("DeltaNet head dim 64", ["--lin-dim", "64"], "Gated DeltaNet")):
        d = os.path.join(w, "q35a-bad")
        make(d, "--shape", "q35a", *args)
        o = os.path.join(w, "q35-bad.asmbin")
        if os.path.exists(o):
            os.remove(o)
        r = export(EXPORT, d, o)
        msg = r.stderr.decode()
        check(f"qwen35 {label} refused (exit 2, message)", r.returncode == 2 and text in msg, msg[-300:])
    ba, bb = os.path.join(w, "q35b-single"), os.path.join(w, "q35b-sharded")
    make(ba, "--shape", "q35b")
    make(bb, "--shape", "q35b", "--shards", "3")
    oa, ob = os.path.join(w, "q35b-a.asmbin"), os.path.join(w, "q35b-b.asmbin")
    ra, rb = export(EXPORT, ba, oa), export(EXPORT, bb, ob)
    check("qwen35 shape q35b (8 layers, 3 DeltaNet heads): single == sharded",
          ra.returncode == 0 and rb.returncode == 0 and same(oa, ob), (ra.stderr + rb.stderr).decode()[-400:])
    if a.old35:
        oc = os.path.join(w, "q35b-up.asmbin")
        r = export(a.old35, ba, oc)
        check("qwen35 shape q35b: identical to the upstream v3 exporter", r.returncode == 0 and same(oa, oc))
    if a.engines35:
        x86, a64 = a.engines35
        run_a64 = shlex.split(a.run) + [a64]
        for model in (outs["fp16"], outs["fp32"], oa):
            for t in ("1", "3"):
                args = ["-m", model, "-p", "Hello there", "-n", "12", "-t", t, "--print-tokens"]
                rx = run([x86] + args)
                ra_ = run(run_a64 + args)
                ok = rx.returncode == 0 and rx.stdout == ra_.stdout and ra_.returncode == 0
                check(f"qwen35 engines on {os.path.basename(model)} -t {t}: same stdout", ok,
                      f"x86 rc={rx.returncode} a64 rc={ra_.returncode} {rx.stderr[-200:]} {ra_.stderr[-200:]}")


if __name__ == "__main__":
    sys.exit(main())
