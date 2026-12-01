#!/usr/bin/env python3
"""gguf_test.py -- the GGUF loader against its reference.

  gguf_test.py --dir build/gguf --bin NAME=BINARY [--bin ...] [--run "qemu-aarch64 -cpu max"]
               [--real MODEL.gguf [--real-asmbin EXPORT.asmbin]]

For every good file in DIR (gen_gguf.py) and every engine binary:
scripts/gguf_to_asmbin.py turns the GGUF into the .asmbin it amounts to, and
the engine must print the same stdout (text, prompt and generated token
ids), the same stderr (timing masked) and write the same logits file for the
GGUF as for that .asmbin, over several prompts, thread counts and, for a
build with kernel selection, every kernel (files of the "conv" list, whose
tensors are converted to Q8_0 at load: one prompt, two kernels). Every bad
file must end the engine with exit status 2 and its one line.

--real: the same comparison on a real file (slow under emulation), with one
kernel per build. --real-asmbin: the project's own export of the same model;
its tokenizer section must be byte-identical with the one built from the
GGUF, and the token ids and text of each run are compared with it and
reported (the weights of the two files differ, so this is no failure).
"""
import argparse
import json
import os
import shlex
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
import e2e  # noqa: E402
import gguf_to_asmbin  # noqa: E402

PROMPTS = ["hello world", "The quick brown fox\n\njumps over the lazy dog.",
           "def f(x):\n    return x  # café ☕"]
KERNELS = [[], ["--kernel", "r1legacy"], ["--kernel", "il16sdot"], ["--kernel", "il8mmla"],
           ["--kernel", "r1legacy", "--q4-kernel", "q4r1"], ["--kernel", "il16sdot", "--q4-kernel", "q4il"]]


def run(runner, binary, model, prompt, n, t, extra, tmp, tag):
    dump = os.path.join(tmp, "logits-" + tag)
    cmd = runner + [binary, "-m", model, "-p", prompt, "-n", str(n), "-t", str(t), "--print-tokens",
                    "--dump-all-logits", dump] + extra
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=3600)
    logits = open(dump, "rb").read() if os.path.exists(dump) else b""
    return p.returncode, p.stdout, e2e.mask_timing(p.stderr)[0], logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir")
    ap.add_argument("--bin", action="append", default=[], help="NAME=BINARY")
    ap.add_argument("--run", default="")
    ap.add_argument("--real")
    ap.add_argument("--real-asmbin")
    ap.add_argument("-n", type=int, default=8)
    a = ap.parse_args()
    runner = shlex.split(a.run)
    bins = [b.split("=", 1) for b in a.bin]
    fails = []

    def check(desc, ok, detail=""):
        print("%s  %s" % ("PASS" if ok else "FAIL", desc))
        if not ok:
            fails.append(desc)
            if detail:
                print("    " + detail[-1500:].replace("\n", "\n    "))

    with tempfile.TemporaryDirectory(prefix="gguf-") as tmp:
        def pair(gguf, prompts, threads, kernels, n):
            ref = os.path.join(tmp, "ref.asmbin")
            gguf_to_asmbin.convert(gguf_to_asmbin.GGUF(gguf), ref)
            for name, binary in bins:
                # kernels this binary and CPU run (a build without selection: none; no i8mm: not il8mmla)
                usable = [k for k in kernels if not k or subprocess.run(
                    runner + [binary, "-m", ref, "-n", "1"] + k, capture_output=True).returncode == 0]
                for k in usable or [[]]:
                    for prompt in prompts:
                        for t in threads:
                            g = run(runner, binary, gguf, prompt, n, t, k, tmp, "g")
                            r = run(runner, binary, ref, prompt, n, t, k, tmp, "r")
                            desc = "%s %s %s -t %d %r" % (os.path.basename(gguf), name, " ".join(k), t, prompt[:24])
                            check(desc + ": same as the .asmbin made from it (%d logits bytes)" % len(g[3]),
                                  g[0] == 0 and g == r and len(g[3]) > 0, (g[2] + r[2]).decode(errors="replace"))
                            yield name, k, prompt, g
            os.unlink(ref)

        if a.dir:
            files = json.load(open(os.path.join(a.dir, "gguf.json")))
            for f in files["good"]:
                for _ in pair(os.path.join(a.dir, f), PROMPTS, (1, 3), KERNELS, a.n):
                    pass
            # types converted at load: the conversion does not depend on the prompt or the thread count, so
            # one prompt, with a kernel that reads the rows as converted and one that repacks them
            for f in files.get("conv", []):
                for _ in pair(os.path.join(a.dir, f), PROMPTS[1:2], (2,), [[], ["--kernel", "il16sdot"]], a.n):
                    pass
            # tensor types that change from layer to layer: no .asmbin to compare with, a numpy forward pass
            for f in files.get("mixed", []):
                for name, binary in bins:
                    p = subprocess.run([sys.executable, os.path.join(HERE, "..", "..", "scripts", "gguf_ref.py"),
                                        "--gguf", os.path.join(a.dir, f), "--bin", binary, "--run", a.run,
                                        "--threads", "2", "--act-quant", "--tol", "5e-3"],
                                       capture_output=True, timeout=3600)
                    check("%s %s: logits agree with the numpy reference on the weights the loader makes" % (f, name),
                          p.returncode == 0, (p.stdout + p.stderr).decode(errors="replace"))
            for f, line in sorted(files["bad"].items()):
                for name, binary in bins:
                    p = subprocess.run(runner + [binary, "-m", os.path.join(a.dir, f), "-p", "hello", "-n", "2"],
                                       stdin=subprocess.DEVNULL, capture_output=True, timeout=600)
                    check("%s %s: exit 2, %r" % (f, name, line),
                          p.returncode == 2 and p.stdout == b"" and p.stderr == line.encode() + b"\n",
                          "rc %d stderr %r" % (p.returncode, p.stderr))
        if a.real:
            exp = a.real_asmbin
            if exp:
                ref = os.path.join(tmp, "tok.asmbin")
                gguf_to_asmbin.convert(gguf_to_asmbin.GGUF(a.real), ref)
                x, y = open(ref, "rb"), open(exp, "rb")
                hx, hy = x.read(128), y.read(128)
                ot, oe = struct.unpack_from("<QQ", hx, 64)
                x.seek(ot)
                y.seek(struct.unpack_from("<Q", hy, 64)[0])
                check("header and tokenizer section built from the GGUF equal the export's (%d bytes)" % (oe - ot),
                      hx == hy and x.read(oe - ot) == y.read(oe - ot))
                x.close()
                y.close()
                os.unlink(ref)
            for name, k, prompt, g in pair(a.real, ["What is the capital of France?", PROMPTS[2]], (2,),
                                           [["--kernel", "il16sdot"]], 12):
                if exp:
                    binary = dict(bins)[name]
                    e = run(runner, binary, exp, prompt, 12, 2, k, tmp, "e")
                    ids = [x[2].split(b"PROMPT_TOKENS:")[1].split(b"\n")[0] for x in (g, e)]   # (on stderr)
                    same_p = ids[0] == ids[1]
                    check("%s %r: prompt token ids equal the export's" % (name, prompt[:24]), same_p)
                    print("INFO  %s %r: generated text and ids %s the export's; logits %s"
                          % (name, prompt[:24], "equal" if g[1:3] == e[1:3] else "differ from",
                             "equal" if g[3] == e[3] else "differ (other quantized weights)"))
    print("gguf_test: %d failure(s)" % len(fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
