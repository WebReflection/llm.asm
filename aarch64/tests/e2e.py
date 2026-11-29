#!/usr/bin/env python3
"""
e2e.py -- end-to-end byte comparison of the x86 and AArch64 asm-llm binaries.

Same philosophy as the kernel goldens (gen_golden.py / cmp_golden.py):

  record   (x86 host): run the reference binary over the invocation matrix
           and store argv, stdin, stdout, stderr, exit code and any
           --dump-logits file under GOLDEN/ (default build/golden-e2e/).
           The synthetic models live in GOLDEN/models/ (gen_synth_model.py).
  compare  (any host, python3 stdlib only): run the A64 binary over the
           matrix stored in GOLDEN/MANIFEST.json and compare bytes.
  list     print the case names in GOLDEN/MANIFEST.json.

Every invocation runs with cwd = GOLDEN/models, so model paths in argv are
relative and identical on both machines. The token @DUMP@ in argv is replaced
by a fresh path in a private temporary directory; the file it names (if the
binary wrote it) is part of the comparison.

Comparison rules (the ONLY transformations applied; see DESIGN.md):

  1. Timing mask (stderr only, applied identically to both recordings):
     in each per-turn statistics line
        "[asm-llm] prefill: <N> tok in <MS> ms (<TPS> tok/s)\\n"
        "[asm-llm] decode : <N> tok in <MS> ms (<TPS> tok/s, threads=<T>"
     the two wall-clock derived numbers <MS> and <TPS> (each [0-9]+.[0-9][0-9],
     printed by write_f64_2dp) are replaced by "#". Token counts <N>, the
     thread count <T> and every other byte are compared unmasked.
  2. Intentional banner difference: the x86 usage banner line
        "asm-llm (pure x86-64 AVX2/FMA Qwen3-0.6B Q8_0, zero libc)\\n"
     is expected to appear as
        "asm-llm (pure AArch64 NEON Qwen3-0.6B Q8_0, zero libc)\\n"
     in A64 stderr (the golden side is rewritten before comparing).

Nothing else is masked, normalised or skipped.
"""

import argparse
import base64
import concurrent.futures as cf
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

MANIFEST = "MANIFEST.json"
FORMAT = 1

X86_BANNER = b"asm-llm (pure x86-64 AVX2/FMA Qwen3-0.6B Q8_0, zero libc)\n"
A64_BANNER = b"asm-llm (pure AArch64 NEON Qwen3-0.6B Q8_0, zero libc)\n"

_NUM = rb"[0-9]+\.[0-9][0-9]"
TIMING_RES = [
    re.compile(rb"(\[asm-llm\] prefill: [0-9]+ tok in )" + _NUM + rb"( ms \()" + _NUM + rb"( tok/s\)\n)"),
    re.compile(rb"(\[asm-llm\] decode : [0-9]+ tok in )" + _NUM + rb"( ms \()" + _NUM + rb"( tok/s, threads=[0-9]+)"),
]


def mask_timing(stderr):
    """Return (masked_bytes, number_of_lines_masked)."""
    n = 0
    for rx in TIMING_RES:
        stderr, k = rx.subn(rb"\1#\2#\3", stderr)
        n += k
    return stderr, n


# ----------------------------------------------------------------------------
# Invocation matrix
# ----------------------------------------------------------------------------
MODELS = [f"synth-{s}-v{v}.asmbin" for s in ("s1", "s2", "s3") for v in (1, 2)]

LONG_EN = ("The quick brown fox jumps over the lazy dog while the assistant explains how attention "
           "mixes information between tokens. ")
UTF8_MIX = "Café naïve résumé Straße — 日本語のテキスト 中文测试 Привет, мир! Γειά σου 😀🚀 ∑∞→ é ​"


def build_matrix():
    cases = []

    def add(name, args, stdin=None, timeout_scale=1):
        assert all(c["name"] != name for c in cases), name
        cases.append(dict(name=name, args=args, stdin=stdin, timeout_scale=timeout_scale))

    # --- per-model core coverage (3 shapes x v1/v2) ---
    for m in MODELS:
        tag = m[len("synth-"):-len(".asmbin")]
        add(f"{tag}-greedy-default-prompt", ["-m", m, "-n", "40", "-t", "1", "--print-tokens"])
        add(f"{tag}-sample-t0.8-p0.9-seed7", ["-m", m, "-p", "Write a short poem about the sea.", "-n", "40",
                                              "-t", "2", "--temp", "0.8", "--topp", "0.9", "--seed", "7",
                                              "--print-tokens"])
        add(f"{tag}-dump-logits", ["-m", m, "-p", "The capital of France is", "-n", "6", "-t", "2",
                                   "--dump-logits", "@DUMP@"])
        add(f"{tag}-dump-logits-long", ["-m", m, "-p", LONG_EN * 3, "-n", "2", "-t", "1",
                                        "--dump-logits", "@DUMP@", "--print-tokens"])
        add(f"{tag}-think", ["-m", m, "--think", "-p", "Explain how a transformer works.", "-n", "24",
                             "-t", "1", "--print-tokens"])
        add(f"{tag}-utf8-prompt", ["-m", m, "-p", UTF8_MIX, "-n", "24", "-t", "2", "--print-tokens"])
        add(f"{tag}-chat-3turns-clear", ["-m", m, "--chat", "-n", "16", "-t", "1"],
            stdin="Hello there\nWhat is 2+2?\n/clear\nCafé ünïcode 日本語 😀\n")

    s1, s1b, s2, s2b, s3, s3b = MODELS

    # --- prompts ---
    add("s1v2-empty-prompt-template", ["-m", s1b, "-p", "", "-n", "12", "-t", "1", "--print-tokens"])
    add("s1v2-empty-prompt-raw-error", ["-m", s1b, "-p", "", "--raw", "-n", "12", "-t", "1"])
    add("s1v1-raw-prompt", ["-m", s1, "--raw", "-p", "user assistant the and of", "-n", "24", "-t", "1",
                            "--print-tokens"])
    add("s2v2-raw-think", ["-m", s2b, "--raw", "--think", "-p", "Hello! How are you today?", "-n", "24",
                           "-t", "2", "--print-tokens"])
    add("s3v1-long-prompt-2k", ["-m", s3, "-p", LONG_EN * 18, "-n", "16", "-t", "2", "--print-tokens"],
        timeout_scale=2)
    add("s3v2-long-utf8-prompt", ["-m", s3b, "-p", UTF8_MIX * 12, "-n", "16", "-t", "1", "--print-tokens"],
        timeout_scale=2)
    add("s1v1-prompt-exceeds-ctx", ["-m", s1, "-c", "40", "-p", LONG_EN * 4, "-n", "16", "-t", "1",
                                    "--print-tokens"])
    add("s1v2-prompt-equals-ctx", ["-m", s1b, "-c", "20", "--raw", "-p", LONG_EN, "-n", "16", "-t", "1",
                                   "--print-tokens"])
    add("s2v1-prompt-over-8192-bytes-chat", ["-m", s2, "-c", "96", "-p", LONG_EN * 90, "-n", "8", "-t", "1",
                                             "--print-tokens"], timeout_scale=3)
    add("s3v2-prompt-over-8192-bytes-raw", ["-m", s3b, "-c", "128", "--raw", "-p", "ab" * 6000, "-n", "8",
                                            "-t", "1", "--print-tokens"], timeout_scale=3)
    add("s1v1-invalid-utf8-prompt", ["-m", s1, "-p", "bad \udcff\udcfe bytes \udcc3(", "-n", "12", "-t", "1",
                                     "--print-tokens"])
    add("s2v2-newlines-tabs-prompt", ["-m", s2b, "-p", "line one\n\nline two\tTabbed\r\n  end", "-n", "16",
                                      "-t", "1", "--print-tokens"])

    # --- --tokens ---
    add("s1v2-tokens-csv", ["-m", s1b, "--tokens", "151644,872,198,9707,0,1,2,151645,198", "-n", "20",
                            "-t", "1", "--print-tokens"])
    add("s2v1-tokens-messy-separators", ["-m", s2, "--tokens", "17, 42,,7x9;100,", "-n", "12", "-t", "2",
                                         "--print-tokens"])
    add("s1v1-tokens-empty-error", ["-m", s1, "--tokens", "", "-n", "8", "-t", "1"])
    add("s3v1-tokens-nondigit-start", ["-m", s3, "--tokens", "abc", "-n", "8", "-t", "1", "--print-tokens"])
    add("s3v2-tokens-special-empty-ids", ["-m", s3b, "--tokens", "151669,151700,151935,151667,151668",
                                          "-n", "12", "-t", "1", "--print-tokens"])
    add("s1v2-tokens-past-vocab", ["-m", s1b, "--tokens", "9,151936,151937", "-n", "8", "-t", "1",
                                   "--print-tokens"])
    add("s2v2-tokens-overflow-wrap", ["-m", s2b, "--tokens", "4294967297,18446744073709551616", "-n", "8",
                                      "-t", "1", "--print-tokens"])
    add("s3v1-tokens-over-ctx", ["-m", s3, "-c", "16", "--tokens", ",".join(str(i * 37 % 900) for i in range(40)),
                                 "-n", "8", "-t", "1", "--print-tokens"])
    add("s3v2-tokens-over-8192", ["-m", s3b, "-c", "32", "--tokens", ",".join(["5"] * 9000), "-n", "4",
                                  "-t", "1", "--print-tokens"])

    # --- generation length / ctx ---
    add("s1v1-n0", ["-m", s1, "-n", "0", "-t", "1", "--print-tokens"])
    add("s1v2-n1", ["-m", s1b, "-n", "1", "-t", "1", "--print-tokens"])
    add("s2v1-n2", ["-m", s2, "-n", "2", "-t", "1", "--print-tokens"])
    add("s1v1-n-huge-stops-at-ctx", ["-m", s1, "-c", "96", "-n", "100000", "-t", "2", "--print-tokens"])
    add("s3v2-n-200", ["-m", s3b, "-p", "Tell me a long story.", "-n", "200", "-t", "2", "--print-tokens"],
        timeout_scale=2)
    add("s1v2-n-nonnumeric", ["-m", s1b, "-n", "abc", "-t", "1", "--print-tokens"])
    add("s2v2-c0-uses-header", ["-m", s2b, "-c", "0", "-n", "8", "-t", "1"])
    add("s2v1-c-above-header", ["-m", s2, "-c", "999999", "-n", "8", "-t", "1"])
    add("s1v1-c-1", ["-m", s1, "-c", "1", "-n", "8", "-t", "1", "--print-tokens"])

    # --- sampling ---
    add("s1v1-temp0-explicit", ["-m", s1, "--temp", "0.0", "-n", "16", "-t", "1", "--print-tokens"])
    add("s1v2-temp-negative-greedy", ["-m", s1b, "--temp", "-0.5", "-n", "16", "-t", "1", "--print-tokens"])
    add("s2v1-temp1.5-topp1-fullcdf", ["-m", s2, "--temp", "1.5", "--topp", "1.0", "--seed", "123", "-n", "32",
                                       "-t", "2", "--print-tokens"])
    add("s3v1-topp0.5", ["-m", s3, "--temp", "0.7", "--topp", "0.5", "--seed", "99", "-n", "32", "-t", "1",
                         "--print-tokens"])
    add("s3v2-topp0", ["-m", s3b, "--temp", "1.0", "--topp", "0", "-n", "32", "-t", "1", "--print-tokens"])
    add("s1v1-seed0-becomes-1", ["-m", s1, "--temp", "0.9", "--seed", "0", "-n", "24", "-t", "1",
                                 "--print-tokens"])
    add("s1v1-seed1", ["-m", s1, "--temp", "0.9", "--seed", "1", "-n", "24", "-t", "1", "--print-tokens"])
    add("s2v2-seed-max-u64", ["-m", s2b, "--temp", "2.0", "--seed", "18446744073709551615", "-n", "24",
                              "-t", "2", "--print-tokens"])
    add("s1v2-seed-wraps", ["-m", s1b, "--temp", "0.6", "--seed", "99999999999999999999999", "-n", "24",
                            "-t", "1", "--print-tokens"])
    add("s3v1-temp-tiny", ["-m", s3, "--temp", "0.0001", "-n", "24", "-t", "1", "--print-tokens"])
    add("s3v2-temp-huge", ["-m", s3b, "--temp", "1000000", "--topp", "0.99", "-n", "24", "-t", "1",
                           "--print-tokens"])
    add("s1v1-temp-garbage", ["-m", s1, "--temp", "abc", "--topp", "x", "-n", "16", "-t", "1",
                              "--print-tokens"])
    add("s2v1-temp-many-digits", ["-m", s2, "--temp", "0.333333333333333333333", "--topp", "0.9500000001",
                                  "-n", "16", "-t", "1", "--print-tokens"])

    # --- threads (x86 partitioning vs A64 single-thread stub) ---
    for t in ("0", "3", "7", "64", "1000"):
        add(f"s2v2-threads-{t}", ["-m", s2b, "-p", "Hi", "-n", "6", "-t", t, "--print-tokens"],
            timeout_scale=2)
    add("s1v1-threads-default", ["-m", s1, "-p", "Hi", "-n", "4", "--print-tokens"], timeout_scale=2)
    add("s3v1-threads-5-sample", ["-m", s3, "-p", "Hi", "-n", "6", "-t", "5", "--temp", "0.8",
                                  "--print-tokens"], timeout_scale=2)
    add("s1v2-threads-garbage", ["-m", s1b, "-n", "6", "-t", "x", "--print-tokens"])

    # --- CLI / error paths ---
    add("usage-no-args", [])
    add("usage-h", ["-h"])
    add("usage-help-after-model", ["-m", s1, "--help"])
    add("usage-no-model", ["-p", "hi", "-n", "4"])
    for flag in ("-m", "-p", "-n", "-t", "-c", "--tokens", "--temp", "--topp", "--seed", "--dump-logits"):
        pre = [] if flag == "-m" else ["-m", s1]
        add(f"usage-missing-value{flag}", pre + [flag])
    add("unknown-flag-ignored", ["-m", s1, "--bogus", "-x", "-n", "6", "-t", "1"])
    add("flag-is-case-sensitive", ["-m", s1, "-N", "3", "-n", "6", "-t", "1"])
    add("repeated-flags-last-wins", ["-m", s2, "-m", s1b, "-n", "3", "-n", "6", "-p", "a", "-p", "b",
                                     "-t", "1", "--print-tokens"])
    add("err-missing-file", ["-m", "does-not-exist.asmbin"])
    add("err-empty-file", ["-m", "empty.asmbin"])
    add("err-bad-magic", ["-m", "bad_magic.asmbin"])
    add("err-bad-version", ["-m", "bad_version.asmbin"])
    add("err-directory", ["-m", "a_directory.asmbin"])
    add("dump-logits-unwritable-path", ["-m", s1, "-n", "4", "-t", "1", "--dump-logits",
                                        "/nonexistent-e2e-dir/logits.bin"])
    add("s3v1-dump-logits-tokens", ["-m", s3, "--tokens", "1,2,3", "-n", "2", "-t", "1",
                                    "--dump-logits", "@DUMP@", "--print-tokens"])

    # --- --chat REPL ---
    add("chat-eof-immediately", ["-m", s1, "--chat", "-t", "1"], stdin="")
    add("chat-no-stdin-devnull", ["-m", s1, "--chat", "-t", "1"], stdin=None)
    add("chat-all-commands", ["-m", s1b, "--chat", "-n", "8", "-t", "1"],
        stdin="/think\nhi\n/nothink\nhi\n/new\nhey\n/reset\n/clear\nok\n/exit\nnot reached\n")
    add("chat-quit", ["-m", s1, "--chat", "-n", "8", "-t", "1"], stdin="hello\n/quit\nnot reached\n")
    add("chat-exit-bare", ["-m", s1, "--chat", "-n", "8", "-t", "1"], stdin="exit\nnot reached\n")
    add("chat-commands-trimmed", ["-m", s2, "--chat", "-n", "8", "-t", "1"],
        stdin="  /think \t\nhello\n\t/nothink\nhello\n   /quit   \n")
    add("chat-not-commands", ["-m", s2b, "--chat", "-n", "6", "-t", "1"],
        stdin="/QUIT\n/clear now\nquit\n/ quit\nexit!\n")
    add("chat-blank-and-whitespace-lines", ["-m", s3, "--chat", "-n", "6", "-t", "1"],
        stdin="\n\n   \n\t\t\n  hi  \n\n")
    add("chat-crlf", ["-m", s3b, "--chat", "-n", "6", "-t", "1"], stdin="hello\r\nagain\r\n/quit\r\n")
    add("chat-cr-inside-line", ["-m", s1, "--chat", "-n", "6", "-t", "1"], stdin="ab\rcd\r\r\n")
    add("chat-no-trailing-newline", ["-m", s1b, "--chat", "-n", "6", "-t", "1"], stdin="first\nlast line")
    add("chat-line-over-4096", ["-m", s3, "--chat", "-n", "4", "-t", "1"],
        stdin=("xy" * 2600) + "\nshort\n", timeout_scale=3)
    add("chat-with-p-turn1", ["-m", s2, "--chat", "-p", "Turn one from argv", "-n", "10", "-t", "1"],
        stdin="turn two\n")
    add("chat-with-empty-p", ["-m", s1, "--chat", "-p", "", "-n", "6", "-t", "1"], stdin="x\n")
    add("chat-with-empty-p-raw", ["-m", s1, "--chat", "--raw", "-p", "", "-n", "6", "-t", "1"], stdin="x\n")
    add("chat-raw", ["-m", s1b, "--chat", "--raw", "-n", "8", "-t", "1"], stdin="one\ntwo\nthree\n")
    add("chat-think-flag", ["-m", s2b, "--chat", "--think", "-n", "10", "-t", "2"], stdin="why?\n/nothink\nwhy?\n")
    add("chat-context-full-reset", ["-m", s1, "--chat", "-c", "100", "-n", "24", "-t", "1"],
        stdin="first question here\nsecond question here\nthird question\nfourth\n")
    # turn 1 leaves pos 17, turn 2 has 5 tokens: 17 + 5 + 64 = 86 -> reset at -c 86, not at -c 87
    add("chat-ctx-boundary-reset", ["-m", s3, "--chat", "--raw", "-c", "86", "-n", "8", "-t", "1",
                                    "--print-tokens"], stdin="turn one text\nturn two\n")
    add("chat-ctx-boundary-noreset", ["-m", s3, "--chat", "--raw", "-c", "87", "-n", "8", "-t", "1",
                                      "--print-tokens"], stdin="turn one text\nturn two\n")
    add("chat-ctx-tiny-skip-close", ["-m", s3, "--chat", "-c", "16", "-n", "8", "-t", "1"],
        stdin="hello\nagain\n")
    add("chat-ctx-exact-unfed", ["-m", s3b, "--chat", "-c", "40", "-n", "12", "-t", "1", "--raw"],
        stdin="aaaa bbbb cccc\ndddd\neeee\n")
    add("chat-n0", ["-m", s1, "--chat", "-n", "0", "-t", "1"], stdin="hi\nhi again\n")
    add("chat-sampling", ["-m", s3, "--chat", "-n", "12", "-t", "2", "--temp", "0.9", "--seed", "5"],
        stdin="one\ntwo\n/clear\nthree\n")
    add("chat-print-tokens", ["-m", s2, "--chat", "-n", "8", "-t", "1", "--print-tokens"],
        stdin="hi\nthere\n")
    add("chat-eos-heavy-model", ["-m", s2, "--chat", "-n", "40", "-t", "1", "--print-tokens"],
        stdin="Hello\nThe capital of France\nWrite a poem\n日本語\n")
    add("chat-dump-logits-last-turn", ["-m", s1b, "--chat", "-n", "4", "-t", "1", "--dump-logits", "@DUMP@"],
        stdin="a\nb\n")
    add("chat-binary-junk-line", ["-m", s1, "--chat", "-n", "6", "-t", "1"],
        stdin="\udc80\udcffjunk\x00after-nul\x01\x02\x7f\n")
    add("chat-many-turns", ["-m", s3b, "--chat", "-n", "6", "-t", "1"],
        stdin="".join(f"turn {i}\n" for i in range(12)))
    add("chat-threads-3", ["-m", s1b, "--chat", "-n", "4", "-t", "3"], stdin="hi\n/clear\nyo\n",
        timeout_scale=2)
    return cases


# ----------------------------------------------------------------------------
# Running
# ----------------------------------------------------------------------------
def enc_stdin(s):
    return None if s is None else s.encode("utf-8", "surrogateescape")


def run_case(case, binary, runner, models_dir, timeout):
    tmpd = tempfile.mkdtemp(prefix="e2e-")
    try:
        dump = os.path.join(tmpd, "logits.bin")
        argv = [os.fsencode(a) if a != "@DUMP@" else os.fsencode(dump) for a in case["args"]]
        cmd = shlex.split(runner) + [os.path.abspath(binary)] + argv
        stdin = enc_stdin(case["stdin"])
        t0 = time.monotonic()
        p = subprocess.run(cmd, cwd=models_dir, input=stdin if stdin is not None else None,
                           stdin=subprocess.DEVNULL if stdin is None else None,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           timeout=timeout * case.get("timeout_scale", 1), env={"LC_ALL": "C", "PATH": os.environ.get("PATH", "/usr/bin:/bin")})
        dt = time.monotonic() - t0
        files = {}
        if "@DUMP@" in case["args"]:
            files["dump"] = open(dump, "rb").read() if os.path.exists(dump) else None
        return dict(stdout=p.stdout, stderr=p.stderr, rc=p.returncode, files=files, secs=dt)
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def cmd_record(a):
    models_dir = os.path.join(a.golden, "models")
    if not os.path.isfile(os.path.join(models_dir, "models.json")):
        sys.exit(f"record: {models_dir}/models.json missing (run gen_synth_model.py --out {models_dir})")
    cdir = os.path.join(a.golden, "cases")
    shutil.rmtree(cdir, ignore_errors=True)
    os.makedirs(cdir)
    cases = build_matrix()
    if a.filter:
        rx = re.compile(a.filter)
        cases = [c for c in cases if rx.search(c["name"])]
    results = {}
    t_all = time.monotonic()

    def job(c):
        return c["name"], run_case(c, a.bin, a.run, models_dir, a.timeout)

    with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for name, r in ex.map(job, cases):
            results[name] = r
            print(f"  rec {name:45s} rc={r['rc']:<3d} {r['secs']:7.2f}s", file=sys.stderr)
    out_cases = []
    n_masked_total = 0
    for c in cases:
        r = results[c["name"]]
        base = os.path.join(cdir, c["name"])
        for ext, data in (("stdout", r["stdout"]), ("stderr", r["stderr"])):
            with open(f"{base}.{ext}", "wb") as f:
                f.write(data)
        files = {}
        for k, v in r["files"].items():
            if v is not None:
                with open(f"{base}.{k}", "wb") as f:
                    f.write(v)
            files[k] = None if v is None else dict(bytes=len(v), sha256=sha(v))
        _, nm = mask_timing(r["stderr"])
        n_masked_total += nm
        if r["rc"] < 0:
            print(f"WARNING: {c['name']} killed by signal {-r['rc']}", file=sys.stderr)
        out_cases.append(dict(name=c["name"], args=c["args"], stdin=c["stdin"],
                              timeout_scale=c["timeout_scale"], rc=r["rc"],
                              stdout_sha256=sha(r["stdout"]), stderr_sha256=sha(r["stderr"]),
                              files=files, timing_lines=nm, x86_secs=round(r["secs"], 3)))
    man = dict(format=FORMAT, reference_binary=os.path.basename(a.bin),
               reference_sha256=sha(open(a.bin, "rb").read()),
               models=json.load(open(os.path.join(models_dir, "models.json"))),
               n_cases=len(out_cases), cases=out_cases)
    with open(os.path.join(a.golden, MANIFEST), "w") as f:
        json.dump(man, f, indent=1)
        f.write("\n")
    print(f"record: {len(out_cases)} cases, {n_masked_total} timing lines, "
          f"{time.monotonic() - t_all:.1f}s -> {a.golden}", file=sys.stderr)


def first_diff(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n if len(a) != len(b) else -1


def show(b, i):
    lo = max(0, i - 40)
    return repr(b[lo:i + 40])


def cmd_compare(a):
    man = json.load(open(os.path.join(a.golden, MANIFEST)))
    if man.get("format") != FORMAT:
        sys.exit("compare: unsupported manifest format")
    models_dir = os.path.join(a.golden, "models")
    for m in man["models"]["models"]:
        p = os.path.join(models_dir, m["file"])
        if not os.path.isfile(p) or os.path.getsize(p) != m["bytes"]:
            sys.exit(f"compare: model {p} missing or wrong size")
        if a.verify_models and sha(open(p, "rb").read()) != m["sha256"]:
            sys.exit(f"compare: model {p} sha256 mismatch")
    cases = man["cases"]
    if a.filter:
        rx = re.compile(a.filter)
        cases = [c for c in cases if rx.search(c["name"])]
    if not cases:
        sys.exit("compare: filter selected no cases")
    cdir = os.path.join(a.golden, "cases")

    def job(c):
        return c, run_case(c, a.bin, a.run, models_dir, a.timeout)

    fails = []
    n_bytes = 0
    max_secs = 0.0
    t_all = time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        futs = [ex.submit(job, c) for c in cases]
        for fut in futs:
            try:
                c, r = fut.result()
            except subprocess.TimeoutExpired as e:
                fails.append(f"TIMEOUT: {' '.join(map(str, e.cmd))[:200]}")
                print(f"  TIMEOUT", file=sys.stderr)
                continue
            base = os.path.join(cdir, c["name"])
            g_out = open(f"{base}.stdout", "rb").read()
            g_err = open(f"{base}.stderr", "rb").read()
            g_err = g_err.replace(X86_BANNER, A64_BANNER)
            gm_err, g_nm = mask_timing(g_err)
            am_err, a_nm = mask_timing(r["stderr"])
            problems = []
            if r["rc"] != c["rc"]:
                problems.append(f"exit code {r['rc']} != {c['rc']}")
            for what, g, x in (("stdout", g_out, r["stdout"]), ("stderr", gm_err, am_err)):
                n_bytes += len(g)
                i = first_diff(g, x)
                if i >= 0:
                    problems.append(f"{what} differs at byte {i} (golden {len(g)} B, a64 {len(x)} B)\n"
                                    f"      golden: {show(g, i)}\n      a64   : {show(x, i)}")
            if g_nm != a_nm or g_nm != c["timing_lines"]:
                problems.append(f"timing lines masked: golden {g_nm}, a64 {a_nm}, manifest {c['timing_lines']}")
            for k, meta in c["files"].items():
                got = r["files"].get(k)
                if meta is None:
                    if got is not None:
                        problems.append(f"{k}: a64 wrote a file, x86 did not")
                    continue
                g = open(f"{base}.{k}", "rb").read()
                n_bytes += len(g)
                if got is None:
                    problems.append(f"{k}: a64 wrote no file")
                elif got != g:
                    problems.append(f"{k} differs at byte {first_diff(g, got)} ({len(g)} vs {len(got)} B)")
            max_secs = max(max_secs, r["secs"])
            status = "ok  " if not problems else "FAIL"
            print(f"  {status} {c['name']:45s} rc={r['rc']:<3d} {r['secs']:7.2f}s", file=sys.stderr)
            if problems:
                fails.append(c["name"] + ":\n    " + "\n    ".join(problems))
    dt = time.monotonic() - t_all
    if fails:
        print(f"\ntest-e2e-a64: {len(fails)} of {len(cases)} cases FAILED", file=sys.stderr)
        for f in fails:
            print("  " + f, file=sys.stderr)
        sys.exit(1)
    print(f"test-e2e-a64: all {len(cases)} cases byte-identical ({n_bytes:,} golden bytes compared; "
          f"slowest case {max_secs:.2f}s; total {dt:.1f}s)")


def cmd_list(a):
    if a.matrix:
        for c in build_matrix():
            print(c["name"])
        return
    man = json.load(open(os.path.join(a.golden, MANIFEST)))
    for c in man["cases"]:
        print(f"{c['name']:45s} rc={c['rc']:<3d} {shlex.join(c['args'])[:100]}")


def main():
    ap = argparse.ArgumentParser(description="asm-llm end-to-end x86 vs AArch64 comparison")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("record", "compare"):
        p = sub.add_parser(name)
        p.add_argument("--bin", required=True, help="binary under test (x86 for record, A64 for compare)")
        p.add_argument("--run", default="", help="runner prefix, e.g. 'qemu-aarch64 -cpu max'")
        p.add_argument("--golden", default="build/golden-e2e")
        p.add_argument("--filter", default="", help="regex on case names (subset)")
        p.add_argument("--jobs", "-j", type=int, default=1 if name == "record" else (os.cpu_count() or 1))
        p.add_argument("--timeout", type=float, default=40.0, help="seconds per invocation (x timeout_scale)")
        if name == "compare":
            p.add_argument("--verify-models", action="store_true", help="also check model sha256")
    p = sub.add_parser("list")
    p.add_argument("--golden", default="build/golden-e2e")
    p.add_argument("--matrix", action="store_true", help="list the built-in matrix instead")
    a = ap.parse_args()
    {"record": cmd_record, "compare": cmd_compare, "list": cmd_list}[a.cmd](a)


if __name__ == "__main__":
    main()
