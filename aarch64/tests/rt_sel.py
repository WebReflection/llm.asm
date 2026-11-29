#!/usr/bin/env python3
"""rt_sel.py -- tests of the run-time kernel selection build (matmul.s
Q8_RTSEL=1, q8sel.inc). Python 3 stdlib only.

  rt_sel.py e2e --rt BIN --v19 BIN [--kernels "a b ..."] [--run R] [--golden D]
      Every case of the e2e matrix (build/golden-e2e MANIFEST: all shapes,
      -t 1..64, chat sessions, --dump-logits) runs once on the V19 engine and,
      for each kernel K, on the run-time selection engine with "--kernel K"
      put in front of the case's arguments, plus once without --kernel (the
      startup choice). stdout, exit code and dump files must be identical;
      stderr must be identical after the e2e.py timing mask and after removing
      ", kernel=<name>" from every decode statistics line of the rt engine.
      That suffix must be present on exactly as many lines as the V19 stderr
      has decode lines, and name K (or one single name for the startup choice).

  rt_sel.py sel --rt BIN --model M [--run R] [--run-noi8mm R] [--exact BIN]
      The selection table through the --midr test hook (MIDR_EL1 value given
      on the command line instead of sysfs) at several thread counts, the
      i8mm fallback and the error paths (unknown name, il8mmla without i8mm,
      --kernel on a build without run-time selection).
"""

import argparse
import concurrent.futures as cf
import json
import os
import re
import shlex
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e2e  # noqa: E402

KERNELS = ["r1legacy", "r1none", "r2pf512", "il16sdot", "il8mmla"]
KSUFFIX_RE = e2e.KERNEL_SUFFIX_RE
DECODE_RE = re.compile(rb"\[asm-llm\] decode : ")
strip_kernel = e2e.strip_kernel_suffix


def cmd_e2e(a):
    man = json.load(open(os.path.join(a.golden, e2e.MANIFEST)))
    models_dir = os.path.join(a.golden, "models")
    cases = man["cases"]
    if a.filter:
        rx = re.compile(a.filter)
        cases = [c for c in cases if rx.search(c["name"])]
    if not cases:
        sys.exit("rt_sel e2e: no cases")
    kernels = a.kernels.split() + [None]          # None: startup choice

    def job(c):
        ra = e2e.run_case(c, a.v19, a.run, models_dir, a.timeout)
        ea = e2e.mask_timing(ra["stderr"])[0]
        n_dec = len(DECODE_RE.findall(ra["stderr"]))
        out = []
        for k in kernels:
            ck = dict(c)
            ck["args"] = (["--kernel", k] if k else []) + list(c["args"])
            rb = e2e.run_case(ck, a.rt, a.run, models_dir, a.timeout)
            bad = []
            if ra["rc"] != rb["rc"]:
                bad.append(f"rc {ra['rc']} != {rb['rc']}")
            if ra["stdout"] != rb["stdout"]:
                bad.append(f"stdout differs at byte {e2e.first_diff(ra['stdout'], rb['stdout'])}")
            eb, names = strip_kernel(e2e.mask_timing(rb["stderr"])[0])
            if ea != eb:
                bad.append(f"stderr differs at byte {e2e.first_diff(ea, eb)}")
            if len(names) != n_dec:
                bad.append(f"{len(names)} kernel suffixes for {n_dec} decode lines")
            if k and any(n != k for n in names):
                bad.append(f"kernel names {sorted(set(names))} != {k}")
            if not k and len(set(names)) > 1:
                bad.append(f"startup choice changed within a run: {sorted(set(names))}")
            if ra["files"] != rb["files"]:
                bad.append("dump files differ")
            out.append((k or "auto", names[0] if names else None, bad))
        return c, out

    fails = {k or "auto": [] for k in kernels}
    auto_names = set()
    numeric = 0
    with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for fut in [ex.submit(job, c) for c in cases]:
            try:
                c, out = fut.result()
            except subprocess.TimeoutExpired as e:
                fails["auto"].append(f"TIMEOUT {e.cmd}")
                continue
            numeric += c["timing_lines"] > 0
            for k, name, bad in out:
                if k == "auto" and name:
                    auto_names.add(name)
                if bad:
                    fails[k].append(c["name"] + ": " + "; ".join(bad))
    rc = 0
    for k in fails:
        what = f"--kernel {k}" if k != "auto" else f"no --kernel (chose {', '.join(sorted(auto_names)) or '-'})"
        st = "PASS" if not fails[k] else "FAIL"
        print(f"{st}  {what}: {len(cases) - len(fails[k])} of {len(cases)} cases identical to V19 "
              f"({numeric} ran the model)")
        for f in fails[k][:20]:
            print("    " + f)
        if fails[k]:
            rc = 1
    return rc


def run(runner, binary, args, cwd=None, timeout=600):
    cmd = shlex.split(runner) + [os.path.abspath(binary)] + args
    p = subprocess.run(cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def chosen(runner, binary, model, extra):
    rc, _, err = run(runner, binary, ["-m", model, "-p", "a", "-n", "2"] + extra)
    m = KSUFFIX_RE.search(err)
    return rc, (m.group(2).decode() if m else None), err


# (MIDR_EL1, -t, expected kernel) with i8mm present (qemu -cpu max)
SEL_CASES = [
    ("0x413fd0c1", 1, "r1legacy"), ("0x413fd0c1", 32, "r1legacy"), ("0x413fd0c1", 64, "r1legacy"),
    ("0x411fd401", 1, "il16sdot"), ("0x411fd401", 8, "il16sdot"), ("0x411fd401", 9, "r2pf512"),
    ("0x411fd401", 64, "r2pf512"),
    ("0x410fd4f1", 1, "il8mmla"), ("0x410fd4f1", 64, "il8mmla"),
    ("0x410fd840", 1, "il16sdot"), ("0x410fd840", 2, "il16sdot"), ("0x410fd840", 3, "r1none"),
    ("0x410fd840", 64, "r1none"),
    ("0x610f0220", 1, "r2pf512"), ("0x611f0390", 16, "r2pf512"),       # Apple, any part
    ("0x410fd0b0", 1, "r2pf512"),                                       # Cortex-A76: unknown
    ("0x480fd010", 4, "r2pf512"),                                       # other implementer
    ("0x0", 1, "r2pf512"), ("junk", 1, "r2pf512"),                      # unreadable -> MIDR 0
    ("0x410fd840", 0, "il16sdot"),                                      # -t 0 counts as 1
    ("0x411fd401", 1000, "r2pf512"),                                    # -t 1000 counts as 64
    ("0x411fd401", 18446744073709551615, "il16sdot"),                   # -t -1 (signed) -> 1
    ("0X410FD84F", 2, "il16sdot"),                                      # upper-case hex
]


def cmd_sel(a):
    fails = []
    model = os.path.abspath(a.model)

    def check(desc, ok, detail=b""):
        print(f"{'PASS' if ok else 'FAIL'}  {desc}")
        if not ok:
            fails.append(desc)
            if detail:
                print("    " + detail.decode(errors="replace").strip().replace("\n", "\n    "))

    for midr, t, exp in SEL_CASES:
        rc, k, err = chosen(a.run, a.rt, model, ["--midr", midr, "-t", str(t)])
        check(f"MIDR {midr} -t {t} -> {exp} (got {k}, rc {rc})", rc == 0 and k == exp, err if rc else b"")
    # forced kernel wins over the table
    for k in KERNELS:
        rc, got, err = chosen(a.run, a.rt, model, ["--midr", "0x413fd0c1", "--kernel", k])
        check(f"--kernel {k} with an N1 MIDR -> {k} (got {got})", rc == 0 and got == k, err if rc else b"")
    # no --midr: sysfs (absent on non-ARM hosts under qemu-user)
    rc, k, err = chosen(a.run, a.rt, model, [])
    p = "/sys/devices/system/cpu/cpu0/regs/identification/midr_el1"
    if not os.path.exists(p):
        check(f"no sysfs MIDR -> r2pf512 (got {k})", rc == 0 and k == "r2pf512", err)
    else:
        print(f"INFO  sysfs MIDR {open(p).read().strip()} -> {k} (rc {rc})")
    # errors
    rc, out, err = run(a.run, a.rt, ["-m", model, "-n", "1", "--kernel", "nope"])
    check("unknown --kernel name: exit 1, names listed, no stdout",
          rc == 1 and not out and b"error: unknown --kernel name; one of: r1legacy r1none r2pf512 il16sdot il8mmla\n" == err, err)
    if a.run_noi8mm is not None:
        rc, out, err = run(a.run_noi8mm, a.rt, ["-m", model, "-n", "1", "--kernel", "il8mmla"])
        check("--kernel il8mmla without i8mm: exit 4, message, no stdout",
              rc == 4 and not out and b"needs the i8mm extension" in err, err)
        rc, k, err = chosen(a.run_noi8mm, a.rt, model, ["--midr", "0x410fd4f1"])
        check(f"Neoverse V2 MIDR without i8mm -> il16sdot (got {k})", rc == 0 and k == "il16sdot", err)
        for kk in KERNELS[:4]:
            rc, got, err = chosen(a.run_noi8mm, a.rt, model, ["--kernel", kk])
            check(f"--kernel {kk} without i8mm runs (got {got})", rc == 0 and got == kk, err if rc else b"")
    if a.exact:
        rc, out, err = run(a.run, a.exact, ["-m", model, "-n", "1", "--kernel", "r1none"])
        check("exact build rejects --kernel: exit 1, message",
              rc == 1 and not out and b"needs the default fast build" in err, err)
        rc, out, err = run(a.run, a.exact, ["-m", model, "-p", "a", "-n", "2"])
        check("exact build prints no kernel name", rc == 0 and b"kernel=" not in err, err)
    print(f"rt_sel sel: {len(fails)} failure(s)")
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("e2e")
    e.add_argument("--rt", required=True)
    e.add_argument("--v19", required=True)
    e.add_argument("--kernels", default=" ".join(KERNELS))
    e.add_argument("--run", default="")
    e.add_argument("--golden", default="build/golden-e2e")
    e.add_argument("--filter", default="")
    e.add_argument("--jobs", "-j", type=int, default=os.cpu_count() or 1)
    e.add_argument("--timeout", type=float, default=60.0)
    s = sp.add_parser("sel")
    s.add_argument("--rt", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--run", default="")
    s.add_argument("--run-noi8mm", default=None,
                   help="runner for a CPU without i8mm (e.g. 'qemu-aarch64 -cpu neoverse-n1'); "
                        "omit to skip those checks")
    s.add_argument("--exact", default="")
    a = ap.parse_args()
    return cmd_e2e(a) if a.cmd == "e2e" else cmd_sel(a)


if __name__ == "__main__":
    sys.exit(main())
