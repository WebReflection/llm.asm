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

      --rt-args "..." adds arguments to every rt engine run (e.g.
      "--numa-interleave=1": the same comparison with the NUMA weight copy).

  rt_sel.py sel --rt BIN --model M [--run R] [--run-noi8mm R] [--exact BIN]
      The selection table through the --midr test hook (MIDR_EL1 value given
      on the command line instead of sysfs) at several thread counts, the
      i8mm fallback and the error paths (unknown name, il8mmla without i8mm,
      --kernel on a build without run-time selection).

  rt_sel.py numa --rt BIN --model M [--run R] [--exact BIN]
      The NUMA weight copy: whether it is made (peak RSS of the process grows
      by about the size of the matmul weights; the synthetic models are mostly
      their 151936-row LM head) for the auto rule through the --numa-online
      test hook ("0" off, "0-1" and "0,2-3" on at -t >= 3 and off below,
      unreadable/empty off) and for
      --numa-interleave=0/1; under qemu-user (-strace) that set_mempolicy is
      called exactly twice (interleave, then default) when on and never when
      off; that il16sdot makes no second copy; and that builds without
      run-time selection reject --numa-interleave.
"""

import argparse
import concurrent.futures as cf
import json
import os
import re
import shlex
import struct
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e2e  # noqa: E402

KERNELS = ["r1legacy", "r1none", "r2pf512", "il16sdot", "il8mmla"]
NUMA_MIN_THREADS = 3    # q8sel.inc Q8_NUMA_MIN_THREADS
KSUFFIX_RE = e2e.KERNEL_SUFFIX_RE
DECODE_RE = re.compile(rb"\[asm-llm\] decode : ")
strip_kernel = e2e.strip_kernel_suffix


def cmd_e2e(a):
    man = e2e.load_manifest(a.golden)
    models_dir = os.path.join(a.golden, "models")
    cases = e2e.kernel_suite_cases(man["cases"])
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
            ck["args"] = a.rt_args.split() + (["--kernel", k] if k else []) + list(c["args"])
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
        if a.rt_args:
            what = a.rt_args + " " + what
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


def host_has_i8mm(runner):
    """qemu -cpu max has i8mm; natively, the CPU's own feature list."""
    r = shlex.split(runner)
    if r:
        return "qemu" in os.path.basename(r[0]) and "neoverse-n1" not in runner
    try:
        with open("/proc/cpuinfo") as f:
            return any(l.startswith("Features") and " i8mm" in l for l in f)
    except OSError:
        return False


def chosen(runner, binary, model, extra):
    rc, _, err = run(runner, binary, ["-m", model, "-p", "a", "-n", "2"] + extra)
    m = KSUFFIX_RE.search(err)
    return rc, (m.group(2).decode() if m else None), err


# (MIDR_EL1, -t, expected kernel) with i8mm present (qemu -cpu max)
SEL_CASES = [
    ("0x413fd0c1", 1, "il16sdot"), ("0x413fd0c1", 16, "il16sdot"), ("0x413fd0c1", 17, "r1legacy"),
    ("0x413fd0c1", 64, "r1legacy"),
    ("0x411fd401", 1, "il16sdot"), ("0x411fd401", 8, "il16sdot"), ("0x411fd401", 9, "il16sdot"),
    ("0x411fd401", 64, "il16sdot"),
    ("0x410fd4f1", 1, "il16sdot"), ("0x410fd4f1", 8, "il16sdot"), ("0x410fd4f1", 9, "il8mmla"),
    ("0x410fd4f1", 64, "il8mmla"),
    ("0x410fd840", 1, "il16sdot"), ("0x410fd840", 4, "il16sdot"), ("0x410fd840", 5, "r1none"),
    ("0x410fd840", 64, "r1none"),
    ("0x610f0220", 1, "il16sdot"), ("0x611f0390", 16, "il16sdot"),     # Apple, any part
    ("0x410fd0b0", 1, "r2pf512"),                                       # Cortex-A76: unknown
    ("0x480fd010", 4, "r2pf512"),                                       # other implementer
    ("0x0", 1, "r2pf512"), ("junk", 1, "r2pf512"),                      # unreadable -> MIDR 0
    ("0x410fd840", 0, "il16sdot"),                                      # -t 0 = automatic; run with --cpus 2 -> 1 thread
    ("0x410fd840", 1000, "r1none"),                                     # -t 1000 counts as 64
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

    i8mm = host_has_i8mm(a.run)
    if not i8mm:
        print("INFO  CPU without i8mm: il8mmla rows expect the il16sdot fallback")
    for midr, t, exp in SEL_CASES:
        if exp == "il8mmla" and not i8mm:
            exp = "il16sdot"
        # -t 0 takes the automatic count, which depends on the host: pin it
        auto = ["--cpus", "2"] if t == 0 else []
        rc, k, err = chosen(a.run, a.rt, model, ["--midr", midr, "-t", str(t)] + auto)
        check(f"MIDR {midr} -t {t} {' '.join(auto)} -> {exp} (got {k}, rc {rc})", rc == 0 and k == exp, err if rc else b"")
    # automatic count on a large machine: 64 usable CPUs -> 32 threads
    rc, k, err = chosen(a.run, a.rt, model, ["--midr", "0x410fd840", "-t", "0", "--cpus", "64"])
    check(f"MIDR 0x410fd840 -t 0 --cpus 64 -> r1none (got {k}, rc {rc})", rc == 0 and k == "r1none", err if rc else b"")
    # forced kernel wins over the table
    for k in KERNELS:
        rc, got, err = chosen(a.run, a.rt, model, ["--midr", "0x413fd0c1", "--kernel", k])
        if k == "il8mmla" and not i8mm:
            check(f"--kernel {k} without i8mm: exit 4 (rc {rc})", rc == 4 and b"needs the i8mm extension" in err, err)
            continue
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
    if a.run_noi8mm is None:
        print("SKIP  no-i8mm runner checks (need e.g. 'qemu-aarch64 -cpu neoverse-n1'; RT_RUN_NOI8MM)")
    else:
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


def cmd_numa(a):
    fails = []
    model = os.path.abspath(a.model)
    fsize = os.path.getsize(model)
    qemu = shlex.split(a.run)[:1] and "qemu" in os.path.basename(shlex.split(a.run)[0])

    def check(desc, ok, detail=b""):
        print(f"{'PASS' if ok else 'FAIL'}  {desc}")
        if not ok:
            fails.append(desc)
            if detail:
                print("    " + detail.decode(errors="replace").strip()[-2000:].replace("\n", "\n    "))

    def peak(extra, t=1):
        # Peak RSS (VmHWM) of a worker idling after READY: the model is loaded
        # and any copy is made by then. ru_maxrss from wait4 is no use here: a
        # child inherits the forking process's peak, so a small engine reports
        # the test harness's own RSS.
        cmd = shlex.split(a.run) + [os.path.abspath(a.rt), "-m", model, "--worker", "-t", str(t)] + extra
        cmd.append("--keep-mapped-weights")     # else the released file pages hide the copy
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        hwm = 0
        try:
            hdr = p.stdout.read(8)
            if len(hdr) == 8 and hdr[5] == 0x81:
                p.stdout.read(struct.unpack("<I", hdr[:4])[0])
                with open(f"/proc/{p.pid}/status") as f:
                    for line in f:
                        if line.startswith("VmHWM:"):
                            hwm = int(line.split()[1]) * 1024
        finally:
            p.stdin.close()
            err = p.stderr.read()
            rc = p.wait(timeout=120)
        return hwm, (rc if hwm else rc or 1), err

    bases = {}

    def baseline(t):                # no copy, same thread count (qemu threads cost RSS)
        if t not in bases:
            # a plain kernel: the CPU's automatic choice may be one that copies
            r, rc, err = peak(["--kernel", "r1none", "--numa-interleave=0"], t)
            check(f"baseline run -t {t} (r1none, --numa-interleave=0) rc {rc}", rc == 0, err)
            bases[t] = r
        return bases[t]

    base = baseline(1)
    # (args, -t, copy expected) for a plain kernel. Auto rule: more than one
    # node online and at least NUMA_MIN_THREADS threads (q8sel.inc).
    cases = [([], 1, None), ([], NUMA_MIN_THREADS, None),
             (["--numa-online", "0"], 8, False),
             (["--numa-online", "0-1"], 1, False), (["--numa-online", "0-1"], NUMA_MIN_THREADS - 1, False),
             (["--numa-online", "0-1"], NUMA_MIN_THREADS, True), (["--numa-online", "0-1"], 16, True),
             (["--numa-online", "0,2-3"], 8, True), (["--numa-online", "0,2-3"], 2, False),
             (["--numa-online", "1"], 8, False),
             (["--numa-online", ""], 8, False), (["--numa-online", "x"], 8, False),
             (["--numa-online", "0-1", "--numa-interleave=0"], 8, False),
             (["--numa-online", "0", "--numa-interleave=1"], 1, True),
             (["--numa-online", "0-1", "--numa-interleave=1"], 1, True),
             (["--numa-interleave=1"], 1, True)]
    sysnodes = "/sys/devices/system/node/online"
    for extra, t, want in cases:
        if want is None:            # no hook: the real node list of this host
            try:
                n = open(sysnodes).read().strip()
            except OSError:
                n = ""
            nn = 0
            for part in filter(None, n.split(",")):
                lo, _, hi = part.partition("-")
                nn += int(hi or lo) - int(lo) + 1
            want = nn > 1 and t >= NUMA_MIN_THREADS
            desc_extra = f"-t {t} (no options; host node list {n!r})"
        else:
            desc_extra = f"-t {t} " + " ".join(repr(x) if x == "" else x for x in extra)
        for k in ("r1none", "r2pf512"):
            r, rc, err = peak(["--kernel", k] + extra, t)
            grew = r - baseline(t)
            ok = rc == 0 and (grew > 0.3 * fsize if want else abs(grew) < 0.1 * fsize)
            check(f"{k} {desc_extra}: copy {'made' if want else 'not made'} "
                  f"(peak RSS {grew / 1e6:+.1f} MB vs off; model {fsize / 1e6:.1f} MB)", ok, err if rc else b"")
    r16, rc1, _ = peak(["--kernel", "il16sdot", "--numa-interleave=0"])
    r16n, rc2, _ = peak(["--kernel", "il16sdot", "--numa-interleave=1"])
    check(f"il16sdot: one copy with or without NUMA (peak RSS {r16 / 1e6:.1f} / {r16n / 1e6:.1f} MB)",
          rc1 == 0 and rc2 == 0 and abs(r16n - r16) < 0.1 * fsize and r16 - base > 0.3 * fsize)
    if qemu:
        runner = shlex.split(a.run)
        for extra, t, n_exp in ((["--numa-interleave=1"], 1, 2), (["--numa-interleave=0"], 8, 0),
                                (["--numa-online", "0-3"], NUMA_MIN_THREADS, 2),
                                (["--numa-online", "0-3"], NUMA_MIN_THREADS - 1, 0),
                                (["--numa-online", "0"], 8, 0),
                                (["--kernel", "il8mmla", "--numa-interleave=1"], 1, 2)):
            cmd = runner[:1] + ["-strace"] + runner[1:] + [os.path.abspath(a.rt), "-m", model, "-p", "a",
                                                           "-n", "1", "-t", str(t)] + extra
            p = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            calls = [l for l in (p.stdout + p.stderr).split(b"\n") if b"set_mempolicy(" in l]
            pol = [l.split(b"set_mempolicy(")[1].split(b",")[0] for l in calls]
            exp = [b"3", b"0"] if n_exp else []
            check(f"strace -t {t} {' '.join(extra)}: set_mempolicy modes {[x.decode() for x in pol]} == "
                  f"{[x.decode() for x in exp]}, rc {p.returncode}", p.returncode == 0 and pol == exp)
    else:
        print("SKIP  set_mempolicy trace (needs qemu-user -strace)")
    if a.exact:
        for opt in ("--numa-interleave=1", "--numa-interleave=0"):
            rc, out, err = run(a.run, a.exact, ["-m", model, "-n", "1", opt])
            check(f"exact build rejects {opt}: exit 1, message",
                  rc == 1 and not out and b"--numa-interleave needs the default fast build" in err, err)
    print(f"rt_sel numa: {len(fails)} failure(s)")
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
    e.add_argument("--rt-args", default="")
    s = sp.add_parser("sel")
    s.add_argument("--rt", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--run", default="")
    s.add_argument("--run-noi8mm", default=None,
                   help="runner for a CPU without i8mm (e.g. 'qemu-aarch64 -cpu neoverse-n1'); "
                        "omit to skip those checks")
    s.add_argument("--exact", default="")
    n = sp.add_parser("numa")
    n.add_argument("--rt", required=True)
    n.add_argument("--model", required=True)
    n.add_argument("--run", default="")
    n.add_argument("--exact", default="")
    a = ap.parse_args()
    return {"e2e": cmd_e2e, "sel": cmd_sel, "numa": cmd_numa}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
