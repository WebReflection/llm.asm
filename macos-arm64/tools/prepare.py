#!/usr/bin/env python3
"""Prepare the vendored AArch64 Linux sources for a Mach-O build.

The engine in macos-arm64/vendor/aarch64/ is jpr5/llm.asm's MIT-licensed A64
port.  This script translates ELF/GNU-as to Mach-O/GNU-as and patches the
Linux-only seams.  The math, matmul, tokenizer, transformer, GGUF and loader
logic is reused verbatim.

Output: build/macos-arm64/src/
"""
from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor" / "aarch64"
PLATFORM = ROOT / "src"
OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "build" / "macos-arm64" / "src"

# Replaced by the macOS platform layer or unused.
REPLACED = {"syscalls.s", "threads.s", "test_math.s", "main.s"}

SECTIONS = {
    # __DATA,__const (not __TEXT,__const): several tables hold absolute
    # pointers (usage/error strings, kernel descriptors).  Mach-O forbids text
    # relocations on arm64; a writable const segment lets dyld rebase them.
    ".rodata": "__DATA,__const",
    ".text": "__TEXT,__text",
    ".data": "__DATA,__data",
    ".bss": "__DATA,__bss",
}


def machoify(text: str) -> str:
    """ELF/GNU-as -> Mach-O/GNU-as.

    - drop .type/.size (ELF only)
    - map ELF section names to Mach-O segments
    - adrp sym  -> adrp sym@PAGE
    - :lo12:sym -> sym@PAGEOFF
    - raw SYS_read -> sys_read (Darwin syscalls use x16, not x8)
    """
    out = []
    for line in text.splitlines():
        if re.match(r"^\.(type|size)\b", line.strip()):
            continue

        m = re.match(r"^(\s*)\.section\s+(\.[A-Za-z0-9_.]+)(.*)$", line)
        if m and m.group(2) in SECTIONS:
            line = f"{m.group(1)}.section {SECTIONS[m.group(2)]}{m.group(3)}"
        else:
            m = re.match(r"^(\s*)\.(rodata|text|data|bss)\s*$", line)
            if m:
                line = f"{m.group(1)}.section {SECTIONS['.' + m.group(2)]}"

        m = re.match(r"^(\s*adrp\s+[A-Za-z0-9\\]+,\s*)([^ \t;/]+)(.*)$", line)
        if m and "@" not in m.group(2):
            line = m.group(1) + m.group(2) + "@PAGE" + m.group(3)

        line = re.sub(r":lo12:([A-Za-z0-9_.$\\]+)", r"\1@PAGEOFF", line)
        out.append(line)

    text = "\n".join(out) + "\n"
    # The preceding moves already put fd/buf/len in x0/x1/x2.
    return text.replace(
        "        mov     x8, #SYS_read\n        svc     #0\n",
        "        bl      sys_read\n",
    )


def replace_function(text: str, label: str, new_body: str) -> str:
    """Replace a label..<blank line> function body."""
    start = text.index(f"{label}:\n")
    end = text.index("\n\n", start) + 1
    return text[:start] + new_body + text[end:]


def patch_main(text: str) -> str:
    start = text.index("_start:\n        // Linux AArch64 initial stack:")
    end_marker = "        tbz     x11, #HWCAP_ATOMICS_BIT, .Lerr_cpu\n"
    end = text.index(end_marker) + len(end_marker)
    text = text[:start] + """_start:
        // Mach-O entry: dyld calls the entry point with x0 = argc, x1 = argv.
        mov     x19, x0                         // argc
        mov     x20, x1                         // argv
        // Every Apple Silicon CPU has dotprod and LSE; there is no Linux auxv.
        STQ     xzr, g_hwcap2
""" + text[end:]

    old_poll = """        add     x0, sp, #32
        mov     x1, #1
        add     x2, sp, #16
        mov     x3, #0
        mov     x4, #0
        mov     x8, #SYS_ppoll
        svc     #0
"""
    if old_poll not in text:
        raise SystemExit("prepare: main.s poll block not found")
    text = text.replace(old_poll, """        add     x0, sp, #32
        mov     x1, #1
        mov     x2, #0                          // Darwin poll(): timeout in ms
        bl      sys_poll
""")

    # Be honest about the platform: macOS cannot run a static userland Mach-O,
    # so the binary links libSystem (threads, clock) even though no libc I/O
    # is used.
    text = text.replace(
        '.ascii "asm-llm (pure AArch64 NEON Qwen3-0.6B Q8_0, zero libc)\\n"',
        '.ascii "asm-llm (pure AArch64 NEON Qwen3-0.6B Q8_0, macOS arm64, libSystem)\\n"',
    )

    # These were leaves on Linux (inline svc).  A Darwin wrapper is a `bl`,
    # which overwrites x30, so give each a real frame.
    text = replace_function(text, "read_stdin_line", """read_stdin_line:
        str     x30, [sp, #-32]!
        mov     x9, x0
        sub     x10, x1, #1
        mov     x11, #0
1:
        mov     x0, #0                          // fd = 0 (stdin)
        add     x1, sp, #16
        mov     x2, #1
        bl      sys_read
        cmn     x0, #4                          // EINTR
        b.eq    1b
        cmp     x0, #0
        b.le    2f
        ldrb    w12, [sp, #16]
        cmp     w12, #10                        // '\\n'
        b.eq    3f
        cmp     w12, #13                        // '\\r'
        b.eq    1b
        cmp     x11, x10
        b.hs    1b
        strb    w12, [x9, x11]
        add     x11, x11, #1
        b       1b
2:
        cbnz    x11, 3f
        mov     x0, #-1
        ldr     x30, [sp], #32
        ret
3:
        strb    wzr, [x9, x11]
        mov     x0, x11
        ldr     x30, [sp], #32
        ret
""")

    text = replace_function(text, "w_read_exact", """w_read_exact:
        str     x30, [sp, #-16]!
        mov     x9, x0
        mov     x10, x1
        mov     x11, #0                         // got
1:
        cmp     x11, x10
        b.hs    3f
        mov     x0, #0
        add     x1, x9, x11
        sub     x2, x10, x11
        bl      sys_read
        cmn     x0, #4                          // EINTR
        b.eq    1b
        cmp     x0, #0
        b.le    2f
        add     x11, x11, x0
        b       1b
2:
        cmp     x11, #0
        mov     x0, #1
        cinc    x0, x0, ne                      // 2 if some bytes were read
        ldr     x30, [sp], #16
        ret
3:
        mov     x0, #0
        ldr     x30, [sp], #16
        ret
""")
    return text


def patch_loader(text: str) -> str:
    text = text.replace(
        "        mov     x8, #SYS_pread64\n        svc     #0\n",
        "        bl      sys_pread\n",
    )
    text = text.replace(
        "        mov     x8, #SYS_mmap\n        svc     #0\n",
        "        bl      sys_mmap\n",
    )
    # File-backed item mapping is an optimization; keep it off on macOS for
    # now so large items (the tokenizer merge table) come through ld_read.
    text = text.replace(
        "        ADDR    x2, ld_linux_map\n",
        "        mov     x2, #0                          // no item map on macOS\n",
    )

    old_huge = """        tbz     x20, #0, 9f                     // LD_ALLOC_HUGE
        mov     x20, x0
        mov     x1, x19
        mov     x2, #LDL_MADV_HUGEPAGE
        mov     x8, #LDL_MADVISE
        svc     #0                              // advisory: result ignored
        mov     x0, x20
        b       9f
"""
    if old_huge not in text:
        raise SystemExit("prepare: loader.s huge-page block not found")
    text = text.replace(old_huge, """        // macOS has no huge-page madvise; mmap pages are already aligned.
        b       9f
""")

    # ld_linux_read: a leaf on Linux (inline svc).  Use callee-saved registers
    # and a frame so the bl to sys_pread cannot corrupt the loop or x30.
    text = replace_function(text, "ld_linux_read", """ld_linux_read:
        stp     x19, x20, [sp, #-32]!
        stp     x21, x30, [sp, #16]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        ADDR    x12, ld_linux_fd
        ldr     x12, [x12]
1:
        cbz     x20, 2f
        mov     x0, x12
        mov     x1, x21
        mov     x2, x20
        mov     x3, x19
        bl      sys_pread
        cmp     x0, #0
        b.le    3f
        add     x19, x19, x0
        add     x21, x21, x0
        sub     x20, x20, x0
        b       1b
2:
        mov     x0, #0
        b       4f
3:
        mov     x0, #-1
4:
        ldp     x21, x30, [sp, #16]
        ldp     x19, x20, [sp], #32
        ret
""")

    # ld_linux_map is a leaf too; it calls sys_mmap now.
    start = text.index("ld_linux_map:\n")
    end = text.index("\n\n        .section __DATA,__const", start)
    text = text[:start] + """ld_linux_map:
        str     x30, [sp, #-16]!
        and     x9, x0, #0xFFFF
        sub     x5, x0, x9
        add     x1, x1, x9
        mov     x0, #0
        mov     x2, #PROT_READ
        mov     x3, #MAP_PRIVATE
        ADDR    x4, ld_linux_fd
        ldr     x4, [x4]
        bl      sys_mmap
        cmn     x0, #4096
        b.hi    1f
        add     x0, x0, x9
        ldr     x30, [sp], #16
        ret
1:
        mov     x0, #0
        ldr     x30, [sp], #16
        ret
""" + text[end:]

    return text


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    for p in sorted(VENDOR.iterdir()):
        if p.suffix not in (".s", ".inc") or p.name in REPLACED:
            continue
        (OUT / p.name).write_text(machoify(p.read_text()))

    # Darwin struct stat: 144 bytes, st_size at +96 (Linux/AArch64: 128/48).
    const = OUT / "constants.inc"
    const.write_text(
        const.read_text()
        .replace(".equ STAT_SIZE,             128", ".equ STAT_SIZE,             144")
        .replace(".equ STAT_ST_SIZE,          48", ".equ STAT_ST_SIZE,          96")
    )

    (OUT / "main.s").write_text(patch_main(machoify((VENDOR / "main.s").read_text())))
    (OUT / "loader.s").write_text(patch_loader((OUT / "loader.s").read_text()))

    for p in sorted(PLATFORM.iterdir()):
        if p.suffix == ".s":
            (OUT / p.name).write_text(machoify(p.read_text()))

    print(f"prepared {OUT}")


if __name__ == "__main__":
    main()
