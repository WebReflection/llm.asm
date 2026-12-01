// ============================================================================
// syscalls_darwin.s -- macOS/AArch64 platform layer for the vendored engine.
//
// Same symbols and AAPCS64 contracts as macos-arm64/vendor/aarch64/syscalls.s,
// but Darwin syscalls put the number in x16 and report failure with the carry
// flag and errno in x0 (Linux uses x8 and -errno).  Every wrapper below
// normalizes failure back to -errno, so the rest of the engine is unchanged.
//
// No libc I/O: open/close/read/pread/write/fstat/mmap/munmap/poll/exit are raw
// BSD syscalls.  clock_gettime is the one libSystem call (monotonic time;
// Darwin has no raw clock_gettime syscall).
// ============================================================================

        .include "constants.inc"

        .text

        .global sys_openat_ro
        .global sys_openat_wr
        .global sys_close
        .global sys_fstat
        .global sys_mmap_file
        .global sys_mmap_anon
        .global sys_mmap
        .global sys_munmap
        .global sys_read
        .global sys_pread
        .global sys_poll
        .global sys_write_all
        .global sys_clock_ns
        .global sys_exit_group
        .global str_len
        .global str_eq
        .global parse_u64
        .global parse_f32
        .global write_cstr
        .global write_u64
        .global write_f64_2dp

// --- Darwin / XNU BSD syscall numbers (usr/include/sys/syscall.h) ---
        .equ    D_SYS_exit,         1
        .equ    D_SYS_read,         3
        .equ    D_SYS_write,        4
        .equ    D_SYS_open,         5
        .equ    D_SYS_close,        6
        .equ    D_SYS_munmap,       73
        .equ    D_SYS_pread,        153
        .equ    D_SYS_fstat,        189
        .equ    D_SYS_lseek,        199
        .equ    D_SEEK_END,         2
        .equ    D_SYS_mmap,         197
        .equ    D_SYS_poll,         230
        .equ    D_SYS_clock_gettime, 0       // not a raw syscall; see sys_clock_ns

        .equ    D_PROT_READ,       1
        .equ    D_PROT_RW,         3
        .equ    D_MAP_PRIVATE,     2
        .equ    D_MAP_ANON,        0x1000
        .equ    D_MAP_PRIV_ANON,   0x1002    // MAP_PRIVATE | MAP_ANON
        .equ    D_O_WRONLY_CREAT_TR, 0x601   // O_WRONLY | O_CREAT | O_TRUNC
        .equ    D_MODE_0644,       0644
        .equ    D_CLOCK_MONOTONIC, 6

// x16 = syscall number, svc #0x80; on error: carry set, x0 = errno.
// Normalize to x0 = -errno for the engine's `tbnz x0,#63` / `cmn` checks.
.macro SYSCALL_NEG n
        mov     x16, #\n
        svc     #0x80
        b.cc    1f
        neg     x0, x0
1:
.endm

// ----------------------------------------------------------------------------
// int64 sys_openat_ro(const char *path) -> fd or -errno
// ----------------------------------------------------------------------------
        .type sys_openat_ro, %function
sys_openat_ro:
        mov     x1, #0                      // O_RDONLY
        mov     x2, #0                      // mode (unused without O_CREAT)
        SYSCALL_NEG D_SYS_open
        ret

// ----------------------------------------------------------------------------
// int64 sys_openat_wr(const char *path) -> fd or -errno
// ----------------------------------------------------------------------------
        .type sys_openat_wr, %function
sys_openat_wr:
        mov     x1, #D_O_WRONLY_CREAT_TR
        mov     x2, #D_MODE_0644
        SYSCALL_NEG D_SYS_open
        ret

// ----------------------------------------------------------------------------
// int64 sys_close(int fd)
// ----------------------------------------------------------------------------
        .type sys_close, %function
sys_close:
        SYSCALL_NEG D_SYS_close
        ret

// ----------------------------------------------------------------------------
// int64 sys_fstat(int fd, void *statbuf)
// Darwin struct stat: 144 bytes, st_size at +96 (constants.inc).
// ----------------------------------------------------------------------------
        .type sys_fstat, %function
sys_fstat:
        // Raw fstat(189) returns 0 but a zero st_size on this kernel.  The
        // engine only needs the size, so synthesize st_size at +96 via lseek.
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0                     // fd
        mov     x20, x1                     // struct stat
        mov     x0, x19
        mov     x1, #0
        mov     x2, #D_SEEK_END
        mov     x16, #D_SYS_lseek
        svc     #0x80
        b.cc    1f
        neg     x0, x0
        b       2f
1:
        str     x0, [x20, #96]              // st_size
        mov     x0, #0
2:
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ----------------------------------------------------------------------------
// int64 sys_read(int fd, void *buf, uint64 len)
// ----------------------------------------------------------------------------
        .type sys_read, %function
sys_read:
        SYSCALL_NEG D_SYS_read
        ret

// ----------------------------------------------------------------------------
// int64 sys_pread(int fd, void *buf, uint64 len, uint64 offset)
// ----------------------------------------------------------------------------
        .type sys_pread, %function
sys_pread:
        SYSCALL_NEG D_SYS_pread
        ret

// ----------------------------------------------------------------------------
// int64 sys_poll(struct pollfd *fds, uint64 nfds, int timeout_ms)
// ----------------------------------------------------------------------------
        .type sys_poll, %function
sys_poll:
        SYSCALL_NEG D_SYS_poll
        ret

// ----------------------------------------------------------------------------
// void *sys_mmap_file(uint64 size, int fd) -> address or -errno
// ----------------------------------------------------------------------------
        .type sys_mmap_file, %function
sys_mmap_file:
        mov     x4, x1                      // fd
        mov     x1, x0                      // length
        mov     x0, #0                      // addr
        mov     x2, #D_PROT_READ
        mov     x3, #D_MAP_PRIVATE
        mov     x5, #0                      // offset
        SYSCALL_NEG D_SYS_mmap
        ret

// ----------------------------------------------------------------------------
// void *sys_mmap_anon(uint64 size) -> address or -errno
// ----------------------------------------------------------------------------
        .type sys_mmap_anon, %function
sys_mmap_anon:
        mov     x1, x0                      // length
        mov     x0, #0                      // addr
        mov     x2, #D_PROT_RW
        mov     x3, #D_MAP_PRIV_ANON
        mov     x4, #-1                     // fd
        mov     x5, #0                      // offset
        SYSCALL_NEG D_SYS_mmap
        ret

// ----------------------------------------------------------------------------
// void *sys_mmap(uint64 addr, uint64 len, uint64 prot, uint64 flags,
//                int fd, uint64 offset)   (argument passthrough, normalized)
// ----------------------------------------------------------------------------
        .type sys_mmap, %function
sys_mmap:
        SYSCALL_NEG D_SYS_mmap
        ret

// ----------------------------------------------------------------------------
// int64 sys_munmap(void *addr, uint64 size)
// ----------------------------------------------------------------------------
        .type sys_munmap, %function
sys_munmap:
        SYSCALL_NEG D_SYS_munmap
        ret

// ----------------------------------------------------------------------------
// int64 sys_write_all(int fd, const void *buf, uint64 len)
// Handles partial writes and EINTR, returns 0 on success.
// ----------------------------------------------------------------------------
        .type sys_write_all, %function
sys_write_all:
        mov     w9, w0                      // fd
        mov     x10, x1                     // buf
        mov     x11, x2                     // remaining
1:
        cbz     x11, 3f
        mov     w0, w9
        mov     x1, x10
        mov     x2, x11
        mov     x16, #D_SYS_write
        svc     #0x80
        b.cc    4f
        neg     x0, x0
4:
        cmn     x0, #4                      // EINTR
        b.eq    1b
        cmp     x0, #0
        b.le    2f                          // error (or 0): return x0
        add     x10, x10, x0
        sub     x11, x11, x0
        b       1b
3:
        mov     x0, #0
2:
        ret

// ----------------------------------------------------------------------------
// uint64 sys_clock_ns(void)
// CLOCK_MONOTONIC nanoseconds. libSystem's clock_gettime (no raw syscall).
// ----------------------------------------------------------------------------
        .type sys_clock_ns, %function
sys_clock_ns:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        mov     x0, #D_CLOCK_MONOTONIC
        add     x1, sp, #16                 // struct timespec
        bl      _clock_gettime
        ldp     x9, x10, [sp, #16]
        movz    x11, #0xCA00
        movk    x11, #0x3B9A, lsl #16       // 1000000000
        madd    x0, x9, x11, x10
        ldp     x29, x30, [sp], #32
        ret

// ----------------------------------------------------------------------------
// void sys_exit_group(int code)            Does not return.
// ----------------------------------------------------------------------------
        .type sys_exit_group, %function
sys_exit_group:
        mov     x16, #D_SYS_exit
        svc     #0x80
        brk     #0

// ----------------------------------------------------------------------------
// uint64 str_len(const char *s)
// ----------------------------------------------------------------------------
        .type str_len, %function
str_len:
        mov     x9, x0
        mov     x0, #0
1:
        ldrb    w10, [x9, x0]
        cbz     w10, 2f
        add     x0, x0, #1
        b       1b
2:
        ret

// ----------------------------------------------------------------------------
// int str_eq(const char *a, const char *b) -> 1 if equal, 0 otherwise
// ----------------------------------------------------------------------------
        .type str_eq, %function
str_eq:
1:
        ldrb    w9, [x0]
        ldrb    w10, [x1]
        cmp     w9, w10
        b.ne    3f
        cbz     w9, 2f
        add     x0, x0, #1
        add     x1, x1, #1
        b       1b
2:
        mov     x0, #1
        ret
3:
        mov     x0, #0
        ret

// ----------------------------------------------------------------------------
// uint64 parse_u64(const char *s)
// ----------------------------------------------------------------------------
        .type parse_u64, %function
parse_u64:
        mov     x9, x0
        mov     x0, #0
        mov     x11, #10
1:
        ldrb    w10, [x9]
        sub     w10, w10, #'0'
        cmp     w10, #9
        b.hi    2f
        madd    x0, x0, x11, x10
        add     x9, x9, #1
        b       1b
2:
        ret

// ----------------------------------------------------------------------------
// float parse_f32(const char *s) -> s0
// Same FP64 operation sequence as x86 (unfused mul then add).
// ----------------------------------------------------------------------------
        .type parse_f32, %function
parse_f32:
        movi    d0, #0
        adrp    x10, .Lsc_d@PAGE
        add     x10, x10, .Lsc_d@PAGEOFF
        ldr     d1, [x10, #0]               // 10.0
        ldr     d4, [x10, #8]               // 0.1
        mov     w9, #0
        ldrb    w11, [x0]
        cmp     w11, #'-'
        b.ne    1f
        mov     w9, #1
        add     x0, x0, #1
1:
        ldrb    w11, [x0]
        sub     w11, w11, #'0'
        cmp     w11, #9
        b.hi    2f
        fmul    d0, d0, d1
        scvtf   d2, w11
        fadd    d0, d0, d2
        add     x0, x0, #1
        b       1b
2:
        ldrb    w11, [x0]
        cmp     w11, #'.'
        b.ne    4f
        add     x0, x0, #1
        fmov    d3, d4
3:
        ldrb    w11, [x0]
        sub     w11, w11, #'0'
        cmp     w11, #9
        b.hi    4f
        scvtf   d2, w11
        fmul    d2, d2, d3
        fadd    d0, d0, d2
        fmul    d3, d3, d4
        add     x0, x0, #1
        b       3b
4:
        cbz     w9, 5f
        fneg    d0, d0
5:
        fcvt    s0, d0
        ret

// ----------------------------------------------------------------------------
// void write_cstr(int fd, const char *s)
// ----------------------------------------------------------------------------
        .type write_cstr, %function
write_cstr:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     w19, w0
        mov     x20, x1
        mov     x0, x1
        bl      str_len
        mov     x2, x0
        mov     w0, w19
        mov     x1, x20
        bl      sys_write_all
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ----------------------------------------------------------------------------
// void write_u64(int fd, uint64 val)
// ----------------------------------------------------------------------------
        .type write_u64, %function
write_u64:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        add     x9, sp, #47
        mov     x10, x9
        mov     x11, #10
        cbnz    x1, 1f
        mov     w12, #'0'
        strb    w12, [x10, #-1]!
        b       2f
1:
        udiv    x12, x1, x11
        msub    x13, x12, x11, x1
        add     w13, w13, #'0'
        strb    w13, [x10, #-1]!
        mov     x1, x12
        cbnz    x1, 1b
2:
        sub     x2, x9, x10
        mov     x1, x10
        bl      sys_write_all
        ldp     x29, x30, [sp], #48
        ret

// ----------------------------------------------------------------------------
// void write_f64_2dp(int fd, double val)
// ----------------------------------------------------------------------------
        .type write_f64_2dp, %function
write_f64_2dp:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     w19, w0
        adrp    x9, .Lsc_d@PAGE
        add     x9, x9, .Lsc_d@PAGEOFF
        ldr     d1, [x9, #16]               // 100.0
        ldr     d2, [x9, #24]               // 0.5
        fmul    d0, d0, d1
        fadd    d0, d0, d2
        fcvtzs  x0, d0
        adds    xzr, x0, #1
        cinc    x0, x0, vs
        cmp     x0, #0
        csel    x0, xzr, x0, lt
        mov     x10, #100
        udiv    x1, x0, x10
        msub    x20, x1, x10, x0
        mov     w0, w19
        bl      write_u64
        mov     w9, #'.'
        strb    w9, [sp, #32]
        mov     x10, #10
        udiv    x11, x20, x10
        msub    x12, x11, x10, x20
        add     w11, w11, #'0'
        add     w12, w12, #'0'
        strb    w11, [sp, #33]
        strb    w12, [sp, #34]
        mov     w0, w19
        add     x1, sp, #32
        mov     x2, #3
        bl      sys_write_all
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

        .section __TEXT,__const
        .balign 16
.Lsc_d:
        .quad   0x4024000000000000          // 10.0
        .quad   0x3FB999999999999A          // 0.1
        .quad   0x4059000000000000          // 100.0
        .quad   0x3FE0000000000000          // 0.5
