package main

import (
	"io"
	"io/fs"
	"os"
	"runtime"
)

// cgroupRoot holds the cgroup quota files read by usableCPUs.
const cgroupRoot = "/sys/fs/cgroup"

// cpuCount returns the CPU count used for -t when THREADS is 0 (a variable so
// tests can replace it).
var cpuCount = func() int { return usableCPUs(os.DirFS(cgroupRoot), runtime.NumCPU()) }

// usableCPUs is the AArch64 engine's rule (aarch64/threads.s, tp_usable_cpus):
// min(CPUs in the affinity mask, cgroup CPU quota), at least 1. affinity is
// runtime.NumCPU(), which on Linux counts the affinity mask; 0 = unknown.
func usableCPUs(root fs.FS, affinity int) int {
	n := affinity
	if lim := cgroupCPULimit(root); lim > 0 && (n <= 0 || lim < n) {
		n = lim
	}
	if n <= 0 {
		n = 32
	}
	return n
}

// cgroupCPULimit reads the CPU quota under root (the cgroup mount):
// cpu.max (v2: "max <period>" = no limit, "<quota> <period>") and
// cpu/cpu.cfs_quota_us with cpu/cpu.cfs_period_us (v1: -1 = no limit).
// The limit is ceil(quota / period); with both readable, the smaller one.
// Unreadable or malformed files and a zero quota or period mean no limit
// (0).
func cgroupCPULimit(root fs.FS) int {
	limit := 0
	take := func(q, p uint64) {
		if q == 0 || p == 0 {
			return
		}
		if l := int((q + p - 1) / p); l > 0 && (limit == 0 || l < limit) {
			limit = l
		}
	}
	if b, ok := readHead(root, "cpu.max"); ok && b[0] != 'm' {
		if q, rest, ok := leadingUint(b); ok && len(rest) > 0 && rest[0] == ' ' {
			if p, _, ok := leadingUint(rest[1:]); ok {
				take(q, p)
			}
		}
	}
	if b, ok := readHead(root, "cpu/cpu.cfs_quota_us"); ok {
		if q, _, ok := leadingUint(b); ok {
			if b, ok := readHead(root, "cpu/cpu.cfs_period_us"); ok {
				if p, _, ok := leadingUint(b); ok {
					take(q, p)
				}
			}
		}
	}
	return limit
}

// readHead returns the first 63 bytes of a file (what the engine reads);
// false if it cannot be read or is empty.
func readHead(root fs.FS, name string) ([]byte, bool) {
	f, err := root.Open(name)
	if err != nil {
		return nil, false
	}
	defer f.Close()
	b := make([]byte, 63)
	n, err := io.ReadFull(f, b)
	if n == 0 || (err != nil && err != io.ErrUnexpectedEOF && err != io.EOF) {
		return nil, false
	}
	return b[:n], true
}

// leadingUint parses 1 to 19 leading decimal digits.
func leadingUint(b []byte) (uint64, []byte, bool) {
	var v uint64
	i := 0
	for i < len(b) && b[i] >= '0' && b[i] <= '9' {
		if i == 19 {
			return 0, b, false
		}
		v = v*10 + uint64(b[i]-'0')
		i++
	}
	return v, b[i:], i > 0
}
