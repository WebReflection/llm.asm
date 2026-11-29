package main

import (
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"testing/fstest"
)

func cgFS(files map[string]string) fstest.MapFS {
	m := fstest.MapFS{}
	for k, v := range files {
		m[k] = &fstest.MapFile{Data: []byte(v)}
	}
	return m
}

func TestCgroupCPULimit(t *testing.T) {
	const q, p = "cpu/cpu.cfs_quota_us", "cpu/cpu.cfs_period_us"
	for _, c := range []struct {
		name  string
		files map[string]string
		want  int
	}{
		{"missing", nil, 0},
		{"v2-max", map[string]string{"cpu.max": "max 100000\n"}, 0},
		{"v2-whole", map[string]string{"cpu.max": "200000 100000\n"}, 2},
		{"v2-one", map[string]string{"cpu.max": "100000 100000\n"}, 1},
		{"v2-frac", map[string]string{"cpu.max": "150000 100000\n"}, 2},
		{"v2-small", map[string]string{"cpu.max": "1000 100000\n"}, 1},
		{"v2-frac-big", map[string]string{"cpu.max": "1250000 100000\n"}, 13},
		{"v2-period", map[string]string{"cpu.max": "50000 25000\n"}, 2},
		{"v2-garbage", map[string]string{"cpu.max": "x 100000\n"}, 0},
		{"v2-nospace", map[string]string{"cpu.max": "150000\n"}, 0},
		{"v2-zero-quota", map[string]string{"cpu.max": "0 100000\n"}, 0},
		{"v2-zero-period", map[string]string{"cpu.max": "100000 0\n"}, 0},
		{"v2-empty", map[string]string{"cpu.max": ""}, 0},
		{"v2-20-digits", map[string]string{"cpu.max": "10000000000000000000 100000\n"}, 0},
		{"v1-unlimited", map[string]string{q: "-1\n", p: "100000\n"}, 0},
		{"v1-whole", map[string]string{q: "300000\n", p: "100000\n"}, 3},
		{"v1-frac", map[string]string{q: "250000\n", p: "100000\n"}, 3},
		{"v1-no-period", map[string]string{q: "300000\n"}, 0},
		{"v1-no-quota", map[string]string{p: "100000\n"}, 0},
		{"v1-zero-period", map[string]string{q: "300000\n", p: "0\n"}, 0},
		{"both-v1-smaller", map[string]string{"cpu.max": "400000 100000\n", q: "100000\n", p: "100000\n"}, 1},
		{"both-v2-smaller", map[string]string{"cpu.max": "150000 100000\n", q: "900000\n", p: "100000\n"}, 2},
		{"v2-max-v1", map[string]string{"cpu.max": "max 100000\n", q: "200000\n", p: "100000\n"}, 2},
	} {
		if got := cgroupCPULimit(cgFS(c.files)); got != c.want {
			t.Errorf("%s: limit %d, want %d", c.name, got, c.want)
		}
	}
}

func TestUsableCPUs(t *testing.T) {
	quota := cgFS(map[string]string{"cpu.max": "250000 100000\n"}) // 3 CPUs
	none := cgFS(nil)
	for _, c := range []struct {
		root     fstest.MapFS
		affinity int
		want     int
	}{
		{none, 8, 8},
		{quota, 8, 3},
		{quota, 2, 2},
		{quota, 0, 3},
		{none, 0, 32},
		{none, 128, 128}, // engineArgv clamps to 64
	} {
		if got := usableCPUs(c.root, c.affinity); got != c.want {
			t.Errorf("usableCPUs(affinity %d) = %d, want %d", c.affinity, got, c.want)
		}
	}
}

// A real directory as the root, as the server reads /sys/fs/cgroup.
func TestUsableCPUsDir(t *testing.T) {
	dir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dir, "cpu"), 0o755); err != nil {
		t.Fatal(err)
	}
	os.WriteFile(filepath.Join(dir, "cpu", "cpu.cfs_quota_us"), []byte("150000\n"), 0o644)
	os.WriteFile(filepath.Join(dir, "cpu", "cpu.cfs_period_us"), []byte("100000\n"), 0o644)
	if got := usableCPUs(os.DirFS(dir), 16); got != 2 {
		t.Fatalf("got %d, want 2", got)
	}
	if got := usableCPUs(os.DirFS(filepath.Join(dir, "absent")), 16); got != 16 {
		t.Fatalf("missing root: got %d, want 16", got)
	}
}

func TestEngineArgvThreads(t *testing.T) {
	old := cpuCount
	defer func() { cpuCount = old }()
	c := Config{EnginePath: "/asm-llm", ModelPath: "/m", CtxLen: 2048}
	for _, n := range []struct{ cpus, want int }{{3, 3}, {64, 64}, {96, 64}, {1, 1}} {
		cpuCount = func() int { return n.cpus }
		if a := strings.Join(engineArgv(c), " "); !strings.Contains(a, " -t "+strconv.Itoa(n.want)+" --worker") {
			t.Errorf("cpus %d: argv %q", n.cpus, a)
		}
	}
	cpuCount = func() int { return 3 }
	c.Threads = 16
	if a := strings.Join(engineArgv(c), " "); !strings.Contains(a, " -t 16 --worker") {
		t.Errorf("THREADS=16: argv %q", a)
	}
	// the default path really consults the quota files of this host
	if got := old(); got < 1 || got > max(runtime.NumCPU(), 1) {
		t.Errorf("cpuCount() = %d, NumCPU %d", got, runtime.NumCPU())
	}
}
