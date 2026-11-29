package main

// Integration test against the real asm-llm engine and a synthetic model
// (aarch64/tests/gen_synth_model.py). Either engine works: the AArch64 port
// or the x86-64 build. Skipped when the engine binary, the model or the
// needed qemu runner is missing.
//
//   ASMLLM_ENGINE  engine binary   (default ../build/a64/asm-llm)
//   ASMLLM_MODEL   synthetic model (default ../build/golden-e2e/models/synth-s1-v2.asmbin,
//                  then ../build/synth/synth-s1-v2.asmbin)
//   ENGINE_RUN     runner prefix   (default: none when the engine's ELF machine
//                  matches the host, else "qemu-aarch64 -cpu max" or
//                  "qemu-x86_64 -cpu max")

import (
	"bufio"
	"bytes"
	"context"
	"debug/elf"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"
)

type itEnv struct {
	run    []string
	engine string
	model  string
}

func integrationEnv(t *testing.T) itEnv {
	t.Helper()
	if testing.Short() {
		t.Skip("integration test skipped in -short mode")
	}
	e := itEnv{engine: os.Getenv("ASMLLM_ENGINE"), model: os.Getenv("ASMLLM_MODEL")}
	if e.engine == "" {
		e.engine = "../build/a64/asm-llm"
	}
	if e.model == "" {
		for _, m := range []string{"../build/golden-e2e/models/synth-s1-v2.asmbin", "../build/synth/synth-s1-v2.asmbin"} {
			if _, err := os.Stat(m); err == nil {
				e.model = m
				break
			}
		}
	}
	for _, p := range []string{e.engine, e.model} {
		if p == "" {
			t.Skip("no synthetic model (make test-worker-a64 or gen_synth_model.py --out build/synth)")
		}
		if _, err := os.Stat(p); err != nil {
			t.Skipf("%s not found", p)
		}
	}
	e.engine, _ = filepath.Abs(e.engine)
	e.model, _ = filepath.Abs(e.model)
	run, ok := os.LookupEnv("ENGINE_RUN")
	if !ok && runtime.GOOS != "linux" {
		t.Skip("the engine is a Linux binary; set ENGINE_RUN to a runner that can execute it")
	}
	if !ok {
		run = defaultRunner(t, e.engine)
	}
	e.run = strings.Fields(run)
	if len(e.run) > 0 {
		if _, err := exec.LookPath(e.run[0]); err != nil {
			t.Skipf("runner %s not found", e.run[0])
		}
	}
	return e
}

// defaultRunner picks a qemu user-mode runner when the engine binary is for
// another architecture than the host.
func defaultRunner(t *testing.T, engine string) string {
	t.Helper()
	f, err := elf.Open(engine)
	if err != nil {
		t.Fatalf("%s: %v", engine, err)
	}
	defer f.Close()
	switch {
	case f.Machine == elf.EM_AARCH64 && runtime.GOARCH != "arm64":
		return "qemu-aarch64 -cpu max"
	case f.Machine == elf.EM_X86_64 && runtime.GOARCH != "amd64":
		return "qemu-x86_64 -cpu max"
	}
	return ""
}

var genTokensRe = regexp.MustCompile(`(?m)^GEN_TOKENS:([0-9,]*)$`)
var promptTokensRe = regexp.MustCompile(`(?m)^PROMPT_TOKENS:([0-9,]*)$`)

// cli runs the engine's own single-shot CLI -> (stdout without the trailing
// newline, prompt token count, generated token count).
func (e itEnv) cli(t *testing.T, args ...string) (string, int, int) {
	t.Helper()
	argv := append(append([]string{}, e.run...), e.engine, "-m", e.model, "-t", "2", "--print-tokens")
	argv = append(argv, args...)
	cmd := exec.Command(argv[0], argv[1:]...)
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	if err := cmd.Run(); err != nil {
		t.Fatalf("CLI %v: %v\n%s", args, err, stderr.String())
	}
	count := func(re *regexp.Regexp) int {
		m := re.FindStringSubmatch(stderr.String())
		if m == nil || m[1] == "" {
			return 0
		}
		return strings.Count(m[1], ",") + 1
	}
	return strings.TrimSuffix(stdout.String(), "\n"), count(promptTokensRe), count(genTokensRe)
}

func startReal(t *testing.T, e itEnv, ctxLen int) (*Supervisor, *Server, *httptest.Server) {
	t.Helper()
	cfg := testConfig()
	cfg.CtxLen = ctxLen
	cfg.RequestTimeout = 5 * time.Minute
	cfg.MaxBodyBytes = 1 << 20
	cfg.MaxMessages = 64
	argv := append(append([]string{}, e.run...), e.engine, "-m", e.model, "-c", strconv.Itoa(ctxLen), "-t", "2", "--worker")
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	sup := NewSupervisor(SupervisorConfig{Argv: argv, StartupTimeout: time.Minute, CancelTimeout: 30 * time.Second,
		StopTimeout: 10 * time.Second, BackoffMin: 100 * time.Millisecond, BackoffMax: time.Second,
		StableAfter: time.Minute}, NewReaper(false), log)
	go sup.Run()
	srv := NewServer(cfg, sup, log)
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(func() {
		ts.Close()
		sup.Stop()
	})
	deadline := time.Now().Add(time.Minute)
	for !sup.Ready() {
		if time.Now().After(deadline) {
			t.Fatal("engine not ready within a minute")
		}
		time.Sleep(20 * time.Millisecond)
	}
	return sup, srv, ts
}

func chatContent(t *testing.T, m map[string]any) (string, string) {
	t.Helper()
	ch := m["choices"].([]any)[0].(map[string]any)
	return ch["message"].(map[string]any)["content"].(string), ch["finish_reason"].(string)
}

func TestIntegrationEngine(t *testing.T) {
	e := integrationEnv(t)
	sup, srv, ts := startReal(t, e, 512)

	// 1. greedy, non-streaming == CLI -p (same template, same tokens)
	want, wantPrompt, wantGen := e.cli(t, "-p", "Hello!", "-n", "12")
	resp, m := post(t, ts, `{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":12}`)
	if resp.StatusCode != 200 {
		t.Fatalf("status %d %v", resp.StatusCode, m)
	}
	got, finish := chatContent(t, m)
	if got != validUTF8([]byte(want)) {
		t.Fatalf("content %q\nCLI     %q", got, want)
	}
	u := m["usage"].(map[string]any)
	if int(u["prompt_tokens"].(float64)) != wantPrompt || int(u["completion_tokens"].(float64)) != wantGen {
		t.Fatalf("usage %v, CLI prompt %d gen %d", u, wantPrompt, wantGen)
	}
	if (wantGen == 12) != (finish == "length") {
		t.Fatalf("finish %q with %d tokens", finish, wantGen)
	}

	// 2. seeded sampling, streaming == CLI --temp/--topp/--seed
	want, _, _ = e.cli(t, "-p", "Write a short poem about the sea.", "-n", "20", "--temp", "0.8", "--topp", "0.9", "--seed", "5")
	r2, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(
		`{"messages":[{"role":"user","content":"Write a short poem about the sea."}],"max_tokens":20,
		  "temperature":0.8,"top_p":0.9,"seed":5,"stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	var sb strings.Builder
	for _, ev := range readSSE(t, r2.Body) {
		if ev == "[DONE]" {
			continue
		}
		var c map[string]any
		json.Unmarshal([]byte(ev), &c)
		if ch := c["choices"].([]any); len(ch) > 0 {
			if s, ok := ch[0].(map[string]any)["delta"].(map[string]any)["content"].(string); ok {
				sb.WriteString(s)
			}
		}
	}
	r2.Body.Close()
	if sb.String() != validUTF8([]byte(want)) {
		t.Fatalf("stream %q\nCLI    %q", sb.String(), want)
	}

	// 3. thinking on == CLI --think
	want, _, _ = e.cli(t, "-p", "What is 17 * 23?", "-n", "10", "--think")
	_, m = post(t, ts, `{"messages":[{"role":"user","content":"What is 17 * 23?"}],"max_tokens":10,"think":true}`)
	if got, _ := chatContent(t, m); got != validUTF8([]byte(want)) {
		t.Fatalf("think %q\nCLI   %q", got, want)
	}

	// 4. multi-turn with a system message is accepted and generates
	resp, m = post(t, ts, `{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"},
		{"role":"assistant","content":"<think>\nx\n</think>\n\nHello."},{"role":"user","content":"Как дела?"}],"max_tokens":8}`)
	if resp.StatusCode != 200 {
		t.Fatalf("multi-turn: %d %v", resp.StatusCode, m)
	}

	// 5. prompt longer than the context -> 400 context_length_exceeded
	long := strings.Repeat("abc ", 400)
	resp, m = post(t, ts, `{"messages":[{"role":"user","content":"`+long+`"}],"max_tokens":4}`)
	if resp.StatusCode != 400 || errCode(m) != "context_length_exceeded" {
		t.Fatalf("long prompt: %d %v", resp.StatusCode, m)
	}

	// 6. client disconnect mid-stream cancels the engine request (acknowledged, no restart)
	ctx, cancel := context.WithCancel(context.Background())
	req, _ := http.NewRequestWithContext(ctx, "POST", ts.URL+"/v1/chat/completions", strings.NewReader(
		`{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":8000,"temperature":1.0,"seed":1,"stream":true}`))
	r3, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	br := bufio.NewReader(r3.Body)
	for i := 0; i < 3; i++ { // role chunk + a couple of tokens
		if _, err := br.ReadString('\n'); err != nil {
			break
		}
	}
	cancel()
	r3.Body.Close()
	deadline := time.Now().Add(time.Minute)
	for srv.queue.InFlight() != 0 && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if srv.queue.InFlight() != 0 {
		t.Fatal("engine still busy after the client left")
	}
	var mb strings.Builder
	srv.metrics.Write(&mb)
	if !strings.Contains(mb.String(), "asmllm_cancelled_total 1") {
		t.Fatalf("cancel not recorded:\n%s", mb.String())
	}
	if sup.Restarts() != 0 {
		t.Fatalf("engine restarted %d times", sup.Restarts())
	}
	want, _, _ = e.cli(t, "-p", "Hello!", "-n", "12")
	_, m = post(t, ts, `{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":12}`)
	if got, _ := chatContent(t, m); got != validUTF8([]byte(want)) {
		t.Fatalf("after cancel %q\nCLI          %q", got, want)
	}

	// 7. engine killed from outside -> restarted, readiness recovers
	sup.mu.Lock()
	p := sup.cur
	sup.mu.Unlock()
	p.kill()
	deadline = time.Now().Add(time.Minute)
	for (sup.Restarts() < 1 || !sup.Ready()) && time.Now().Before(deadline) {
		time.Sleep(20 * time.Millisecond)
	}
	if sup.Restarts() < 1 || !sup.Ready() {
		t.Fatal("engine not restarted after kill")
	}
	if resp, m = post(t, ts, `{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":3}`); resp.StatusCode != 200 {
		t.Fatalf("after restart: %d %v", resp.StatusCode, m)
	}
}
