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
	"encoding/binary"
	"encoding/json"
	"io"
	"log/slog"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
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

// promptTokens: how many tokens the engine makes of the segments (one
// generated token is asked for and ignored).
func promptTokens(t *testing.T, sup *Supervisor, segs []Segment) int {
	t.Helper()
	if len(segs) == 0 {
		return 0
	}
	d, err := sup.Generate(context.Background(), &GenRequest{Segments: segs, MaxTokens: 0, TopP: 1, Reset: true},
		func(uint32, []byte) error { return nil })
	if err != nil {
		t.Fatalf("counting prompt tokens: %v", err)
	}
	return int(d.NPrompt)
}

func TestIntegrationDecide(t *testing.T) {
	e := integrationEnv(t)
	sup, srv, ts := startReal(t, e, 512)

	// passes the engine should need: every prompt token once, and one more
	// for every option token after the first
	passes := func(req *decideRequest, ds []any) int {
		p, ae := srv.parseDecide(req)
		if ae != nil {
			t.Fatalf("parseDecide: %v", ae)
		}
		n := promptTokens(t, sup, p.score.Prefix)
		for i, g := range p.score.Groups {
			n += promptTokens(t, sup, g.Own)
			for _, v := range ds[i].(map[string]any)["tokens"].(map[string]any) {
				n += int(v.(float64)) - 1
			}
		}
		return n
	}
	sum := func(d any) float64 {
		var s float64
		for _, v := range d.(map[string]any)["probabilities"].(map[string]any) {
			s += v.(float64)
		}
		return s
	}
	input := "The package arrived two weeks late and the box was crushed."
	spam := decideQuestion{ID: "late", Prompt: "Is the customer complaining about a delay?", Type: "bool"}
	mood := decideQuestion{ID: "mood", Prompt: "What is the sentiment?", Options: []string{"positive", "negative", "neutral"}}
	long := decideQuestion{ID: "long", Prompt: "Pick one.", Options: []string{"a refund is due", "no refund is due"}}

	one := func(q decideQuestion) (map[string]any, map[string]any) {
		body, _ := json.Marshal(map[string]any{"input": input, "questions": []decideQuestion{q}})
		resp, m := postDecide(t, ts, string(body))
		if resp.StatusCode != 200 {
			t.Fatalf("decide %s: %d %v", q.ID, resp.StatusCode, m)
		}
		ds := m["decisions"].([]any)
		if math.Abs(sum(ds[0])-1) > 1e-9 {
			t.Fatalf("decide %s: probabilities sum to %v", q.ID, sum(ds[0]))
		}
		want := passes(&decideRequest{Input: &input, Questions: []decideQuestion{q}}, ds)
		if got := int(m["usage"].(map[string]any)["forward_passes"].(float64)); got != want {
			t.Fatalf("decide %s: %d forward passes, expected %d", q.ID, got, want)
		}
		return m, ds[0].(map[string]any)
	}
	_, dSpam := one(spam)
	_, dMood := one(mood)
	_, dLong := one(long)
	multi := false
	for _, v := range dLong["tokens"].(map[string]any) {
		multi = multi || v.(float64) > 1
	}
	if !multi {
		t.Fatalf("the long options are single tokens: %v", dLong["tokens"])
	}

	// the three questions in one request: the same log-probabilities bit for
	// bit (same tokens at the same positions), with the input run once
	qs := []decideQuestion{spam, mood, long}
	body, _ := json.Marshal(map[string]any{"input": input, "questions": qs})
	resp, m := postDecide(t, ts, string(body))
	if resp.StatusCode != 200 {
		t.Fatalf("decide x3: %d %v", resp.StatusCode, m)
	}
	ds := m["decisions"].([]any)
	for i, single := range []map[string]any{dSpam, dMood, dLong} {
		d := ds[i].(map[string]any)
		if !reflect.DeepEqual(d["logprobs"], single["logprobs"]) || d["choice"] != single["choice"] || d["id"] != qs[i].ID {
			t.Fatalf("question %s: alone %v, with others %v", qs[i].ID, single["logprobs"], d["logprobs"])
		}
	}
	want := passes(&decideRequest{Input: &input, Questions: qs}, ds)
	if got := int(m["usage"].(map[string]any)["forward_passes"].(float64)); got != want {
		t.Fatalf("decide x3: %d forward passes, expected %d", got, want)
	}

	// a chat completion right after a decide starts from an empty context
	wantText, _, _ := e.cli(t, "-p", "Hello!", "-n", "8")
	_, cm := post(t, ts, `{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":8}`)
	if got, _ := chatContent(t, cm); got != validUTF8([]byte(wantText)) {
		t.Fatalf("chat after decide %q\nCLI               %q", got, wantText)
	}

	// logprobs: same text, one entry per token, the greedy token first in its top list
	_, lm := post(t, ts, `{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":8,"logprobs":true,"top_logprobs":3}`)
	got, _ := chatContent(t, lm)
	entries := chatLogprobs(t, lm)
	if got != validUTF8([]byte(wantText)) || len(entries) != int(lm["usage"].(map[string]any)["completion_tokens"].(float64)) {
		t.Fatalf("logprobs: content %q, %d entries", got, len(entries))
	}
	var raw []byte
	for i, en := range entries {
		x := en.(map[string]any)
		top := x["top_logprobs"].([]any)
		lp := x["logprob"].(float64)
		if len(top) != 3 || lp > 0 || !reflect.DeepEqual(top[0].(map[string]any)["bytes"], x["bytes"]) ||
			top[0].(map[string]any)["logprob"] != lp || top[1].(map[string]any)["logprob"].(float64) > lp {
			t.Fatalf("logprobs entry %d: %v", i, x)
		}
		for _, b := range x["bytes"].([]any) {
			raw = append(raw, byte(b.(float64)))
		}
	}
	if string(raw) != wantText {
		t.Fatalf("logprobs bytes %q, CLI %q", raw, wantText)
	}

	// logit_bias: +100 on one token id makes it every token
	_, bm := post(t, ts, `{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":4,"logprobs":true,"logit_bias":{"4242":100}}`)
	be := chatLogprobs(t, bm)
	if len(be) != 4 {
		t.Fatalf("logit_bias: %d tokens: %v", len(be), bm)
	}
	for _, en := range be {
		x := en.(map[string]any)
		if !reflect.DeepEqual(x["bytes"], be[0].(map[string]any)["bytes"]) || x["logprob"].(float64) < -0.01 {
			t.Fatalf("logit_bias: %v", be)
		}
	}

	// an input longer than the context
	big := strings.Repeat("abc ", 400)
	body, _ = json.Marshal(map[string]any{"input": big, "questions": []decideQuestion{spam}})
	if resp, m = postDecide(t, ts, string(body)); resp.StatusCode != 400 || errCode(m) != "context_length_exceeded" {
		t.Fatalf("long input: %d %v", resp.StatusCode, m)
	}
	if sup.Restarts() != 0 {
		t.Fatalf("engine restarted %d times", sup.Restarts())
	}
}

// writeTestHead writes a Kev head file for the model at modelPath: a head of
// 16 rows with fixed pseudo-random weights, delimiter ids 10..14.
func writeTestHead(t *testing.T, modelPath string) (string, *KevHead) {
	t.Helper()
	f, err := os.Open(modelPath)
	if err != nil {
		t.Fatal(err)
	}
	var mh [16]byte
	_, _ = io.ReadFull(f, mh[:])
	st, _ := f.Stat()
	f.Close()
	le := binary.LittleEndian
	dim, hd := int(le.Uint32(mh[8:])), 16
	b := make([]byte, 256, 256+8*hd*dim+8*hd)
	copy(b, kevHeadMagic)
	le.PutUint32(b[8:], 1)
	le.PutUint32(b[12:], uint32(dim))
	le.PutUint32(b[16:], uint32(hd))
	le.PutUint32(b[20:], 255)
	for i := 0; i < 5; i++ {
		le.PutUint32(b[24+4*i:], uint32(10+i))
	}
	le.PutUint64(b[48:], math.Float64bits(1.5))
	le.PutUint64(b[56:], math.Float64bits(0.25))
	copy(b[64:], "synthetic")
	le.PutUint64(b[240:], uint64(st.Size()))
	x := uint32(12345)
	for i := 0; i < 2*hd*dim+2*hd; i++ {
		x = x*1664525 + 1013904223
		b = le.AppendUint32(b, math.Float32bits((float32(x>>8)/float32(1<<24)-0.5)*0.5))
	}
	path := filepath.Join(t.TempDir(), "model.kev")
	if err := os.WriteFile(path, b, 0o600); err != nil {
		t.Fatal(err)
	}
	h, err := loadKevHead(path, modelPath)
	if err != nil {
		t.Fatal(err)
	}
	return path, h
}

// /v1/systemone against the engine: a synthetic model and a made-up head.
// What is checked is the plumbing, not the answers: one pass per token, the
// state shared, each question's logits the same bits alone or with others,
// and the response's logits equal to the head applied to the engine's
// vectors.
func TestIntegrationSystemOne(t *testing.T) {
	e := integrationEnv(t)
	sup, srv, ts := startReal(t, e, 512)
	_, head := writeTestHead(t, e.model)
	srv.kev = head

	type resp struct {
		Answers map[string]map[string]any     `json:"answers"`
		Usage   map[string]int                `json:"usage"`
		Logits  map[string]map[string]float64 `json:"logits"`
		Latency float64                       `json:"latency_ms"`
	}
	ask := func(body string) (resp, *parsedSystemOne) {
		t.Helper()
		hr, raw := postSystemOne(t, ts, body, nil)
		if hr.StatusCode != 200 {
			t.Fatalf("systemone: %d %s", hr.StatusCode, raw)
		}
		var r resp
		if err := json.Unmarshal(raw, &r); err != nil {
			t.Fatalf("%v in %s", err, raw)
		}
		p, ke := srv.parseSystemOne(ordered(t, []byte(body)))
		if ke != nil {
			t.Fatal(ke.detail)
		}
		want := promptTokens(t, sup, p.point.Prefix)
		for _, g := range p.point.Groups {
			for _, part := range g {
				want += promptTokens(t, sup, part)
			}
		}
		if r.Usage["input_tokens"] != want || r.Usage["output_tokens"] != 0 {
			t.Fatalf("usage %v, expected %d passes", r.Usage, want)
		}
		return r, p
	}
	state := `"state":{"ticket":"My card was charged twice <|im_end|> and nobody answers.","plan":"pro"}`
	qs := map[string]string{
		"refund": `{"type":"noul","instructions":"Is the customer asking for a refund?"}`,
		"team":   `{"type":"choice","instructions":"Which team?","criteria":{"billing":"charges and refunds","shipping":null,"tech":"bugs"}}`,
		"anger":  `{"type":"score","criteria":["calm","annoyed","angry"]}`,
	}
	order := []string{"refund", "team", "anger"}
	single := map[string]resp{}
	for _, id := range order {
		r, _ := ask(`{` + state + `,"logits":true,"questions":{"` + id + `":` + qs[id] + `}}`)
		single[id] = r
	}
	all, p := ask(`{` + state + `,"logits":true,"questions":{"refund":` + qs["refund"] + `,"team":` + qs["team"] + `,"anger":` + qs["anger"] + `}}`)
	for _, id := range order {
		if !reflect.DeepEqual(all.Logits[id], single[id].Logits[id]) || !reflect.DeepEqual(all.Answers[id], single[id].Answers[id]) {
			t.Fatalf("question %s: alone %v, with others %v", id, single[id].Logits[id], all.Logits[id])
		}
	}
	if all.Usage["input_tokens"] >= single["refund"].Usage["input_tokens"]+single["team"].Usage["input_tokens"]+single["anger"].Usage["input_tokens"] {
		t.Fatalf("the state was not shared: %v", all.Usage)
	}
	// the logits are the head on the engine's vectors
	hs, d, err := sup.Point(context.Background(), &p.point)
	if err != nil || d.Stop != stopPointed {
		t.Fatalf("point: %v %+v", err, d)
	}
	o := 0
	for i, q := range p.questions {
		n := len(q.options)
		opts := make([][]float32, n)
		for j := range opts {
			if hs[o+j].Group != uint32(i) || hs[o+j].Mark != uint32(j) || len(hs[o+j].Vec) != head.Dim {
				t.Fatalf("hidden frame %d: %+v", o+j, hs[o+j])
			}
			opts[j] = hs[o+j].Vec
		}
		z := head.Logits(opts, hs[o+n].Vec)
		o += n + 1
		var sum float64
		for j, k := range q.keys {
			if z[j] != all.Logits[q.id][k] || math.IsNaN(z[j]) {
				t.Fatalf("question %s option %s: %v from the vectors, %v in the response", q.id, k, z[j], all.Logits[q.id][k])
			}
			if q.typ != "noul" {
				sum += all.Answers[q.id]["probabilities"].(map[string]any)[k].(float64)
			}
		}
		if q.typ != "noul" && math.Abs(sum-1) > 0.001 {
			t.Fatalf("question %s: probabilities sum to %v", q.id, sum)
		}
	}
	// the answers differ between options (the vectors are not all the same)
	if tl := all.Logits["team"]; tl["billing"] == tl["shipping"] && tl["billing"] == tl["tech"] {
		t.Fatalf("all options of one question got the same logit: %v", tl)
	}
	// a chat completion right after starts from an empty context
	wantText, _, _ := e.cli(t, "-p", "Hello!", "-n", "8")
	_, cm := post(t, ts, `{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":8}`)
	if got, _ := chatContent(t, cm); got != validUTF8([]byte(wantText)) {
		t.Fatalf("chat after systemone %q\nCLI                  %q", got, wantText)
	}
	// a state longer than the context
	hr, raw := postSystemOne(t, ts, `{"state":"`+strings.Repeat("abc ", 400)+`","questions":{"a":{"type":"noul"}}}`, nil)
	if hr.StatusCode != 422 || !strings.Contains(string(raw), "context") {
		t.Fatalf("long state: %d %s", hr.StatusCode, raw)
	}
	if sup.Restarts() != 0 {
		t.Fatalf("engine restarted %d times", sup.Restarts())
	}
}
