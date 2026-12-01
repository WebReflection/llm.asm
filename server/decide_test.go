package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
	"time"
)

func postDecide(t *testing.T, ts *httptest.Server, body string) (*http.Response, map[string]any) {
	t.Helper()
	resp, err := http.Post(ts.URL+"/v1/decide", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatalf("non-JSON body (%d): %q", resp.StatusCode, raw)
	}
	return resp, m
}

func TestDecideValidation(t *testing.T) {
	_, ts := newTestServer(t, newFake(), nil)
	q := `"questions":[{"id":"q1","prompt":"Spam?","type":"bool"}]`
	in := `"input":"hello"`
	many := func(n int, item string) string { return strings.TrimSuffix(strings.Repeat(item+",", n), ",") }
	cases := []struct {
		name, body string
		status     int
		code       string
	}{
		{"not json", `{`, 400, "invalid_json"},
		{"no input", `{` + q + `}`, 400, "invalid_value"},
		{"empty input", `{"input":"",` + q + `}`, 400, "invalid_value"},
		{"input and messages", `{` + in + `,"messages":[{"role":"user","content":"x"}],` + q + `}`, 400, "invalid_value"},
		{"last message not user", `{"messages":[{"role":"assistant","content":"x"}],` + q + `}`, 400, "invalid_value"},
		{"bad role", `{"messages":[{"role":"tool","content":"x"}],` + q + `}`, 400, "invalid_value"},
		{"other model", `{"model":"gpt-4",` + in + `,` + q + `}`, 404, "model_not_found"},
		{"no questions", `{` + in + `}`, 400, "invalid_value"},
		{"empty questions", `{` + in + `,"questions":[]}`, 400, "invalid_value"},
		{"65 questions", `{` + in + `,"questions":[` + many(65, `{"type":"bool"}`) + `]}`, 400, "invalid_value"},
		{"one option", `{` + in + `,"questions":[{"options":["a"]}]}`, 400, "invalid_value"},
		{"no options", `{` + in + `,"questions":[{"prompt":"x"}]}`, 400, "invalid_value"},
		{"65 options", `{` + in + `,"questions":[{"options":[` + many(65, `"a"`) + `]}]}`, 400, "invalid_value"},
		{"empty option", `{` + in + `,"questions":[{"options":["a",""]}]}`, 400, "invalid_value"},
		{"long option", `{` + in + `,"questions":[{"options":["a","` + strings.Repeat("b", 257) + `"]}]}`, 400, "invalid_value"},
		{"option twice", `{` + in + `,"questions":[{"options":["a","b","a"]}]}`, 400, "invalid_value"},
		{"bool with options", `{` + in + `,"questions":[{"type":"bool","options":["a","b"]}]}`, 400, "invalid_value"},
		{"unknown type", `{` + in + `,"questions":[{"type":"number","options":["a","b"]}]}`, 400, "invalid_value"},
		{"id twice", `{` + in + `,"questions":[{"id":"a","type":"bool"},{"id":"a","type":"bool"}]}`, 400, "invalid_value"},
		{"default id clashes", `{` + in + `,"questions":[{"id":"q2","type":"bool"},{"type":"bool"}]}`, 400, "invalid_value"},
		{"too large", `{"input":"` + strings.Repeat("a", 5000) + `",` + q + `}`, 413, "body_too_large"},
	}
	for _, c := range cases {
		resp, m := postDecide(t, ts, c.body)
		if resp.StatusCode != c.status || errCode(m) != c.code {
			t.Errorf("%s: got %d %q, want %d %q (%v)", c.name, resp.StatusCode, errCode(m), c.status, c.code, m)
		}
	}
	resp, err := http.Get(ts.URL + "/v1/decide")
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != 405 || resp.Header.Get("Allow") != "POST" {
		t.Fatalf("GET /v1/decide: %d", resp.StatusCode)
	}
}

// segText joins the request's segments for comparison: text as it is, ids as <n>.
func segString(segs []Segment) string {
	var b strings.Builder
	for _, s := range segs {
		switch s.Kind {
		case segTokens:
			for _, t := range s.Tokens {
				switch t {
				case tokImStart:
					b.WriteString("<s>")
				case tokImEnd:
					b.WriteString("<e>")
				case tokNL:
					b.WriteString("\n")
				case tokNL2:
					b.WriteString("\n\n")
				case tokThinkStart:
					b.WriteString("<think>")
				case tokThinkEnd:
					b.WriteString("</think>")
				case tokSystem:
					b.WriteString("system")
				case tokUser:
					b.WriteString("user")
				case tokAssistant:
					b.WriteString("assistant")
				default:
					b.WriteString("<?>")
				}
			}
		default:
			b.Write(s.Text)
		}
	}
	return b.String()
}

func TestDecidePrompt(t *testing.T) {
	f := newFake()
	_, ts := newTestServer(t, f, nil)
	const tail = "<e>\n<s>assistant\n<think>\n\n</think>\n\n"

	// one question: the whole prompt is the prefix, the group adds nothing
	resp, m := postDecide(t, ts, `{"input":"Buy now!!!","questions":[{"id":"spam","prompt":"Is this spam?","type":"bool"}]}`)
	if resp.StatusCode != 200 {
		t.Fatalf("%d %v", resp.StatusCode, m)
	}
	r := f.lastScore
	want := "<s>user\n\"Buy now!!!\"\n\nIs this spam? Answer with exactly one word: yes or no." + tail
	if got := segString(r.Prefix); got != want {
		t.Fatalf("prefix\n%q\nwant\n%q", got, want)
	}
	if len(r.Groups) != 1 || len(r.Groups[0].Own) != 0 || r.Think {
		t.Fatalf("groups %+v", r.Groups)
	}
	if c := r.Groups[0].Cands; len(c) != 2 || segString(c[0]) != "yes" || segString(c[1]) != "no" {
		t.Fatalf("candidates %+v", c)
	}

	// several questions over messages with their own system message: the
	// prefix ends with the input, every question brings its own tail
	postDecide(t, ts, `{"messages":[{"role":"system","content":"Rules."},{"role":"user","content":"Earlier"},
		{"role":"assistant","content":"<think>x</think>\n\nOk."},{"role":"user","content":"The ticket text"}],
		"questions":[{"prompt":"Urgent?","type":"bool"},
		             {"id":"team","prompt":"Which team?","options":["billing","support","sales"]},
		             {"id":"bare","options":["Positive","Negative"]},
		             {"id":"phrases","prompt":"What next?","options":["send a refund","ask for details","close"]}]}`)
	r = f.lastScore
	want = "<s>system\nRules.<e>\n<s>user\nEarlier<e>\n<s>assistant\nOk.<e>\n<s>user\n\"The ticket text"
	if got := segString(r.Prefix); got != want {
		t.Fatalf("prefix\n%q\nwant\n%q", got, want)
	}
	owns := []string{
		"\"\n\nUrgent? Answer with exactly one word: yes or no." + tail,
		"\"\n\nWhich team? Answer with exactly one word: billing, support or sales." + tail,
		"\"\n\nAnswer with exactly one word: Positive or Negative." + tail,
		"\"\n\nWhat next? Answer with exactly one of these: send a refund, ask for details or close." + tail,
	}
	if len(r.Groups) != 4 {
		t.Fatalf("groups %+v", r.Groups)
	}
	for i, g := range r.Groups {
		if got := segString(g.Own); got != owns[i] {
			t.Fatalf("group %d\n%q\nwant\n%q", i, got, owns[i])
		}
	}
	if c := r.Groups[1].Cands; len(c) != 3 || segString(c[2]) != "sales" {
		t.Fatalf("candidates %+v", c)
	}
}

func TestDecideResponse(t *testing.T) {
	f := newFake()
	// question 0: yes -0.5, no -2.5; question 1: a -3, b -1, c -2
	lps := [][]float64{{-0.5, -2.5}, {-3, -1, -2}}
	f.scores = func(g, c int) float64 { return lps[g][c] }
	_, ts := newTestServer(t, f, nil)
	resp, m := postDecide(t, ts, `{"model":"qwen3-0.6b","input":"x","questions":[{"id":"first","type":"bool"},{"options":["a","b","c"]}]}`)
	if resp.StatusCode != 200 || m["object"] != "decision" || m["model"] != "qwen3-0.6b" ||
		!strings.HasPrefix(m["id"].(string), "decide-") {
		t.Fatalf("%d %v", resp.StatusCode, m)
	}
	ds := m["decisions"].([]any)
	if len(ds) != 2 {
		t.Fatalf("decisions %v", ds)
	}
	d0, d1 := ds[0].(map[string]any), ds[1].(map[string]any)
	if d0["id"] != "first" || d0["choice"] != "yes" || d0["index"] != 0.0 || d1["id"] != "q2" || d1["choice"] != "b" || d1["index"] != 1.0 {
		t.Fatalf("choices %v %v", d0, d1)
	}
	near := func(a any, b float64) bool { return math.Abs(a.(float64)-b) < 1e-12 }
	p0 := d0["probabilities"].(map[string]any)
	z := math.Exp(-0.5) + math.Exp(-2.5)
	if !near(p0["yes"], math.Exp(-0.5)/z) || !near(p0["no"], math.Exp(-2.5)/z) || !near(d0["option_mass"], z) {
		t.Fatalf("probabilities %v mass %v", p0, d0["option_mass"])
	}
	if l := d0["logprobs"].(map[string]any); l["yes"] != -0.5 || l["no"] != -2.5 {
		t.Fatalf("logprobs %v", l)
	}
	if tk := d1["tokens"].(map[string]any); tk["a"] != 1.0 || len(tk) != 3 {
		t.Fatalf("tokens %v", tk)
	}
	p1 := d1["probabilities"].(map[string]any)
	if s := p1["a"].(float64) + p1["b"].(float64) + p1["c"].(float64); math.Abs(s-1) > 1e-12 {
		t.Fatalf("probabilities sum %v", s)
	}
	// timing: the fake's 4 ms prefill, 2 ms scoring; frames at 5 and 6 ms
	tm := m["timing"].(map[string]any)
	if tm["prefill_ms"] != 4.0 || tm["score_ms"] != 2.0 || tm["total_ms"].(float64) < 0 || d0["ms"] != 1.0 || d1["ms"] != 1.0 {
		t.Fatalf("timing %v, ms %v %v", tm, d0["ms"], d1["ms"])
	}
	if u := m["usage"].(map[string]any); u["prompt_tokens"] != 21.0 || u["forward_passes"] != 21.0 {
		t.Fatalf("usage %v", u)
	}
	// a log-probability of minus infinity stays valid JSON; ties go to the first option
	f.scores = func(g, c int) float64 { return []float64{math.Inf(-1), -1, -1}[c] }
	resp, m = postDecide(t, ts, `{"input":"x","questions":[{"options":["a","b","c"]}]}`)
	d := m["decisions"].([]any)[0].(map[string]any)
	if resp.StatusCode != 200 || d["choice"] != "b" || d["logprobs"].(map[string]any)["a"] != minLogprob ||
		d["probabilities"].(map[string]any)["a"] != 0.0 || d["ms"] != 2.0 {
		t.Fatalf("%d %v", resp.StatusCode, d)
	}
	var mb strings.Builder
	srv, ts2 := newTestServer(t, newFake(), nil)
	postDecide(t, ts2, `{"input":"x","questions":[{"type":"bool"},{"type":"bool"}]}`)
	srv.metrics.Write(&mb)
	if !strings.Contains(mb.String(), "asmllm_decisions_total 2") || !strings.Contains(mb.String(), "asmllm_decide_seconds_count 1") ||
		!strings.Contains(mb.String(), `asmllm_requests_total{code="200"} 1`) {
		t.Fatalf("metrics:\n%s", mb.String())
	}
}

func TestDecideEngineErrors(t *testing.T) {
	f := newFake()
	_, ts := newTestServer(t, f, func(c *Config) { c.RequestTimeout = 100 * time.Millisecond })
	body := `{"input":"x","questions":[{"type":"bool"}]}`
	f.err = &EngineError{Code: errPromptLen, Msg: "prompt too long"}
	if resp, m := postDecide(t, ts, body); resp.StatusCode != 400 || errCode(m) != "context_length_exceeded" {
		t.Fatalf("prompt too long: %d %v", resp.StatusCode, m)
	}
	f.err = &EngineError{Code: errToken, Msg: "token id out of range"}
	if resp, m := postDecide(t, ts, body); resp.StatusCode != 400 || errCode(m) != "invalid_value" {
		t.Fatalf("engine rejects: %d %v", resp.StatusCode, m)
	}
	f.err = errEngineDied
	if resp, m := postDecide(t, ts, body); resp.StatusCode != 500 || errCode(m) != "engine_error" {
		t.Fatalf("engine died: %d %v", resp.StatusCode, m)
	}
	f.err = nil
	f.delay = time.Second // longer than the request timeout: cancelled, 504
	if resp, m := postDecide(t, ts, body); resp.StatusCode != 504 || errCode(m) != "timeout" {
		t.Fatalf("timeout: %d %v", resp.StatusCode, m)
	}
	f.delay = 0
	f.ready.Store(false)
	if resp, m := postDecide(t, ts, body); resp.StatusCode != 503 || errCode(m) != "engine_unavailable" {
		t.Fatalf("not ready: %d %v", resp.StatusCode, m)
	}
}

func TestDecideNeedsAPIKey(t *testing.T) {
	_, ts := newTestServer(t, newFake(), func(c *Config) { c.APIKey = "sekrit" })
	body := `{"input":"x","questions":[{"type":"bool"}]}`
	resp, m := postDecide(t, ts, body)
	if resp.StatusCode != 401 || errCode(m) != "invalid_api_key" {
		t.Fatalf("without a token: %d %v", resp.StatusCode, m)
	}
	req, _ := http.NewRequest("POST", ts.URL+"/v1/decide", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer sekrit")
	r2, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	r2.Body.Close()
	if r2.StatusCode != 200 {
		t.Fatalf("with the token: %d", r2.StatusCode)
	}
}

func chatLogprobs(t *testing.T, m map[string]any) []any {
	t.Helper()
	lp, ok := m["choices"].([]any)[0].(map[string]any)["logprobs"].(map[string]any)
	if !ok {
		t.Fatalf("no logprobs in %v", m)
	}
	return lp["content"].([]any)
}

func TestChatLogprobs(t *testing.T) {
	f := newFake("Hel", "lo", " \xe4\xb8", "\xad!")
	_, ts := newTestServer(t, f, nil)
	user := `"messages":[{"role":"user","content":"hi"}]`
	resp, m := post(t, ts, `{`+user+`,"logprobs":true,"top_logprobs":3,"logit_bias":{"77":-100,"5":2.5}}`)
	if resp.StatusCode != 200 {
		t.Fatalf("%d %v", resp.StatusCode, m)
	}
	if r := f.last; !r.Logprobs || r.TopN != 3 || !reflect.DeepEqual(r.Bias, []TokenBias{{5, 2.5}, {77, -100}}) {
		t.Fatalf("mapping %+v", r)
	}
	c := chatLogprobs(t, m)
	if len(c) != 4 {
		t.Fatalf("%d entries", len(c))
	}
	e2 := c[2].(map[string]any) // " \xe4\xb8": an incomplete rune -> replacement character, bytes exact
	if e2["token"] != " �" || e2["logprob"] != -0.75 || !reflect.DeepEqual(e2["bytes"], []any{32.0, 228.0, 184.0}) {
		t.Fatalf("entry 2: %v", e2)
	}
	top := e2["top_logprobs"].([]any)
	if len(top) != 3 || top[1].(map[string]any)["token"] != "alt1" || top[1].(map[string]any)["logprob"] != -1.75 ||
		!reflect.DeepEqual(top[1].(map[string]any)["bytes"], []any{97.0, 108.0, 116.0, 49.0}) {
		t.Fatalf("top: %v", top)
	}
	// logprobs without top_logprobs: entries with an empty list
	_, m = post(t, ts, `{`+user+`,"logprobs":true}`)
	if c = chatLogprobs(t, m); len(c) != 4 || len(c[0].(map[string]any)["top_logprobs"].([]any)) != 0 || f.last.TopN != 0 {
		t.Fatalf("no top: %v", c)
	}
	// off: no logprobs member, nothing asked of the engine
	_, m = post(t, ts, `{`+user+`,"logprobs":false}`)
	if _, ok := m["choices"].([]any)[0].(map[string]any)["logprobs"]; ok || f.last.Logprobs || len(f.last.Bias) != 0 {
		t.Fatalf("logprobs: false gave %v", m)
	}

	// streaming: every token's entry arrives once, with the chunk that ends its text
	f.tokens = [][]byte{[]byte("A"), []byte("\xe4\xb8"), []byte("\xad!")}
	r2, err := http.Post(ts.URL+"/v1/chat/completions", "application/json",
		strings.NewReader(`{`+user+`,"stream":true,"logprobs":true,"top_logprobs":1}`))
	if err != nil {
		t.Fatal(err)
	}
	defer r2.Body.Close()
	var text string
	var perChunk []int
	for _, ev := range readSSE(t, r2.Body) {
		if ev == "[DONE]" {
			continue
		}
		var ch map[string]any
		json.Unmarshal([]byte(ev), &ch)
		cs := ch["choices"].([]any)
		if len(cs) == 0 {
			continue
		}
		c0 := cs[0].(map[string]any)
		if lp, ok := c0["logprobs"].(map[string]any); ok {
			perChunk = append(perChunk, len(lp["content"].([]any)))
			text += c0["delta"].(map[string]any)["content"].(string)
		}
	}
	if text != "A中!" || !reflect.DeepEqual(perChunk, []int{1, 2}) {
		t.Fatalf("stream text %q, entries per chunk %v", text, perChunk)
	}
}

func TestScoreProtocol(t *testing.T) {
	le := binary.LittleEndian
	req := &ScoreRequest{Prefix: []Segment{{Kind: segTokens, Tokens: []uint32{1, 2}}}, Think: true,
		Groups: []ScoreGroup{{Cands: [][]Segment{{{Kind: segText, Text: []byte("yes")}}, {{Kind: segTokens, Tokens: []uint32{9}}}}},
			{Own: []Segment{{Kind: segText, Text: []byte("q")}}, Cands: [][]Segment{{{Kind: segText, Text: []byte("a")}}}}}}
	b, err := req.Encode()
	if err != nil {
		t.Fatal(err)
	}
	var want []byte
	u := func(v ...uint32) {
		for _, x := range v {
			want = le.AppendUint32(want, x)
		}
	}
	u(0, 0)                // header, patched below
	u(flagThink, 10, 0, 0) // flags, n_segments, u64 0
	u(segTokens, 2, 1, 2)
	u(segGroup, 0, segCand, 0, segText, 3)
	want = append(want, "yes"...)
	u(segCand, 0, segTokens, 1, 9)
	u(segGroup, 0, segText, 1)
	want = append(want, 'q')
	u(segCand, 0, segText, 1)
	want = append(want, 'a')
	le.PutUint32(want[0:], uint32(len(want)-8))
	want[4], want[5] = protoVersion, frameScore
	if !bytes.Equal(b, want) {
		t.Fatalf("SCORE frame\n% x\nwant\n% x", b, want)
	}
	if _, err := (&ScoreRequest{}).Encode(); err == nil {
		t.Fatal("a SCORE without groups encoded")
	}
	big := &ScoreRequest{Groups: []ScoreGroup{{Cands: make([][]Segment, maxMarks)}}}
	if _, err := big.Encode(); err == nil {
		t.Fatal("1025 markers encoded")
	}

	// GENERATE with logprobs and a bias: flags, top_n in the last fixed field, the block after the segments
	g := &GenRequest{Segments: []Segment{{Kind: segTokens, Tokens: []uint32{5}}}, MaxTokens: 1, TopP: 1, Logprobs: true, TopN: 4,
		Bias: []TokenBias{{ID: 3, Bias: -1.5}}}
	gb, err := g.Encode()
	if err != nil {
		t.Fatal(err)
	}
	p := gb[8:]
	if le.Uint32(p[0:]) != flagLogprobs|flagBias || le.Uint32(p[28:]) != 4 || len(p) != 32+12+12 ||
		le.Uint32(p[44:]) != 1 || le.Uint32(p[48:]) != 3 || math.Float32frombits(le.Uint32(p[52:])) != -1.5 {
		t.Fatalf("GENERATE frame % x", gb)
	}
	if _, err := (&GenRequest{Segments: g.Segments, TopN: 21, Logprobs: true}).Encode(); err == nil {
		t.Fatal("top_n 21 encoded")
	}

	// engine -> front end frames
	sc := le.AppendUint64(le.AppendUint32(le.AppendUint32(le.AppendUint32(le.AppendUint32(nil, 1), 2), 3), 4), math.Float64bits(-1.25))
	if s, err := parseScored(sc); err != nil || s != (Scored{Group: 1, Cand: 2, NTokens: 3, First: 4, LogProb: -1.25}) {
		t.Fatalf("parseScored %+v %v", s, err)
	}
	if _, err := parseScored(sc[:23]); err == nil {
		t.Fatal("short SCORED accepted")
	}
	lp := le.AppendUint32(le.AppendUint32(le.AppendUint64(nil, math.Float64bits(-0.5)), 2), 0)
	lp = append(le.AppendUint64(le.AppendUint32(le.AppendUint32(lp, 7), 2), math.Float64bits(-0.5)), "ab"...)
	lp = le.AppendUint64(le.AppendUint32(le.AppendUint32(lp, 8), 0), math.Float64bits(-3))
	tl, err := parseLogprobs(lp)
	if err != nil || tl.LogProb != -0.5 || len(tl.Top) != 2 || tl.Top[0].ID != 7 || string(tl.Top[0].Bytes) != "ab" ||
		tl.Top[1].LogProb != -3 || len(tl.Top[1].Bytes) != 0 {
		t.Fatalf("parseLogprobs %+v %v", tl, err)
	}
	for _, bad := range [][]byte{lp[:15], lp[:len(lp)-1], append(append([]byte{}, lp...), 0), lp[:30]} {
		if _, err := parseLogprobs(bad); err == nil {
			t.Fatalf("malformed LOGPROBS of %d bytes accepted", len(bad))
		}
	}
}

func TestSupervisorScoreAndLogprobs(t *testing.T) {
	s := newTestSupervisor(t, "normal", time.Second)
	waitReady(t, s, true)
	req := &ScoreRequest{Prefix: []Segment{{Kind: segTokens, Tokens: []uint32{1, 2}}},
		Groups: []ScoreGroup{
			{Cands: [][]Segment{{{Kind: segText, Text: []byte("yes")}}, {{Kind: segText, Text: []byte("no")}}}},
			{Own: []Segment{{Kind: segText, Text: []byte("q")}}, Cands: [][]Segment{{{Kind: segText, Text: []byte("a")}}}}}}
	sc, d, err := s.Score(context.Background(), req)
	if err != nil || d.Stop != stopScored || d.NGen != 3 || len(sc) != 3 {
		t.Fatalf("score: %v %+v %+v", err, d, sc)
	}
	if sc[1].Group != 0 || sc[1].Cand != 1 || sc[1].LogProb != -2 || sc[2].Group != 1 || sc[2].Cand != 0 || sc[2].LogProb != -2 || sc[2].At <= 0 {
		t.Fatalf("scores %+v", sc)
	}
	// generation still works afterwards, with a LOGPROBS frame before every token
	g := simpleReq(3)
	g.Logprobs, g.TopN = true, 2
	var order []string
	g.OnLogprobs = func(lp *TokenLogprob) {
		if len(lp.Top) != 2 || lp.Top[1].ID != 101 || string(lp.Top[1].Bytes) != "b" {
			t.Errorf("logprobs %+v", lp)
		}
		order = append(order, "lp")
	}
	d, err = s.Generate(context.Background(), g, func(uint32, []byte) error {
		order = append(order, "tok")
		return nil
	})
	if err != nil || d.NGen != 3 || strings.Join(order, " ") != "lp tok lp tok lp tok" {
		t.Fatalf("generate: %v %+v %v", err, d, order)
	}
}
