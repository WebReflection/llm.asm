package main

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// Fuzz targets for what an HTTP client controls (request bodies of the three
// POST routes) and for the frames and the head file the server reads. The
// seeds run with every `go test`; `go test -fuzz FuzzChatBody -fuzztime 60s`
// (one target at a time) mutates them.
//
// A body must never reach the handler's panic recovery (500 internal_error),
// and every answer that is not an event stream must be JSON.

var fuzzSeeds = []string{
	`{"messages":[{"role":"user","content":"hi"}]}`,
	`{"messages":[{"role":"system","content":"s"},{"role":"assistant","content":"<think>x</think>\n\ny"},{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}],"max_tokens":3,"temperature":0.5,"top_p":0.9,"seed":-1,"stream":true,"stream_options":{"include_usage":true}}`,
	`{"messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":20,"logit_bias":{"1":100,"151935":-100},"max_completion_tokens":8192}`,
	`{"messages":[{"role":"user","content":"😀\u0000\ud800"}],"n":1,"stop":[],"tools":null,"think":true,"chat_template_kwargs":{"enable_thinking":false}}`,
	`{"messages":[{"role":"developer","content":""}],"model":"qwen3-0.6b","logit_bias":{"-1":1e309}}`,
	`{"input":"is it?","questions":[{"id":"a","prompt":"yes?","type":"bool"},{"prompt":"which","options":["x","y z","é"]}]}`,
	`{"messages":[{"role":"user","content":"m"}],"questions":[{"type":"choice","options":["a","a"]}]}`,
	`{"model":"kev-latest","input":{"a":[1,2,{"b":null}],"c":"d"},"questions":[{"id":"q","type":"single_choice","prompt":"p","options":[{"id":"x","description":"d"},{"id":"y"}]}]}`,
	`{"input":"t","questions":[{"id":"q","type":"boolean","prompt":"p"},{"id":"r","type":"score","prompt":"p","min":0,"max":10},{"id":"s","type":"multi_choice","prompt":"p","options":["a","b"]}]}`,
	`[]`, `null`, `{`, `{"messages":`, `{"messages":[{}]}`, "\xff\xfe", `{"messages":[{"role":"user","content":5}],"max_tokens":1e99}`,
}

type panicCatcher struct{ hit *bool }

func (p panicCatcher) Write(b []byte) (int, error) {
	if bytes.Contains(b, []byte("handler panic")) {
		*p.hit = true
	}
	return len(b), nil
}

func fuzzServer(t testing.TB, hit *bool) http.Handler {
	f := newFake("He", "llo", " \xf0\x9f", "\x98\x80", "\xff")
	f.dim = 8
	cfg := testConfig()
	cfg.MaxBodyBytes = 1 << 16
	s := NewServer(cfg, f, slog.New(slog.NewTextHandler(panicCatcher{hit}, nil)))
	if raw, err := os.ReadFile("testdata/systemone.json"); err == nil {
		var d kevTestData
		if json.Unmarshal(raw, &d) == nil {
			blob, _ := base64.StdEncoding.DecodeString(d.Head.File)
			path := filepath.Join(t.TempDir(), "m.asmbin.kev")
			if os.WriteFile(path, blob, 0o600) == nil {
				if h, err := loadKevHead(path, ""); err == nil {
					f.dim = h.Dim
					s.kev = h
				}
			}
		}
	}
	return s.Handler()
}

func fuzzRoute(f *testing.F, path string) {
	for _, s := range fuzzSeeds {
		f.Add([]byte(s))
	}
	var hit bool
	h := fuzzServer(f, &hit)
	f.Fuzz(func(t *testing.T, body []byte) {
		req := httptest.NewRequest("POST", path, bytes.NewReader(body))
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		res := rec.Result()
		out, _ := io.ReadAll(res.Body)
		if hit || res.StatusCode == http.StatusInternalServerError {
			t.Fatalf("%s: status %d, panic %v, body %q", path, res.StatusCode, hit, out)
		}
		if !strings.HasPrefix(res.Header.Get("Content-Type"), "text/event-stream") && !json.Valid(out) {
			t.Fatalf("%s: status %d, answer is not JSON: %q", path, res.StatusCode, out)
		}
	})
}

func FuzzChatBody(f *testing.F)      { fuzzRoute(f, "/v1/chat/completions") }
func FuzzDecideBody(f *testing.F)    { fuzzRoute(f, "/v1/decide") }
func FuzzSystemOneBody(f *testing.F) { fuzzRoute(f, "/v1/systemone") }

// The engine's frames: a payload of any bytes is an error or a value, never a panic.
func FuzzEngineFrames(f *testing.F) {
	f.Add(byte(frameReady), make([]byte, 36))
	f.Add(byte(frameReady), make([]byte, 76))
	f.Add(byte(frameToken), []byte{1, 0, 0, 0, 2, 0, 0, 0, 'h', 'i'})
	f.Add(byte(frameToken), []byte{1, 0, 0, 0, 0xff, 0xff, 0xff, 0xff})
	f.Add(byte(frameLogprobs), append(make([]byte, 8), 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0xff, 0xff, 0xff, 0x7f))
	f.Add(byte(frameDone), make([]byte, 40))
	f.Add(byte(frameError), []byte{8, 0, 0, 0, 0xff, 0xff, 0xff, 0xff, 'x'})
	f.Add(byte(frameScored), make([]byte, 24))
	f.Add(byte(frameHidden), append([]byte{0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 0xff, 0x3f, 0, 0, 0, 0}, make([]byte, 16)...))
	f.Fuzz(func(t *testing.T, typ byte, p []byte) {
		switch typ {
		case frameReady:
			_, _ = parseReady(p)
		case frameToken:
			_, _, _ = parseToken(p)
		case frameLogprobs:
			_, _ = parseLogprobs(p)
		case frameDone:
			_, _ = parseDone(p)
		case frameError:
			_, _ = parseError(p)
		case frameScored:
			_, _ = parseScored(p)
		case frameHidden:
			_, _ = parseHidden(p)
		default:
			// the frame reader: a header and what follows it
			_, _ = readFrame(bytes.NewReader(append([]byte{typ}, p...)))
		}
	})
}

// The Kev head file: any bytes are refused or loaded, never a panic or a
// large allocation from a length in the header.
func FuzzKevHeadFile(f *testing.F) {
	if raw, err := os.ReadFile("testdata/systemone.json"); err == nil {
		var d kevTestData
		if json.Unmarshal(raw, &d) == nil {
			blob, _ := base64.StdEncoding.DecodeString(d.Head.File)
			f.Add(blob)
			if len(blob) > 300 {
				f.Add(blob[:300])
			}
		}
	}
	f.Add([]byte("KEVHEAD\x00"))
	dir := f.TempDir()
	f.Fuzz(func(t *testing.T, b []byte) {
		p := filepath.Join(dir, "h.kev")
		if err := os.WriteFile(p, b, 0o600); err != nil {
			t.Skip()
		}
		_, _ = loadKevHead(p, "")
	})
}
