package main

// HTTP API: OpenAI-compatible chat completions (the subset that maps onto the
// engine), model list, health, readiness and metrics.

import (
	"context"
	"crypto/rand"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math"
	"net/http"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
	"unicode/utf8"
)

type Server struct {
	cfg      Config
	eng      Engine
	queue    *Queue
	metrics  *Metrics
	log      *slog.Logger
	started  time.Time
	draining atomic.Bool
}

func NewServer(cfg Config, eng Engine, log *slog.Logger) *Server {
	s := &Server{cfg: cfg, eng: eng, queue: NewQueue(cfg.QueueSize), metrics: NewMetrics(), log: log, started: time.Now()}
	s.metrics.InFlight = s.queue.InFlight
	s.metrics.QueueDepth = s.queue.Depth
	s.metrics.EngineUp = eng.Ready
	s.metrics.Restarts = func() uint64 {
		if r, ok := eng.(interface{ Restarts() uint64 }); ok {
			return r.Restarts()
		}
		return 0
	}
	return s
}

func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			w.Header().Set("Allow", "POST")
			writeError(w, http.StatusMethodNotAllowed, "invalid_request_error", "method_not_allowed", "", "use POST")
			return
		}
		s.handleChat(w, r)
	})
	mux.HandleFunc("GET /v1/models", s.handleModels)
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		io.WriteString(w, "ok\n")
	})
	mux.HandleFunc("GET /readyz", s.handleReady)
	mux.HandleFunc("GET /metrics", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
		s.metrics.Write(w)
	})
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		writeError(w, http.StatusNotFound, "invalid_request_error", "not_found", "", "unknown path "+r.URL.Path)
	})
	var h http.Handler = mux
	if s.cfg.APIKey != "" {
		h = requireAPIKey(s.cfg.APIKey, h)
	}
	if s.cfg.TLSClientCA != "" {
		h = requireClientCert(h)
	}
	return s.logRequests(h)
}

func (s *Server) handleReady(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/plain; charset=utf-8")
	switch {
	case s.draining.Load():
		w.WriteHeader(http.StatusServiceUnavailable)
		io.WriteString(w, "shutting down\n")
	case !s.eng.Ready():
		w.WriteHeader(http.StatusServiceUnavailable)
		io.WriteString(w, "engine not ready\n")
	default:
		io.WriteString(w, "ready\n")
	}
}

func (s *Server) handleModels(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"object": "list",
		"data": []map[string]any{{
			"id": s.cfg.ModelName, "object": "model", "created": s.started.Unix(), "owned_by": "llm.asm",
		}},
	})
}

// ------------------------------------------------------------ request log --

type logInfo struct {
	promptTokens, genTokens int
	stop                    string
	queueWait               time.Duration
	stream                  bool
	errCode                 string
}

type ctxKey struct{}

type statusWriter struct {
	http.ResponseWriter
	status int
	bytes  int64
}

func (w *statusWriter) WriteHeader(code int) {
	if w.status == 0 {
		w.status = code
	}
	w.ResponseWriter.WriteHeader(code)
}

func (w *statusWriter) Write(b []byte) (int, error) {
	if w.status == 0 {
		w.status = http.StatusOK
	}
	n, err := w.ResponseWriter.Write(b)
	w.bytes += int64(n)
	return n, err
}

func (w *statusWriter) Flush() {
	if f, ok := w.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

func (w *statusWriter) Unwrap() http.ResponseWriter { return w.ResponseWriter }

// logRequests writes one log line per request (never prompt contents) and
// turns a handler panic into a 500.
func (s *Server) logRequests(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t0 := time.Now()
		sw := &statusWriter{ResponseWriter: w}
		info := &logInfo{}
		r = r.WithContext(context.WithValue(r.Context(), ctxKey{}, info))
		defer func() {
			if v := recover(); v != nil {
				if v == http.ErrAbortHandler {
					panic(v)
				}
				s.log.Error("handler panic", "path", r.URL.Path, "panic", fmt.Sprint(v))
				if sw.status == 0 {
					writeError(sw, http.StatusInternalServerError, "server_error", "internal_error", "", "internal error")
				}
			}
			status := sw.status
			if status == 0 {
				status = http.StatusOK
			}
			attrs := []any{"method", r.Method, "path", r.URL.Path, "status", status,
				"ms", time.Since(t0).Milliseconds(), "bytes", sw.bytes, "remote", r.RemoteAddr}
			if r.URL.Path == "/v1/chat/completions" {
				attrs = append(attrs, "stream", info.stream, "prompt_tokens", info.promptTokens,
					"gen_tokens", info.genTokens, "stop", info.stop, "queue_ms", info.queueWait.Milliseconds())
				if info.errCode != "" {
					attrs = append(attrs, "error", info.errCode)
				}
			}
			s.log.Info("request", attrs...)
		}()
		next.ServeHTTP(sw, r)
	})
}

// ----------------------------------------------------------------- errors --

type apiError struct {
	status int
	typ    string
	code   string
	param  string
	msg    string
}

func (e *apiError) Error() string { return e.msg }

var errShuttingDown = &apiError{http.StatusServiceUnavailable, "server_error", "shutting_down", "", "server is shutting down"}

func badRequest(param, code, format string, a ...any) *apiError {
	return &apiError{http.StatusBadRequest, "invalid_request_error", code, param, fmt.Sprintf(format, a...)}
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, status int, typ, code, param, msg string) {
	e := map[string]any{"message": msg, "type": typ, "param": nil, "code": nil}
	if param != "" {
		e["param"] = param
	}
	if code != "" {
		e["code"] = code
	}
	writeJSON(w, status, map[string]any{"error": e})
}

func (s *Server) fail(w http.ResponseWriter, r *http.Request, e *apiError) {
	if info, ok := r.Context().Value(ctxKey{}).(*logInfo); ok {
		info.errCode = e.code
	}
	s.metrics.Request(e.status)
	if e.status == http.StatusServiceUnavailable {
		w.Header().Set("Retry-After", strconv.Itoa(s.cfg.RetryAfter))
	}
	writeError(w, e.status, e.typ, e.code, e.param, e.msg)
}

// ---------------------------------------------------------- chat request --

type chatMessage struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
	Name    string          `json:"name,omitempty"`
}

type chatRequest struct {
	Model               string          `json:"model"`
	Messages            []chatMessage   `json:"messages"`
	MaxTokens           *int64          `json:"max_tokens"`
	MaxCompletionTokens *int64          `json:"max_completion_tokens"`
	Temperature         *float64        `json:"temperature"`
	TopP                *float64        `json:"top_p"`
	Seed                *int64          `json:"seed"`
	Stream              bool            `json:"stream"`
	StreamOptions       *streamOptions  `json:"stream_options"`
	N                   *int64          `json:"n"`
	Stop                json.RawMessage `json:"stop"`
	Tools               json.RawMessage `json:"tools"`
	Logprobs            *bool           `json:"logprobs"`
	Think               *bool           `json:"think"` // extension: enable Qwen3 thinking
	ChatTemplateKwargs  *struct {
		EnableThinking *bool `json:"enable_thinking"`
	} `json:"chat_template_kwargs"` // vLLM-style switch, same effect as think
}

type streamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

type parsedChat struct {
	gen          GenRequest
	stream       bool
	includeUsage bool
	model        string
}

func isNullOrEmpty(raw json.RawMessage) bool {
	t := strings.TrimSpace(string(raw))
	return t == "" || t == "null" || t == "[]" || t == `""`
}

// contentText accepts a string or an array of {"type":"text","text":...} parts.
func contentText(raw json.RawMessage, i int) (string, *apiError) {
	param := fmt.Sprintf("messages[%d].content", i)
	if len(raw) == 0 || string(raw) == "null" {
		return "", badRequest(param, "invalid_value", "%s is required", param)
	}
	var s string
	if raw[0] == '"' {
		if err := json.Unmarshal(raw, &s); err != nil {
			return "", badRequest(param, "invalid_value", "%s: %v", param, err)
		}
		return s, nil
	}
	var parts []struct {
		Type string  `json:"type"`
		Text *string `json:"text"`
	}
	if err := json.Unmarshal(raw, &parts); err != nil {
		return "", badRequest(param, "invalid_value", "%s must be a string or an array of text parts", param)
	}
	var b strings.Builder
	for j, p := range parts {
		if p.Type != "text" || p.Text == nil {
			return "", badRequest(fmt.Sprintf("%s[%d]", param, j), "invalid_value", "only text content parts are supported")
		}
		b.WriteString(*p.Text)
	}
	return b.String(), nil
}

func (s *Server) parseChat(req *chatRequest) (*parsedChat, *apiError) {
	info := s.eng.Info()
	think := false
	if req.Think != nil {
		think = *req.Think
	}
	if req.ChatTemplateKwargs != nil && req.ChatTemplateKwargs.EnableThinking != nil {
		think = *req.ChatTemplateKwargs.EnableThinking
	}
	switch req.Model {
	case "", s.cfg.ModelName:
	default:
		return nil, &apiError{http.StatusNotFound, "invalid_request_error", "model_not_found", "model",
			fmt.Sprintf("model %q does not exist; this server serves %q", req.Model, s.cfg.ModelName)}
	}
	if len(req.Messages) == 0 {
		return nil, badRequest("messages", "invalid_value", "messages must not be empty")
	}
	if len(req.Messages) > s.cfg.MaxMessages {
		return nil, badRequest("messages", "invalid_value", "at most %d messages are allowed", s.cfg.MaxMessages)
	}
	msgs := make([]Message, len(req.Messages))
	for i, m := range req.Messages {
		role := m.Role
		if role == "developer" {
			role = "system"
		}
		if _, ok := roleToken[role]; !ok {
			return nil, badRequest(fmt.Sprintf("messages[%d].role", i), "invalid_value",
				"role %q is not supported (system, developer, user, assistant)", m.Role)
		}
		text, e := contentText(m.Content, i)
		if e != nil {
			return nil, e
		}
		msgs[i] = Message{Role: role, Content: text}
	}
	if msgs[len(msgs)-1].Role != "user" {
		return nil, badRequest("messages", "invalid_value", "the last message must have role user")
	}
	if req.N != nil && *req.N != 1 {
		return nil, badRequest("n", "invalid_value", "only n = 1 is supported")
	}
	if !isNullOrEmpty(req.Stop) {
		return nil, badRequest("stop", "unsupported_parameter", "stop sequences are not supported")
	}
	if !isNullOrEmpty(req.Tools) {
		return nil, badRequest("tools", "unsupported_parameter", "tools are not supported")
	}
	if req.Logprobs != nil && *req.Logprobs {
		return nil, badRequest("logprobs", "unsupported_parameter", "logprobs are not supported")
	}

	maxGen := int64(info.MaxGen)
	if maxGen == 0 {
		maxGen = 8192
	}
	maxTokens := min(int64(s.cfg.DefaultMaxTokens), maxGen)
	param := "max_tokens"
	mt := req.MaxTokens
	if req.MaxCompletionTokens != nil {
		mt, param = req.MaxCompletionTokens, "max_completion_tokens"
	}
	if mt != nil {
		if *mt < 1 || *mt > maxGen {
			return nil, badRequest(param, "invalid_value", "%s must be between 1 and %d", param, maxGen)
		}
		maxTokens = *mt
	}
	temp := s.cfg.DefaultTemperature
	if req.Temperature != nil {
		temp = *req.Temperature
		if math.IsNaN(temp) || temp < 0 || temp > 2 {
			return nil, badRequest("temperature", "invalid_value", "temperature must be between 0 and 2")
		}
	}
	topP := s.cfg.DefaultTopP
	if req.TopP != nil {
		topP = *req.TopP
		if math.IsNaN(topP) || topP <= 0 || topP > 1 {
			return nil, badRequest("top_p", "invalid_value", "top_p must be in (0, 1]")
		}
	}
	var seed uint64
	if req.Seed != nil {
		seed = uint64(*req.Seed)
	} else {
		var b [8]byte
		_, _ = rand.Read(b[:])
		seed = binary.LittleEndian.Uint64(b[:])
	}
	p := &parsedChat{
		gen: GenRequest{
			Segments: BuildPromptFor(info, msgs, think), MaxTokens: uint32(maxTokens),
			Temperature: float32(temp), TopP: float32(topP), Seed: seed, UseSeed: true,
			Reset: true, Think: think,
		},
		stream: req.Stream, model: s.cfg.ModelName,
	}
	if req.StreamOptions != nil {
		p.includeUsage = req.StreamOptions.IncludeUsage
	}
	if len(p.gen.Segments) > maxSegments {
		return nil, badRequest("messages", "invalid_value", "too many messages")
	}
	if _, err := p.gen.Encode(); err != nil {
		return nil, badRequest("messages", "context_length_exceeded", "the prompt is too long")
	}
	return p, nil
}

func finishReason(stop uint32) string {
	if stop == stopEOS {
		return "stop"
	}
	return "length" // max_tokens or context full
}

func newID() string {
	var b [12]byte
	_, _ = rand.Read(b[:])
	return "chatcmpl-" + hex.EncodeToString(b[:])
}

// engineFailure maps a Generate error to an HTTP error.
func (s *Server) engineFailure(ctx context.Context, err error) *apiError {
	var ee *EngineError
	switch {
	case errors.As(err, &ee) && ee.Code == errPromptLen:
		return badRequest("messages", "context_length_exceeded",
			"the prompt does not fit the context (%d tokens) or the engine's prompt buffer", s.eng.Info().MaxSeq)
	case errors.As(err, &ee) && ee.BadRequest():
		return badRequest("messages", "invalid_value", "engine rejected the request: %s", ee.Msg)
	case errors.Is(err, errEngineUnavailable):
		return &apiError{http.StatusServiceUnavailable, "server_error", "engine_unavailable", "", "the engine is not ready"}
	case errors.Is(err, errPayloadTooLarge):
		return badRequest("messages", "context_length_exceeded", "the prompt is too long")
	case errors.Is(ctx.Err(), context.DeadlineExceeded):
		return &apiError{http.StatusGatewayTimeout, "server_error", "timeout", "", "request timed out"}
	default:
		s.log.Error("engine failure", "err", err)
		return &apiError{http.StatusInternalServerError, "server_error", "engine_error", "", "engine failure"}
	}
}

// utf8Stream releases only complete UTF-8 sequences (a token can end inside one).
type utf8Stream struct{ pending []byte }

func (u *utf8Stream) push(b []byte) string {
	u.pending = append(u.pending, b...)
	var out strings.Builder
	i := 0
	for i < len(u.pending) {
		r, size := utf8.DecodeRune(u.pending[i:])
		if r == utf8.RuneError && size <= 1 {
			if !utf8.FullRune(u.pending[i:]) {
				break // incomplete sequence at the end: wait for more bytes
			}
			out.WriteRune(utf8.RuneError)
			i++
			continue
		}
		out.Write(u.pending[i : i+size])
		i += size
	}
	u.pending = append(u.pending[:0], u.pending[i:]...)
	return out.String()
}

// validUTF8 replaces invalid bytes exactly as the streaming path does.
func validUTF8(b []byte) string {
	var u utf8Stream
	return u.push(b) + u.flush()
}

func (u *utf8Stream) flush() string {
	if len(u.pending) == 0 {
		return ""
	}
	s := strings.ToValidUTF8(string(u.pending), "\uFFFD")
	u.pending = nil
	return s
}

func (s *Server) handleChat(w http.ResponseWriter, r *http.Request) {
	info, _ := r.Context().Value(ctxKey{}).(*logInfo)
	if info == nil {
		info = &logInfo{}
	}
	if s.draining.Load() {
		s.fail(w, r, errShuttingDown)
		return
	}
	r.Body = http.MaxBytesReader(w, r.Body, s.cfg.MaxBodyBytes)
	dec := json.NewDecoder(r.Body)
	var req chatRequest
	if err := dec.Decode(&req); err != nil {
		var mbe *http.MaxBytesError
		if errors.As(err, &mbe) {
			s.fail(w, r, &apiError{http.StatusRequestEntityTooLarge, "invalid_request_error", "body_too_large", "",
				fmt.Sprintf("request body exceeds %d bytes", s.cfg.MaxBodyBytes)})
			return
		}
		s.fail(w, r, badRequest("", "invalid_json", "invalid JSON body: %v", err))
		return
	}
	if _, err := dec.Token(); err != io.EOF {
		s.fail(w, r, badRequest("", "invalid_json", "unexpected data after the JSON object"))
		return
	}
	p, e := s.parseChat(&req)
	if e != nil {
		s.fail(w, r, e)
		return
	}
	info.stream = p.stream

	ctx, cancel := context.WithTimeout(r.Context(), s.cfg.RequestTimeout)
	defer cancel()
	tq := time.Now()
	release, err := s.queue.Acquire(ctx)
	info.queueWait = time.Since(tq)
	if err != nil {
		switch {
		case errors.Is(err, errQueueFull):
			s.fail(w, r, &apiError{http.StatusServiceUnavailable, "server_error", "queue_full", "", "too many requests waiting; retry later"})
		case errors.Is(err, context.DeadlineExceeded):
			s.fail(w, r, &apiError{http.StatusGatewayTimeout, "server_error", "timeout", "", "timed out waiting for the engine"})
		default: // client went away while queued
			info.errCode = "client_closed"
			s.metrics.Request(499)
		}
		return
	}
	defer release()
	if !s.eng.Ready() {
		s.fail(w, r, s.engineFailure(ctx, errEngineUnavailable))
		return
	}

	id, created := newID(), time.Now().Unix()
	if p.stream {
		s.streamChat(ctx, w, r, p, id, created, info)
		return
	}
	var out []byte
	done, err := s.eng.Generate(ctx, &p.gen, func(_ uint32, b []byte) error {
		out = append(out, b...)
		return nil
	})
	if done != nil {
		s.metrics.Generation(done)
		info.promptTokens, info.genTokens = int(done.NPrompt), int(done.NGen)
	}
	if err == nil && done.Stop == stopCancelled {
		err = ctx.Err()
		if err == nil {
			err = errors.New("cancelled")
		}
	}
	if err != nil {
		if r.Context().Err() != nil && !errors.Is(ctx.Err(), context.DeadlineExceeded) {
			info.stop = "cancelled"
			if s.draining.Load() { // cancelled by shutdown, client still there
				s.fail(w, r, errShuttingDown)
				return
			}
			info.errCode = "client_closed"
			s.metrics.Request(499)
			return
		}
		s.fail(w, r, s.engineFailure(ctx, err))
		return
	}
	info.stop = finishReason(done.Stop)
	s.metrics.Request(http.StatusOK)
	writeJSON(w, http.StatusOK, map[string]any{
		"id": id, "object": "chat.completion", "created": created, "model": p.model,
		"choices": []map[string]any{{
			"index":         0,
			"message":       map[string]any{"role": "assistant", "content": validUTF8(out)},
			"finish_reason": finishReason(done.Stop),
		}},
		"usage": usage(done),
	})
}

func usage(d *Done) map[string]any {
	return map[string]any{"prompt_tokens": d.NPrompt, "completion_tokens": d.NGen, "total_tokens": d.NPrompt + d.NGen}
}

// sseChunk renders one chat.completion.chunk event.
func sseChunk(id string, created int64, model string, delta map[string]any, finish any, usage any) []byte {
	chunk := map[string]any{"id": id, "object": "chat.completion.chunk", "created": created, "model": model}
	if delta != nil {
		chunk["choices"] = []map[string]any{{"index": 0, "delta": delta, "finish_reason": finish}}
	} else {
		chunk["choices"] = []any{}
	}
	if usage != nil {
		chunk["usage"] = usage
	}
	b, _ := json.Marshal(chunk)
	return append(append([]byte("data: "), b...), '\n', '\n')
}

var sseDone = []byte("data: [DONE]\n\n")

func (s *Server) streamChat(ctx context.Context, w http.ResponseWriter, r *http.Request, p *parsedChat,
	id string, created int64, info *logInfo) {
	rc := http.NewResponseController(w)
	h := w.Header()
	h.Set("Content-Type", "text/event-stream")
	h.Set("Cache-Control", "no-cache")
	h.Set("Connection", "keep-alive")
	h.Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)
	send := func(b []byte) error {
		if _, err := w.Write(b); err != nil {
			return err
		}
		return rc.Flush()
	}
	if err := send(sseChunk(id, created, p.model, map[string]any{"role": "assistant", "content": ""}, nil, nil)); err != nil {
		info.errCode = "client_closed"
		s.metrics.Request(499)
		return
	}
	var u utf8Stream
	done, err := s.eng.Generate(ctx, &p.gen, func(_ uint32, b []byte) error {
		if text := u.push(b); text != "" {
			return send(sseChunk(id, created, p.model, map[string]any{"content": text}, nil, nil))
		}
		return nil
	})
	if done != nil {
		s.metrics.Generation(done)
		info.promptTokens, info.genTokens = int(done.NPrompt), int(done.NGen)
	}
	if r.Context().Err() != nil && !errors.Is(ctx.Err(), context.DeadlineExceeded) {
		info.stop = "cancelled"
		if s.draining.Load() { // cancelled by shutdown: tell the client if it is still there
			info.errCode = errShuttingDown.code
			s.metrics.Request(errShuttingDown.status)
			b, _ := json.Marshal(map[string]any{"error": map[string]any{"message": errShuttingDown.msg,
				"type": errShuttingDown.typ, "code": errShuttingDown.code}})
			_ = send(append(append([]byte("data: "), b...), '\n', '\n'))
			_ = send(sseDone)
			return
		}
		info.errCode = "client_closed"
		s.metrics.Request(499)
		return
	}
	if err == nil && done.Stop == stopCancelled {
		err = ctx.Err()
		if err == nil { // a write to the client failed
			info.errCode, info.stop = "client_closed", "cancelled"
			s.metrics.Request(499)
			return
		}
	}
	if err != nil {
		e := s.engineFailure(ctx, err)
		info.errCode = e.code
		s.metrics.Request(e.status)
		b, _ := json.Marshal(map[string]any{"error": map[string]any{"message": e.msg, "type": e.typ, "code": e.code}})
		_ = send(append(append([]byte("data: "), b...), '\n', '\n'))
		_ = send(sseDone)
		return
	}
	if text := u.flush(); text != "" {
		_ = send(sseChunk(id, created, p.model, map[string]any{"content": text}, nil, nil))
	}
	info.stop = finishReason(done.Stop)
	s.metrics.Request(http.StatusOK)
	_ = send(sseChunk(id, created, p.model, map[string]any{}, finishReason(done.Stop), nil))
	if p.includeUsage {
		_ = send(sseChunk(id, created, p.model, nil, nil, usage(done)))
	}
	_ = send(sseDone)
}
