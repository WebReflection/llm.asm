package main

import (
	"bytes"
	"crypto/tls"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const testKey = "s3cret-token-for-the-test"

// do sends one request -> (response, body); auth is the Authorization
// header value, or empty for none.
func do(t *testing.T, c *http.Client, method, url, auth, body string) (*http.Response, string) {
	t.Helper()
	req, err := http.NewRequest(method, url, strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	if auth != "" {
		req.Header.Set("Authorization", auth)
	}
	resp, err := c.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	return resp, string(b)
}

func wantUnauthorized(t *testing.T, what string, resp *http.Response, body string) {
	t.Helper()
	if resp.StatusCode != 401 || resp.Header.Get("WWW-Authenticate") != "Bearer" ||
		!strings.Contains(body, `"code":"invalid_api_key"`) || !strings.Contains(body, `"type":"invalid_request_error"`) {
		t.Errorf("%s: %d, WWW-Authenticate %q, body %q", what, resp.StatusCode, resp.Header.Get("WWW-Authenticate"), body)
	}
}

func TestAPIKey(t *testing.T) {
	eng := newFake("Hel", "lo")
	var logs lockedBuffer
	cfg := testConfig()
	cfg.APIKey = testKey
	s := NewServer(cfg, eng, slog.New(slog.NewTextHandler(&logs, nil)))
	hts := httptest.NewServer(s.Handler())
	t.Cleanup(hts.Close)
	ts := hts.URL
	c := http.DefaultClient

	// the health endpoints need no token
	if resp, body := do(t, c, "GET", ts+"/healthz", "", ""); resp.StatusCode != 200 || body != "ok\n" {
		t.Errorf("healthz without a token: %d %q", resp.StatusCode, body)
	}
	if resp, body := do(t, c, "GET", ts+"/readyz", "", ""); resp.StatusCode != 200 || body != "ready\n" {
		t.Errorf("readyz without a token: %d %q", resp.StatusCode, body)
	}
	// everything else does, also unknown paths and other methods on the health paths
	for _, rq := range [][2]string{{"GET", "/v1/models"}, {"POST", "/v1/chat/completions"}, {"GET", "/metrics"},
		{"GET", "/nothing"}, {"POST", "/healthz"}, {"POST", "/readyz"}, {"GET", "/healthz/x"}} {
		resp, body := do(t, c, rq[0], ts+rq[1], "", chatBody)
		wantUnauthorized(t, rq[0]+" "+rq[1]+" without a token", resp, body)
	}
	for _, auth := range []string{"Bearer wrong", "Bearer " + testKey + "x", "Bearer " + testKey[:len(testKey)-1], "Bearer",
		"Bearer ", "Basic " + testKey, testKey, "Bearer " + strings.ToUpper(testKey), "Bearer x " + testKey} {
		resp, body := do(t, c, "GET", ts+"/v1/models", auth, "")
		wantUnauthorized(t, "Authorization "+auth, resp, body)
	}
	// the right token
	for _, auth := range []string{"Bearer " + testKey, "bearer " + testKey} {
		if resp, body := do(t, c, "GET", ts+"/v1/models", auth, ""); resp.StatusCode != 200 || !strings.Contains(body, `"qwen3-0.6b"`) {
			t.Errorf("models with %q: %d %q", auth, resp.StatusCode, body)
		}
	}
	if resp, body := do(t, c, "GET", ts+"/metrics", "Bearer "+testKey, ""); resp.StatusCode != 200 || !strings.Contains(body, "asmllm_engine_up 1") {
		t.Errorf("metrics with the token: %d", resp.StatusCode)
	}
	if resp, body := do(t, c, "GET", ts+"/nothing", "Bearer "+testKey, ""); resp.StatusCode != 404 {
		t.Errorf("unknown path with the token: %d %q", resp.StatusCode, body)
	}
	if resp, body := do(t, c, "POST", ts+"/v1/chat/completions", "Bearer "+testKey, chatBody); resp.StatusCode != 200 || !strings.Contains(body, `"content":"Hello"`) {
		t.Errorf("chat with the token: %d %q", resp.StatusCode, body)
	}
	resp, body := do(t, c, "POST", ts+"/v1/chat/completions", "Bearer "+testKey, streamBody)
	if resp.StatusCode != 200 || !strings.HasSuffix(body, "data: [DONE]\n\n") {
		t.Errorf("stream with the token: %d %q", resp.StatusCode, body)
	}
	eng.mu.Lock()
	calls := eng.calls
	eng.mu.Unlock()
	if calls != 2 {
		t.Errorf("engine called %d times, want 2", calls)
	}
	// the request log has a line per request and never the token
	if l := logs.String(); strings.Contains(l, testKey) || !strings.Contains(l, "status=401") {
		t.Errorf("request log:\n%s", l)
	}

	// without a token configured nothing is asked for
	_, open := newTestServer(t, newFake("x"), nil)
	if resp, _ := do(t, c, "GET", open.URL+"/v1/models", "", ""); resp.StatusCode != 200 {
		t.Errorf("models without a configured token: %d", resp.StatusCode)
	}
}

// With TLS, and with client certificates required too: both must be right.
func TestAPIKeyTLS(t *testing.T) {
	clientCA := newTestCA(t, "client CA")
	cp, kp := clientCA.issue(t, "client")
	clientCert, err := tls.X509KeyPair(cp, kp)
	if err != nil {
		t.Fatal(err)
	}
	for _, mtls := range []bool{false, true} {
		f := startTLS(t, newFake("Hel", "lo"), func(c *Config) {
			c.APIKey = testKey
			if mtls {
				c.TLSClientCA = filepath.Join(filepath.Dir(c.TLSCert), "clients.pem")
				writeFile(t, c.TLSClientCA, clientCA.pem)
			}
		}, nil)
		for _, h2 := range []bool{false, true} {
			name := protoName(h2)
			anon, withCert := f.client(h2, nil), f.client(h2, &clientCert)
			for _, c := range []*http.Client{anon, withCert} {
				if resp, _ := do(t, c, "GET", f.url+"/readyz", "", ""); resp.StatusCode != 200 {
					t.Errorf("%s mtls=%v readyz: %d", name, mtls, resp.StatusCode)
				}
			}
			// certificate (if required) without the token
			resp, body := do(t, withCert, "GET", f.url+"/v1/models", "", "")
			wantUnauthorized(t, name+" certificate without a token", resp, body)
			// token without the certificate
			resp, body = do(t, anon, "GET", f.url+"/v1/models", "Bearer "+testKey, "")
			if mtls && (resp.StatusCode != 401 || !strings.Contains(body, "client_certificate_required")) {
				t.Errorf("%s token without a certificate: %d %q", name, resp.StatusCode, body)
			}
			if !mtls && resp.StatusCode != 200 {
				t.Errorf("%s token over TLS: %d %q", name, resp.StatusCode, body)
			}
			// both
			resp, body = do(t, withCert, "POST", f.url+"/v1/chat/completions", "Bearer "+testKey, streamBody)
			if resp.StatusCode != 200 || (resp.ProtoMajor == 2) != h2 || !strings.HasSuffix(body, "data: [DONE]\n\n") {
				t.Errorf("%s mtls=%v stream with token and certificate: %s %d %q", name, mtls, resp.Proto, resp.StatusCode, body)
			}
			closeIdle(anon)
			closeIdle(withCert)
		}
		if code := probe(f.cfg); code != 0 {
			t.Errorf("mtls=%v: probe with a token configured: %d", mtls, code)
		}
		if strings.Contains(f.logs.String(), testKey) {
			t.Errorf("token in the log:\n%s", f.logs.String())
		}
	}
}

func TestAPIKeyConfig(t *testing.T) {
	for _, name := range []string{"API_KEY", "API_KEY_FILE", "TLS_CERT", "TLS_KEY", "TLS_CLIENT_CA", "LISTEN"} {
		t.Setenv(name, "")
		os.Unsetenv(name) // restored by t.Setenv's cleanup
	}
	dir := t.TempDir()
	file, empty := filepath.Join(dir, "key"), filepath.Join(dir, "empty")
	writeFile(t, file, []byte("\n  "+testKey+" \r\nsecond line\n"))
	writeFile(t, empty, []byte(" \n\n"))

	c, _, err := parseConfig(nil, io.Discard)
	if err != nil || c.APIKey != "" {
		t.Fatalf("default: %v %q", err, c.APIKey)
	}
	if c, _, err = parseConfig([]string{"-api-key", testKey}, io.Discard); err != nil || c.APIKey != testKey {
		t.Fatalf("flag: %v %q", err, c.APIKey)
	}
	if c, _, err = parseConfig([]string{"-api-key-file", file}, io.Discard); err != nil || c.APIKey != testKey {
		t.Fatalf("file: %v %q", err, c.APIKey)
	}
	for _, bad := range [][]string{
		{"-api-key", testKey, "-api-key-file", file},
		{"-api-key-file", empty},
		{"-api-key-file", filepath.Join(dir, "missing")},
		{"-api-key", "two words"},
	} {
		if _, _, err := parseConfig(bad, io.Discard); err == nil {
			t.Errorf("accepted %v", bad)
		}
	}
	t.Setenv("API_KEY", "from-env")
	if c, _, err = parseConfig(nil, io.Discard); err != nil || c.APIKey != "from-env" {
		t.Fatalf("env: %v %q", err, c.APIKey)
	}
	if c, _, err = parseConfig([]string{"-api-key", testKey}, io.Discard); err != nil || c.APIKey != testKey {
		t.Fatalf("flag over env: %v %q", err, c.APIKey)
	}
	if _, _, err = parseConfig([]string{"-api-key-file", file}, io.Discard); err == nil {
		t.Error("API_KEY with -api-key-file accepted")
	}
	// the usage text and the errors never show the token
	var out bytes.Buffer
	parseConfig([]string{"-h"}, &out)
	_, _, err = parseConfig([]string{"-api-key", testKey, "-api-key-file", file, "-nonsense"}, &out)
	if !strings.Contains(out.String(), "-api-key") || strings.Contains(out.String(), "from-env") ||
		strings.Contains(out.String(), testKey) || err == nil || strings.Contains(err.Error(), testKey) {
		t.Errorf("usage or error shows the token: %v\n%s", err, out.String())
	}
	os.Unsetenv("API_KEY")
	t.Setenv("API_KEY_FILE", file)
	if c, _, err = parseConfig(nil, io.Discard); err != nil || c.APIKey != testKey {
		t.Fatalf("API_KEY_FILE: %v %q", err, c.APIKey)
	}

	// the clear-text warning: token set, no TLS, listen address not loopback
	for _, tc := range []struct {
		listen, key, cert string
		want              bool
	}{
		{":8080", testKey, "", true},
		{"0.0.0.0:8080", testKey, "", true},
		{"[::]:8080", testKey, "", true},
		{"10.0.0.5:8080", testKey, "", true},
		{"example.internal:8080", testKey, "", true},
		{"127.0.0.1:8080", testKey, "", false},
		{"[::1]:8080", testKey, "", false},
		{"localhost:8080", testKey, "", false},
		{":8080", testKey, "tls.crt", false},
		{":8080", "", "", false},
	} {
		if got := apiKeyInClear(Config{Listen: tc.listen, APIKey: tc.key, TLSCert: tc.cert}); got != tc.want {
			t.Errorf("apiKeyInClear(%+v) = %v", tc, got)
		}
	}
}
