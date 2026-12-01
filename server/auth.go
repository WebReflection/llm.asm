package main

// Bearer token, as the bare-metal image's token=: with API_KEY set every
// request needs "Authorization: Bearer <token>", except the health endpoints.

import (
	"crypto/sha256"
	"crypto/subtle"
	"errors"
	"net"
	"net/http"
	"os"
	"strings"
)

// readAPIKey -> the first line of the file, without surrounding blanks.
func readAPIKey(file string) (string, error) {
	b, err := os.ReadFile(file)
	if err != nil {
		return "", err
	}
	line, _, _ := strings.Cut(strings.TrimLeft(string(b), " \t\r\n"), "\n")
	if line = strings.TrimSpace(line); line == "" {
		return "", errors.New(file + ": empty")
	}
	return line, nil
}

// requireAPIKey answers 401 unless the request carries the token. GET
// /healthz and GET /readyz are exempt. The comparison is of two digests in
// constant time, so its duration says nothing about the token or its length.
// With client certificates required as well, a request needs both; the
// certificate is checked first.
func requireAPIKey(key string, next http.Handler) http.Handler {
	want := sha256.Sum256([]byte(key))
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodGet && (r.URL.Path == "/healthz" || r.URL.Path == "/readyz") {
			next.ServeHTTP(w, r)
			return
		}
		scheme, token, _ := strings.Cut(r.Header.Get("Authorization"), " ")
		got := sha256.Sum256([]byte(strings.TrimSpace(token)))
		if !strings.EqualFold(scheme, "Bearer") || subtle.ConstantTimeCompare(got[:], want[:]) != 1 {
			w.Header().Set("WWW-Authenticate", "Bearer")
			writeError(w, http.StatusUnauthorized, "invalid_request_error", "invalid_api_key", "", "missing or wrong bearer token")
			return
		}
		next.ServeHTTP(w, r)
	})
}

// apiKeyInClear: a token is set, TLS is off and the listen address is not a
// loopback address, so the token can be read on the network.
func apiKeyInClear(c Config) bool {
	if c.APIKey == "" || c.TLSCert != "" {
		return false
	}
	host, _, err := net.SplitHostPort(c.Listen)
	if err != nil {
		return true
	}
	if host == "localhost" {
		return false
	}
	ip := net.ParseIP(host)
	return ip == nil || !ip.IsLoopback()
}
