package main

import (
	"fmt"
	"net"
	"strings"
	"testing"
	"time"
)

// A client that sends a request and never reads the answer must not keep the
// engine: every write has WriteTimeout to reach the client's socket.
func TestStalledReaderReleasesEngine(t *testing.T) {
	for _, stream := range []bool{true, false} {
		// far more than the socket buffers of a loopback connection hold
		tokens := make([]string, 2000)
		for i := range tokens {
			tokens[i] = strings.Repeat("x", 16384)
		}
		f := newFake(tokens...)
		f.started = make(chan struct{})
		s, ts := newTestServer(t, f, func(c *Config) {
			c.WriteTimeout = 300 * time.Millisecond
			c.RequestTimeout = time.Minute
		})
		conn, err := net.Dial("tcp", ts.Listener.Addr().String())
		if err != nil {
			t.Fatal(err)
		}
		defer conn.Close()
		body := fmt.Sprintf(`{"messages":[{"role":"user","content":"hi"}],"max_tokens":8192,"stream":%v}`, stream)
		fmt.Fprintf(conn, "POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s",
			len(body), body)
		select {
		case <-f.started:
		case <-time.After(5 * time.Second):
			t.Fatalf("stream=%v: the request never reached the engine", stream)
		}
		// the client reads nothing; the engine must come free by itself
		deadline := time.Now().Add(10 * time.Second)
		for s.queue.InFlight() != 0 && time.Now().Before(deadline) {
			time.Sleep(20 * time.Millisecond)
		}
		if s.queue.InFlight() != 0 {
			t.Fatalf("stream=%v: a client that does not read still holds the engine after 10 s", stream)
		}
	}
}
