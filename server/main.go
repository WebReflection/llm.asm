// Command server is the HTTP front end for the asm-llm engine: it runs
// `asm-llm --worker` as a supervised child and serves an OpenAI-compatible
// chat completions API. Standard library only.
package main

import (
	"context"
	"crypto/tls"
	"errors"
	"flag"
	"fmt"
	"io"
	stdlog "log"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"time"
)

// Config: every flag also reads an environment variable (flag wins).
type Config struct {
	Listen             string
	EnginePath         string
	EngineRun          string
	ModelPath          string
	ModelName          string
	Threads            int
	CtxLen             int
	QueueSize          int
	RequestTimeout     time.Duration
	ShutdownTimeout    time.Duration
	StartupTimeout     time.Duration
	CancelTimeout      time.Duration
	WriteTimeout       time.Duration
	MaxBodyBytes       int64
	MaxMessages        int
	DefaultMaxTokens   int
	DefaultTemperature float64
	DefaultTopP        float64
	RetryAfter         int
	LogFormat          string
	TLSCert            string
	TLSKey             string
	TLSClientCA        string
	TLSReload          time.Duration
	APIKey             string // the bearer token itself, from -api-key or the file
	APIKeyFile         string
	KevHead            string // head file of a Kev model: enables POST /v1/systemone
}

func env(name, def string) string {
	if v, ok := os.LookupEnv(name); ok {
		return v
	}
	return def
}

func parseConfig(args []string, out io.Writer) (Config, bool, error) {
	var c Config
	fs := flag.NewFlagSet("server", flag.ContinueOnError)
	fs.SetOutput(out)
	str := func(p *string, name, envName, def, usage string) {
		fs.StringVar(p, name, env(envName, def), usage+" (env "+envName+")")
	}
	var ints = map[string]*int{}
	num := func(p *int, name, envName string, def int, usage string) {
		ints[envName] = p
		*p = def
		fs.Func(name, fmt.Sprintf("%s (env %s, default %d)", usage, envName, def), func(s string) error {
			v, err := strconv.Atoi(s)
			*p = v
			return err
		})
	}
	durs := map[string]*time.Duration{}
	dur := func(p *time.Duration, name, envName string, def time.Duration, usage string) {
		durs[envName] = p
		*p = def
		fs.Func(name, fmt.Sprintf("%s (env %s, default %s)", usage, envName, def), func(s string) error {
			v, err := time.ParseDuration(s)
			*p = v
			return err
		})
	}
	flts := map[string]*float64{}
	flt := func(p *float64, name, envName string, def float64, usage string) {
		flts[envName] = p
		*p = def
		fs.Func(name, fmt.Sprintf("%s (env %s, default %g)", usage, envName, def), func(s string) error {
			v, err := strconv.ParseFloat(s, 64)
			*p = v
			return err
		})
	}
	var maxBody int
	str(&c.Listen, "listen", "LISTEN", ":8080", "listen address")
	str(&c.EnginePath, "engine", "ENGINE_PATH", "/asm-llm", "asm-llm binary")
	str(&c.EngineRun, "engine-run", "ENGINE_RUN", "", "runner prefix for the engine, e.g. 'qemu-aarch64 -cpu max'")
	str(&c.ModelPath, "model", "MODEL_PATH", "/model/model.asmbin", ".asmbin model")
	str(&c.ModelName, "model-name", "MODEL_NAME", "qwen3-0.6b", "model id served by the API")
	str(&c.LogFormat, "log-format", "LOG_FORMAT", "text", "log format: text or json")
	str(&c.TLSCert, "tls-cert", "TLS_CERT", "", "certificate file (PEM, leaf first); with -tls-key the server serves HTTPS")
	str(&c.TLSKey, "tls-key", "TLS_KEY", "", "private key file (PEM) of -tls-cert")
	str(&c.TLSClientCA, "tls-client-ca", "TLS_CLIENT_CA", "", "CA file (PEM): require a client certificate signed by it (needs -tls-cert and -tls-key)")
	str(&c.APIKeyFile, "api-key-file", "API_KEY_FILE", "", "file with the bearer token (its first line); not together with -api-key")
	str(&c.KevHead, "kev-head", "KEV_HEAD", "", "head file of a Kev decision model (written by export_weights.py --kev as MODEL.kev): enables POST /v1/systemone")
	// not through str: the usage text shows a default, and the token must not appear there
	c.APIKey = os.Getenv("API_KEY")
	fs.Func("api-key", "bearer token: require 'Authorization: Bearer <token>' except on /healthz and /readyz (env API_KEY)", func(v string) error {
		c.APIKey = v
		return nil
	})
	num(&c.Threads, "threads", "THREADS", 0, "engine threads (-t), 0 = automatic: usable CPUs (affinity mask and cgroup CPU quota) - 1, at most 32")
	num(&c.CtxLen, "ctx", "CTX_LEN", 2048, "context length (KV cache) in tokens")
	num(&c.QueueSize, "queue", "QUEUE_SIZE", 4, "requests that may wait for the engine")
	num(&maxBody, "max-body", "MAX_BODY_BYTES", 1<<20, "maximum request body size")
	num(&c.MaxMessages, "max-messages", "MAX_MESSAGES", 256, "maximum messages per request")
	num(&c.DefaultMaxTokens, "default-max-tokens", "DEFAULT_MAX_TOKENS", 512, "max_tokens when the request has none")
	num(&c.RetryAfter, "retry-after", "RETRY_AFTER", 1, "Retry-After seconds on 503")
	flt(&c.DefaultTemperature, "default-temperature", "DEFAULT_TEMPERATURE", 0, "temperature when the request has none (0 = greedy, as the CLI)")
	flt(&c.DefaultTopP, "default-top-p", "DEFAULT_TOP_P", 0.95, "top_p when the request has none (as the CLI)")
	dur(&c.RequestTimeout, "request-timeout", "REQUEST_TIMEOUT", 5*time.Minute, "per-request limit including queueing")
	dur(&c.ShutdownTimeout, "shutdown-timeout", "SHUTDOWN_TIMEOUT", 25*time.Second, "time to finish in-flight requests on SIGTERM")
	dur(&c.StartupTimeout, "startup-timeout", "ENGINE_STARTUP_TIMEOUT", 2*time.Minute, "time for the engine to load the model")
	dur(&c.CancelTimeout, "cancel-timeout", "ENGINE_CANCEL_TIMEOUT", 10*time.Second, "time for the engine to stop after a cancel before it is killed")
	dur(&c.WriteTimeout, "write-timeout", "WRITE_TIMEOUT", 30*time.Second, "time one write of an answer may wait for the client to read; after it the connection is dropped and its request cancelled")
	dur(&c.TLSReload, "tls-reload", "TLS_RELOAD", 30*time.Second, "how often the certificate and key files are checked for a change")
	healthcheck := fs.Bool("healthcheck", false, "probe GET /readyz on the listen port and exit 0 (ready) or 1")

	// environment for the numeric settings, before flags override them
	for name, p := range ints {
		if v, ok := os.LookupEnv(name); ok {
			n, err := strconv.Atoi(v)
			if err != nil {
				return c, false, fmt.Errorf("%s=%q: %v", name, v, err)
			}
			*p = n
		}
	}
	for name, p := range durs {
		if v, ok := os.LookupEnv(name); ok {
			d, err := time.ParseDuration(v)
			if err != nil {
				return c, false, fmt.Errorf("%s=%q: %v", name, v, err)
			}
			*p = d
		}
	}
	for name, p := range flts {
		if v, ok := os.LookupEnv(name); ok {
			f, err := strconv.ParseFloat(v, 64)
			if err != nil {
				return c, false, fmt.Errorf("%s=%q: %v", name, v, err)
			}
			*p = f
		}
	}
	if err := fs.Parse(args); err != nil {
		return c, false, err
	}
	if fs.NArg() > 0 {
		return c, false, fmt.Errorf("unexpected arguments: %v", fs.Args())
	}
	c.MaxBodyBytes = int64(maxBody)
	switch {
	case c.Threads < 0 || c.Threads > 64:
		return c, false, errors.New("threads must be 0..64")
	case c.CtxLen < 1:
		return c, false, errors.New("ctx must be >= 1")
	case c.QueueSize < 0:
		return c, false, errors.New("queue must be >= 0")
	case c.MaxBodyBytes < 1024:
		return c, false, errors.New("max-body must be >= 1024")
	case c.MaxMessages < 1:
		return c, false, errors.New("max-messages must be >= 1")
	case c.DefaultMaxTokens < 1 || c.DefaultMaxTokens > 8192:
		return c, false, errors.New("default-max-tokens must be 1..8192")
	case c.DefaultTemperature < 0 || c.DefaultTemperature > 2:
		return c, false, errors.New("default-temperature must be 0..2")
	case !(c.DefaultTopP > 0 && c.DefaultTopP <= 1):
		return c, false, errors.New("default-top-p must be in (0, 1]")
	case c.RequestTimeout <= 0 || c.ShutdownTimeout <= 0 || c.StartupTimeout <= 0 || c.CancelTimeout <= 0 || c.WriteTimeout <= 0:
		return c, false, errors.New("timeouts must be positive")
	case c.LogFormat != "text" && c.LogFormat != "json":
		return c, false, errors.New("log-format must be text or json")
	case (c.TLSCert == "") != (c.TLSKey == ""):
		return c, false, errors.New("tls-cert and tls-key must be given together")
	case c.TLSClientCA != "" && c.TLSCert == "":
		return c, false, errors.New("tls-client-ca needs tls-cert and tls-key")
	case c.TLSReload < time.Second:
		return c, false, errors.New("tls-reload must be >= 1s")
	case c.APIKey != "" && c.APIKeyFile != "":
		return c, false, errors.New("api-key and api-key-file must not be given together")
	}
	if c.APIKeyFile != "" {
		key, err := readAPIKey(c.APIKeyFile)
		if err != nil {
			return c, false, fmt.Errorf("api-key-file: %v", err)
		}
		c.APIKey = key
	}
	if strings.ContainsAny(c.APIKey, " \t\r\n") {
		return c, false, errors.New("api-key must not contain blanks or line breaks")
	}
	return c, *healthcheck, nil
}

func engineArgv(c Config) []string {
	argv := strings.Fields(c.EngineRun)
	argv = append(argv, c.EnginePath, "-m", c.ModelPath, "-c", strconv.Itoa(c.CtxLen))
	n := c.Threads
	if n == 0 {
		// The engines' automatic rule (upstream's): one thread less than
		// the usable CPUs (affinity mask and cgroup CPU quota), at least 1,
		// at most 32. Passed explicitly so the count is logged and fixed.
		n = defaultThreads(cpuCount())
	}
	argv = append(argv, "-t", strconv.Itoa(n))
	return append(argv, "--worker")
}

// probe implements -healthcheck for container HEALTHCHECK without a shell.
// With TLS it asks over HTTPS without verifying the certificate: the probe
// goes to this host's own listener, sends nothing secret and only reads the
// status, and the certificate need not name the loopback address.
func probe(c Config) int {
	host, port, err := net.SplitHostPort(c.Listen)
	if err != nil {
		fmt.Fprintln(os.Stderr, "healthcheck:", err)
		return 1
	}
	if host == "" || host == "0.0.0.0" || host == "::" {
		host = "127.0.0.1"
	}
	client := &http.Client{Timeout: 3 * time.Second}
	scheme := "http"
	if c.TLSCert != "" {
		scheme = "https"
		client.Transport = &http.Transport{TLSClientConfig: &tls.Config{InsecureSkipVerify: true}}
	}
	resp, err := client.Get(scheme + "://" + net.JoinHostPort(host, port) + "/readyz")
	if err != nil {
		fmt.Fprintln(os.Stderr, "healthcheck:", err)
		return 1
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		fmt.Fprintln(os.Stderr, "healthcheck: status", resp.StatusCode)
		return 1
	}
	return 0
}

func newHTTPServer(cfg Config, h http.Handler, tlsConf *tls.Config, baseCtx context.Context, log *slog.Logger) *http.Server {
	hs := &http.Server{
		Addr:              cfg.Listen,
		Handler:           h,
		ReadHeaderTimeout: 10 * time.Second,
		ReadTimeout:       60 * time.Second,
		IdleTimeout:       120 * time.Second,
		MaxHeaderBytes:    64 << 10,
		BaseContext:       func(net.Listener) context.Context { return baseCtx },
		TLSConfig:         tlsConf,
	}
	if tlsConf != nil {
		hs.ErrorLog = stdlog.New(tlsErrorLog{log}, "", 0)
	}
	return hs
}

func main() {
	cfg, healthcheck, err := parseConfig(os.Args[1:], os.Stderr)
	if err != nil {
		if errors.Is(err, flag.ErrHelp) {
			os.Exit(0)
		}
		fmt.Fprintln(os.Stderr, "server:", err)
		os.Exit(2)
	}
	if healthcheck {
		os.Exit(probe(cfg))
	}
	var handler slog.Handler = slog.NewTextHandler(os.Stderr, nil)
	if cfg.LogFormat == "json" {
		handler = slog.NewJSONHandler(os.Stderr, nil)
	}
	log := slog.New(handler)

	tlsConf, reloader, err := newTLSConfig(cfg, log)
	if err != nil {
		log.Error("tls", "err", err)
		os.Exit(1)
	}

	pid1 := os.Getpid() == 1
	reaper := NewReaper(pid1)
	sup := NewSupervisor(SupervisorConfig{
		Argv: engineArgv(cfg), StartupTimeout: cfg.StartupTimeout, CancelTimeout: cfg.CancelTimeout,
		StopTimeout: 5 * time.Second, BackoffMin: 500 * time.Millisecond, BackoffMax: 30 * time.Second,
		StableAfter: time.Minute,
	}, reaper, log)
	go sup.Run()

	srv := NewServer(cfg, sup, log)
	if cfg.KevHead != "" {
		if srv.kev, err = loadKevHead(cfg.KevHead, cfg.ModelPath); err != nil {
			log.Error("kev head", "err", err)
			os.Exit(1)
		}
		log.Info("kev head", "base", srv.kev.Base, "dim", srv.kev.Dim, "head_dim", srv.kev.HeadDim,
			"temperature", srv.kev.Temperature)
	}
	baseCtx, cancelAll := context.WithCancel(context.Background())
	hs := newHTTPServer(cfg, srv.Handler(), tlsConf, baseCtx, log)
	if reloader != nil {
		go reloader.watch(baseCtx, cfg.TLSReload)
	}
	ln, err := net.Listen("tcp", cfg.Listen)
	if err != nil {
		log.Error("listen", "err", err)
		os.Exit(1)
	}
	log.Info("listening", "addr", ln.Addr().String(), "engine", strings.Join(engineArgv(cfg), " "), "pid1", pid1,
		"tls", tlsConf != nil, "client_certs", cfg.TLSClientCA != "", "api_key", cfg.APIKey != "")
	if apiKeyInClear(cfg) {
		log.Warn("the bearer token crosses the network in clear text: API_KEY is set, TLS is off and the listen address is not loopback")
	}
	serveErr := make(chan error, 1)
	go func() { serveErr <- serve(hs, ln) }()

	sigs := make(chan os.Signal, 2)
	signal.Notify(sigs, syscall.SIGTERM, syscall.SIGINT)
	select {
	case sig := <-sigs:
		log.Info("shutting down", "signal", sig.String(), "deadline", cfg.ShutdownTimeout.String())
	case err := <-serveErr:
		log.Error("serve", "err", err)
	}
	// Stop accepting, fail readiness, let in-flight requests finish; at the
	// deadline cancel them (which cancels the engine request), then stop the
	// engine (EOF on its stdin, then SIGTERM, then SIGKILL).
	srv.draining.Store(true)
	ctx, cancel := context.WithTimeout(context.Background(), cfg.ShutdownTimeout)
	if err := hs.Shutdown(ctx); err != nil {
		log.Warn("deadline reached; cancelling in-flight requests")
		cancelAll()
		ctx2, cancel2 := context.WithTimeout(context.Background(), cfg.CancelTimeout+time.Second)
		_ = hs.Shutdown(ctx2)
		cancel2()
		hs.Close()
	}
	cancel()
	cancelAll()
	sup.Stop()
	log.Info("stopped")
}
