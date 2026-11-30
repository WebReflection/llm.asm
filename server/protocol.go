package main

// Client side of the asm-llm --worker protocol (aarch64/DESIGN.md, "Worker
// mode"). All integers are little-endian; every frame is an 8-byte header
// {u32 payload length, u8 version, u8 type, u16 reserved} plus payload.

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
)

const (
	protoVersion = 1

	frameGenerate = 0x01
	frameCancel   = 0x02
	frameReady    = 0x81
	frameToken    = 0x82
	frameDone     = 0x83
	frameError    = 0x84

	flagReset = 1
	flagThink = 2
	flagSeed  = 4

	segTokens = 1
	segText   = 2
	segChat   = 3

	// Engine limits for frames it accepts (DESIGN.md).
	maxRequestPayload = 65536
	maxSegments       = 4096
	// Bound for frames the engine sends (a TOKEN carries one token's bytes).
	maxResponsePayload = 1 << 20

	stopEOS       = 1
	stopMaxTokens = 2
	stopCtxFull   = 3
	stopCancelled = 4
	stopError     = 5

	doneCtxReset    = 1
	doneKVDiscarded = 2

	errFrame     = 1
	errVersion   = 2
	errTooLarge  = 3
	errType      = 4
	errField     = 5
	errSegment   = 6
	errToken     = 7
	errPromptLen = 8
	errEmpty     = 9
	errProtocol  = 10
	errTruncated = 11
)

// Segment is one piece of a prompt: token ids, raw text (BPE without
// template) or a user turn wrapped by the engine's built-in chat template.
type Segment struct {
	Kind   uint32
	Tokens []uint32
	Text   []byte
}

// GenRequest is one GENERATE frame.
type GenRequest struct {
	Segments    []Segment
	MaxTokens   uint32
	Temperature float32
	TopP        float32
	Seed        uint64
	UseSeed     bool
	Reset       bool
	Think       bool
}

// ReadyInfo is the engine's READY frame. Tmpl is set when the engine loaded an
// .asmbin v3 model (Qwen3.5), whose READY frame carries its template ids.
type ReadyInfo struct {
	Version, Vocab, MaxSeq, MaxPrompt, MaxGen, EOS1, EOS2, Threads, Pool uint32
	Tmpl                                                                 *TemplateIDs
}

// Done is the engine's DONE frame.
type Done struct {
	Stop, Flags, NPrompt, NGen uint32
	PrefillNS, DecodeNS        uint64
	Pos, MaxSeq                uint32
}

// EngineError is an ERROR frame.
type EngineError struct {
	Code uint32
	Msg  string
}

func (e *EngineError) Error() string { return fmt.Sprintf("engine error %d: %s", e.Code, e.Msg) }

// BadRequest reports whether the error rejects the request content (as
// opposed to a protocol or framing failure).
func (e *EngineError) BadRequest() bool {
	switch e.Code {
	case errField, errSegment, errToken, errPromptLen, errEmpty:
		return true
	}
	return false
}

var errPayloadTooLarge = errors.New("request does not fit in one worker frame")

func appendFrameHeader(b []byte, typ byte, n int) []byte {
	b = binary.LittleEndian.AppendUint32(b, uint32(n))
	return append(b, protoVersion, typ, 0, 0)
}

// Encode returns the complete GENERATE frame.
func (r *GenRequest) Encode() ([]byte, error) {
	if len(r.Segments) == 0 || len(r.Segments) > maxSegments {
		return nil, fmt.Errorf("segment count %d out of range", len(r.Segments))
	}
	n := 32
	for _, s := range r.Segments {
		n += 8
		if s.Kind == segTokens {
			n += 4 * len(s.Tokens)
		} else {
			n += len(s.Text)
		}
		if n > maxRequestPayload {
			return nil, errPayloadTooLarge
		}
	}
	var flags uint32
	if r.Reset {
		flags |= flagReset
	}
	if r.Think {
		flags |= flagThink
	}
	if r.UseSeed {
		flags |= flagSeed
	}
	b := make([]byte, 0, 8+n)
	b = appendFrameHeader(b, frameGenerate, n)
	b = binary.LittleEndian.AppendUint32(b, flags)
	b = binary.LittleEndian.AppendUint32(b, r.MaxTokens)
	b = binary.LittleEndian.AppendUint32(b, math.Float32bits(r.Temperature))
	b = binary.LittleEndian.AppendUint32(b, math.Float32bits(r.TopP))
	b = binary.LittleEndian.AppendUint64(b, r.Seed)
	b = binary.LittleEndian.AppendUint32(b, uint32(len(r.Segments)))
	b = binary.LittleEndian.AppendUint32(b, 0)
	for _, s := range r.Segments {
		b = binary.LittleEndian.AppendUint32(b, s.Kind)
		if s.Kind == segTokens {
			b = binary.LittleEndian.AppendUint32(b, uint32(len(s.Tokens)))
			for _, t := range s.Tokens {
				b = binary.LittleEndian.AppendUint32(b, t)
			}
		} else {
			b = binary.LittleEndian.AppendUint32(b, uint32(len(s.Text)))
			b = append(b, s.Text...)
		}
	}
	return b, nil
}

func cancelFrame() []byte { return appendFrameHeader(nil, frameCancel, 0) }

type frame struct {
	typ     byte
	payload []byte
}

// readFrame reads and validates one engine -> front end frame.
func readFrame(r io.Reader) (frame, error) {
	var h [8]byte
	if _, err := io.ReadFull(r, h[:]); err != nil {
		return frame{}, err
	}
	n := binary.LittleEndian.Uint32(h[0:4])
	if h[4] != protoVersion || h[6] != 0 || h[7] != 0 {
		return frame{}, fmt.Errorf("bad frame header % x", h)
	}
	if n > maxResponsePayload {
		return frame{}, fmt.Errorf("frame of %d bytes exceeds limit", n)
	}
	p := make([]byte, n)
	if _, err := io.ReadFull(r, p); err != nil {
		if err == io.EOF {
			err = io.ErrUnexpectedEOF
		}
		return frame{}, err
	}
	return frame{typ: h[5], payload: p}, nil
}

// parseReady reads the 36-byte READY payload, or the 76-byte one of a v3
// model: 10 more u32 (ids of <|im_start|>, <|im_end|>, <think>, </think>,
// "user", "assistant", "\n", "\n\n"; the sampling limit; 1 if thinking
// appends "<think>\n" to the prompt).
func parseReady(p []byte) (ReadyInfo, error) {
	if len(p) != 36 && len(p) != 76 {
		return ReadyInfo{}, fmt.Errorf("READY payload %d bytes", len(p))
	}
	u := func(i int) uint32 { return binary.LittleEndian.Uint32(p[4*i:]) }
	ri := ReadyInfo{Version: u(0), Vocab: u(1), MaxSeq: u(2), MaxPrompt: u(3), MaxGen: u(4), EOS1: u(5), EOS2: u(6),
		Threads: u(7), Pool: u(8)}
	if len(p) == 76 {
		ri.Tmpl = &TemplateIDs{ImStart: u(9), ImEnd: u(10), ThinkStart: u(11), ThinkEnd: u(12), User: u(13),
			Assistant: u(14), NL: u(15), NL2: u(16), Limit: u(17), ThinkNL: u(18) != 0}
	}
	if ri.Version != protoVersion {
		return ri, fmt.Errorf("engine speaks protocol %d, want %d", ri.Version, protoVersion)
	}
	return ri, nil
}

func parseToken(p []byte) (uint32, []byte, error) {
	if len(p) < 8 || uint64(len(p)) != 8+uint64(binary.LittleEndian.Uint32(p[4:8])) {
		return 0, nil, fmt.Errorf("malformed TOKEN frame (%d bytes)", len(p))
	}
	return binary.LittleEndian.Uint32(p[0:4]), p[8:], nil
}

func parseDone(p []byte) (Done, error) {
	if len(p) != 40 {
		return Done{}, fmt.Errorf("DONE payload %d bytes", len(p))
	}
	le := binary.LittleEndian
	return Done{
		Stop: le.Uint32(p[0:]), Flags: le.Uint32(p[4:]), NPrompt: le.Uint32(p[8:]), NGen: le.Uint32(p[12:]),
		PrefillNS: le.Uint64(p[16:]), DecodeNS: le.Uint64(p[24:]), Pos: le.Uint32(p[32:]), MaxSeq: le.Uint32(p[36:]),
	}, nil
}

func parseError(p []byte) (*EngineError, error) {
	if len(p) < 8 || uint64(len(p)) != 8+uint64(binary.LittleEndian.Uint32(p[4:8])) {
		return nil, fmt.Errorf("malformed ERROR frame (%d bytes)", len(p))
	}
	return &EngineError{Code: binary.LittleEndian.Uint32(p[0:4]), Msg: string(p[8:])}, nil
}
