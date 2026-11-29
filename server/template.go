package main

// Qwen3 chat template, built in the front end as worker segments: special
// tokens and role names as token ids, message contents as raw text that the
// engine encodes with its BPE (the same encoder the CLI uses for -p).
//
//   <|im_start|>{role}\n{content}<|im_end|>\n     for every message
//   <|im_start|>assistant\n                         generation prompt
//   <think>\n\n</think>\n\n                         unless thinking is enabled
//
// As in the official Qwen3 template, earlier assistant messages keep only the
// text after their last </think> (leading newlines removed). For a single
// user message without thinking this produces exactly the tokens of the CLI's
// `asm-llm -p TEXT` (tok_build_chat_prompt).

import "strings"

const (
	tokImStart    = 151644
	tokImEnd      = 151645
	tokThinkStart = 151667
	tokThinkEnd   = 151668
	tokNL         = 198
	tokNL2        = 271
	tokSystem     = 8948 // "system"
	tokUser       = 872  // "user"
	tokAssistant  = 77091
)

// Message is one validated chat message.
type Message struct {
	Role    string // system | user | assistant
	Content string
}

var roleToken = map[string]uint32{"system": tokSystem, "user": tokUser, "assistant": tokAssistant}

// stripThink returns an assistant message's visible answer.
func stripThink(s string) string {
	if i := strings.LastIndex(s, "</think>"); i >= 0 {
		s = strings.TrimLeft(s[i+len("</think>"):], "\n")
	}
	return s
}

// BuildPrompt renders messages (roles already validated) as segments.
func BuildPrompt(msgs []Message, think bool) []Segment {
	var segs []Segment
	var toks []uint32
	flush := func() {
		if len(toks) > 0 {
			segs = append(segs, Segment{Kind: segTokens, Tokens: toks})
			toks = nil
		}
	}
	for _, m := range msgs {
		content := m.Content
		if m.Role == "assistant" {
			content = stripThink(content)
		}
		toks = append(toks, tokImStart, roleToken[m.Role], tokNL)
		if content != "" {
			flush()
			segs = append(segs, Segment{Kind: segText, Text: []byte(content)})
		}
		toks = append(toks, tokImEnd, tokNL)
	}
	toks = append(toks, tokImStart, tokAssistant, tokNL)
	if !think {
		toks = append(toks, tokThinkStart, tokNL2, tokThinkEnd, tokNL2)
	}
	flush()
	return segs
}
