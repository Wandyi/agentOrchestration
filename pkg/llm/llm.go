// Package llm wraps the model provider. The orchestrator never imports a
// specific SDK directly — everything goes through Client so we can:
//
//   - Multiplex providers (Anthropic / OpenAI / self-hosted) behind one shape.
//   - Enforce per-tenant token & dollar caps before dispatch.
//   - Mock determinately in tests by injecting a scripted Client.
//   - Insert prompt-cache, semantic-cache, and request-coalescing layers
//     without touching agent code.
package llm

import (
	"context"
	"encoding/json"
	"errors"
	"sync"
	"time"

	"github.com/vaibhav/agentorch/pkg/types"
)

// Request is the model-call shape the planner emits. Tools are listed by name;
// the registry resolves them. Stop conditions are model-agnostic.
type Request struct {
	Model    string         `json:"model"`
	System   string         `json:"system"`
	Messages []Message      `json:"messages"`
	Tools    []ToolSchema   `json:"tools,omitempty"`
	MaxTokens int           `json:"max_tokens"`
	Temperature float32     `json:"temperature"`
	Tenant   types.TenantID `json:"tenant"`
}

type Message struct {
	Role    string `json:"role"` // system | user | assistant | tool
	Content string `json:"content"`
	// ToolUse / ToolResult are present when the assistant invokes a tool or a
	// tool returns. Multiple per turn are allowed (parallel tool use).
	ToolUse    *ToolUse    `json:"tool_use,omitempty"`
	ToolResult *ToolResult `json:"tool_result,omitempty"`
}

type ToolUse struct {
	ID    string          `json:"id"`
	Name  string          `json:"name"`
	Input json.RawMessage `json:"input"`
}

type ToolResult struct {
	ID      string `json:"id"`
	Output  string `json:"output"`
	IsError bool   `json:"is_error"`
}

// ToolSchema is what the model sees. The registry produces this from the
// canonical Tool definition so we have one source of truth for parameter
// shapes — drift between docs and runtime is the most common cause of tool
// misuse in production.
type ToolSchema struct {
	Name        string          `json:"name"`
	Description string          `json:"description"`
	InputSchema json.RawMessage `json:"input_schema"` // JSON Schema
}

// Response is what the planner reads back. Cost is filled by the client so
// upstream code never has to know provider-specific pricing rules.
type Response struct {
	Content     string    `json:"content"`
	ToolUses    []ToolUse `json:"tool_uses,omitempty"`
	StopReason  string    `json:"stop_reason"` // end_turn | tool_use | max_tokens | budget
	InputTokens int       `json:"input_tokens"`
	OutputTokens int      `json:"output_tokens"`
	CostMicros  int64     `json:"cost_micros"`
	CachedHit   bool      `json:"cached_hit"`
	Latency     time.Duration `json:"latency"`
}

// Client is the only LLM surface the rest of the platform touches. Replace
// the impl to wire a real provider; keep the interface the same.
type Client interface {
	Call(ctx context.Context, req Request) (Response, error)
}

var ErrBudget = errors.New("llm budget exhausted")

// MockClient is the demo / test implementation. It maintains a scripted set of
// responses keyed by the last user message. Unmatched requests get a default
// "DONE" so a runaway demo can't loop forever.
type MockClient struct {
	mu       sync.Mutex
	scripts  map[string]Response
	calls    int
	defResp  Response
	latency  time.Duration
}

func NewMockClient() *MockClient {
	return &MockClient{
		scripts: make(map[string]Response),
		defResp: Response{
			Content:    "DONE",
			StopReason: "end_turn",
			InputTokens: 50, OutputTokens: 10,
			CostMicros: 100, // $0.0001
		},
		latency: 5 * time.Millisecond,
	}
}

// Script registers a canned response for a prompt suffix. Match is "last user
// message contains key" — keeps tests readable without full prompt fixtures.
func (m *MockClient) Script(triggerSubstring string, resp Response) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.scripts[triggerSubstring] = resp
}

func (m *MockClient) Call(ctx context.Context, req Request) (Response, error) {
	select {
	case <-ctx.Done():
		return Response{}, ctx.Err()
	case <-time.After(m.latency):
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.calls++
	last := ""
	for i := len(req.Messages) - 1; i >= 0; i-- {
		if req.Messages[i].Role == "user" {
			last = req.Messages[i].Content
			break
		}
	}
	for trigger, resp := range m.scripts {
		if contains(last, trigger) {
			resp.Latency = m.latency
			return resp, nil
		}
	}
	out := m.defResp
	out.Latency = m.latency
	return out, nil
}

func (m *MockClient) Calls() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.calls
}

func contains(haystack, needle string) bool {
	if needle == "" {
		return false
	}
	for i := 0; i+len(needle) <= len(haystack); i++ {
		if haystack[i:i+len(needle)] == needle {
			return true
		}
	}
	return false
}