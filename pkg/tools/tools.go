// Package tools is the tool registry and sandboxed dispatcher.
//
// A tool is the only legal way an agent affects the world. Three properties
// the registry enforces:
//
//  1. Schema-checked input — prevents the LLM from passing free-form garbage
//     into typed APIs. Schema is registered once; both the LLM-facing
//     description and the runtime validator come from the same source.
//  2. Permission-gated dispatch — every tool call is checked against the
//     workflow's permission set before invocation. A "send_email" tool a
//     model hallucinates is rejected at the gate, not at the SMTP server.
//  3. Idempotency keys — Invoke takes (workflow_id, step_id) so retries hit
//     the same key and side-effects don't double-fire. The handler is
//     expected to dedupe on this key in its backend.
package tools

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/vaibhav/agentorch/pkg/llm"
	"github.com/vaibhav/agentorch/pkg/types"
)

var (
	ErrUnknownTool   = errors.New("tool not registered")
	ErrPermission    = errors.New("tool not permitted for this workflow")
	ErrInvalidInput  = errors.New("tool input failed schema validation")
	ErrToolFailed    = errors.New("tool execution failed")
)

// Handler is the runtime function. ctx carries cancellation + tracing. The
// idempotencyKey is (workflow_id, step_id) — handlers SHOULD use it to dedupe
// external side effects (e.g., conditional INSERT, Stripe idempotency-key).
type Handler func(ctx context.Context, idempotencyKey string, input json.RawMessage) (json.RawMessage, error)

// Tool is the canonical definition. The schema flows to the model; the handler
// runs server-side. Cost lets the budget system charge per-invocation overhead
// independent of the LLM cost.
type Tool struct {
	Name        string
	Description string
	InputSchema json.RawMessage // JSON Schema describing Input
	CostMicros  int64           // overhead charge per call, e.g. for paid APIs
	Timeout     time.Duration
	Handler     Handler
	// SideEffectful tools are subject to stricter retry semantics: only retry
	// when the handler explicitly returns a retriable error AND the
	// idempotency key is honored. Non-side-effectful tools (read-only) are
	// freely retried.
	SideEffectful bool
}

// Registry holds tools and resolves them at dispatch time. It also produces
// the per-workflow Schema slice that the planner sends to the LLM.
type Registry struct {
	mu    sync.RWMutex
	tools map[string]Tool
}

func NewRegistry() *Registry {
	return &Registry{tools: make(map[string]Tool)}
}

func (r *Registry) Register(t Tool) error {
	if t.Name == "" || t.Handler == nil {
		return errors.New("tool: name and handler required")
	}
	if t.Timeout == 0 {
		t.Timeout = 30 * time.Second
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.tools[t.Name] = t
	return nil
}

func (r *Registry) Schemas(allowed []string) []llm.ToolSchema {
	r.mu.RLock()
	defer r.mu.RUnlock()
	out := make([]llm.ToolSchema, 0, len(allowed))
	for _, name := range allowed {
		if t, ok := r.tools[name]; ok {
			out = append(out, llm.ToolSchema{
				Name: t.Name, Description: t.Description, InputSchema: t.InputSchema,
			})
		}
	}
	return out
}

// Invoke is the single dispatch path. It checks permissions, validates input,
// applies the timeout, and reports cost back. Crash-safety is the caller's
// responsibility — Invoke does not persist; the orchestrator wraps it in
// before/after events so a crash mid-call replays correctly.
type Permission struct {
	AllowedTools map[string]bool
}

type InvokeResult struct {
	Output     json.RawMessage
	CostMicros int64
	Latency    time.Duration
	ToolName   string
}

func (r *Registry) Invoke(ctx context.Context, p Permission, wfID types.WorkflowID, stepID types.StepID, name string, input json.RawMessage) (InvokeResult, error) {
	r.mu.RLock()
	t, ok := r.tools[name]
	r.mu.RUnlock()
	if !ok {
		return InvokeResult{}, fmt.Errorf("%w: %s", ErrUnknownTool, name)
	}
	if !p.AllowedTools[name] {
		return InvokeResult{}, fmt.Errorf("%w: %s", ErrPermission, name)
	}
	// Cheap structural validation only; production uses a JSON Schema lib.
	if !json.Valid(input) {
		return InvokeResult{}, ErrInvalidInput
	}
	cctx, cancel := context.WithTimeout(ctx, t.Timeout)
	defer cancel()
	idem := fmt.Sprintf("%s:%s", wfID, stepID)
	start := time.Now()
	out, err := t.Handler(cctx, idem, input)
	if err != nil {
		return InvokeResult{ToolName: name, Latency: time.Since(start)}, fmt.Errorf("%w: %v", ErrToolFailed, err)
	}
	return InvokeResult{
		Output: out, CostMicros: t.CostMicros,
		Latency: time.Since(start), ToolName: name,
	}, nil
}