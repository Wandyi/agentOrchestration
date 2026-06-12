// Package agent implements the per-step agent loop: plan → act → observe.
//
// The loop is deliberately a single iteration's worth of work. The
// orchestrator calls Step() once per claimed workflow, the loop appends events
// + checkpoints, and returns an Outcome that tells the orchestrator what to
// do next: enqueue (more work to do), park (waiting on something external),
// or finish (terminal). This makes every step independently restartable.
package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"time"

	"github.com/vaibhav/agentorch/pkg/budget"
	"github.com/vaibhav/agentorch/pkg/llm"
	"github.com/vaibhav/agentorch/pkg/observability"
	"github.com/vaibhav/agentorch/pkg/retry"
	"github.com/vaibhav/agentorch/pkg/tools"
	"github.com/vaibhav/agentorch/pkg/types"
)

// Definition is the per-agent configuration: how to plan, which tools to
// expose, how to retrieve memory. This is registered once per agent kind and
// referenced by the workflow's AgentID.
type Definition struct {
	ID            types.AgentID
	Model         string
	SystemPrompt  string
	AllowedTools  []string
	MaxRecallK    int           // semantic-recall fan-in
	MaxRecentK    int           // working-memory fan-in
	StepTimeout   time.Duration // hard ceiling per step
	RetryPolicy   retry.Policy
}

type Outcome struct {
	// NextAction tells the orchestrator how to schedule next.
	NextAction NextAction
	// SleepUntil is set when NextAction == Sleep.
	SleepUntil time.Time
	// ApprovalID is set when NextAction == WaitApproval.
	ApprovalID string
	// FinalResult is set when NextAction == Finish.
	FinalResult json.RawMessage
	// Events to append in this step. Includes step.started/completed bookends.
	Events []types.Event
	// SpentDelta is the cost incurred this step (LLM + tools).
	SpentDelta types.Budget
}

type NextAction int

const (
	NextEnqueue NextAction = iota // run another step immediately
	NextSleep
	NextWaitApproval
	NextFinish
	NextFail
)

// Engine encapsulates the dependencies the loop needs. One Engine per worker
// process is fine; it's stateless per call.
type Engine struct {
	LLM       llm.Client
	Tools     *tools.Registry
	Memory    Memory
	Budget    *budget.Manager
	Obs       observability.Observer
	AgentDefs map[types.AgentID]Definition
}

func (e *Engine) Step(ctx context.Context, w *types.Workflow) (Outcome, error) {
	def, ok := e.AgentDefs[w.AgentID]
	if !ok {
		return Outcome{NextAction: NextFail}, fmt.Errorf("agent %q not registered", w.AgentID)
	}
	cctx, cancel := context.WithTimeout(ctx, defaultStepTimeout(def.StepTimeout))
	defer cancel()

	stepID := types.StepID(fmt.Sprintf("%s-%d", w.ID, w.StepCount+1))
	attrs := map[string]string{
		"workflow_id": string(w.ID),
		"step_id":     string(stepID),
		"agent_id":    string(w.AgentID),
		"tenant_id":   string(w.TenantID),
	}
	_, end := e.Obs.StartSpan(cctx, "agent.step", attrs)
	var stepErr error
	defer func() { end(stepErr) }()

	now := time.Now()
	out := Outcome{Events: []types.Event{{
		ID: newEventID(), WorkflowID: w.ID, StepID: stepID,
		Type: types.EventStepStarted, At: now,
		Payload: mustJSON(map[string]any{"index": w.StepCount + 1}),
	}}}

	// ── 1. Retrieve memory (working + semantic recall, scoped to tenant). ──
	recent, err := e.Memory.Recent(cctx, w.ID, def.MaxRecentK)
	if err != nil {
		return failed(out, stepID, err)
	}
	recall, err := e.Memory.Recall(cctx, w.TenantID, w.Goal, def.MaxRecallK)
	if err != nil {
		return failed(out, stepID, err)
	}

	// ── 2. Authorize the LLM call against tenant + workflow budgets. ──
	estimate := types.Budget{USDMicros: 5_000, InputTokens: 2000, OutputTokens: 500, StepLimit: 1}
	res, err := e.Budget.Authorize(cctx, w.TenantID, w.ID, estimate)
	if err != nil {
		// Budget refusal is terminal for the workflow — surfacing it to the
		// planner would just waste another call.
		out.NextAction = NextFail
		out.Events = append(out.Events, failureEvent(w.ID, stepID, err))
		return out, nil
	}

	// ── 3. Plan: build prompt, call LLM, parse action. ──
	req := buildPrompt(def, w, recent, recall, e.Tools.Schemas(def.AllowedTools))
	resp, err := e.LLM.Call(cctx, req)
	if err != nil {
		e.Budget.Release(cctx, res)
		out.NextAction = NextFail
		out.Events = append(out.Events, failureEvent(w.ID, stepID, err))
		return out, nil
	}
	llmCost := types.Budget{
		USDMicros: resp.CostMicros, InputTokens: int64(resp.InputTokens),
		OutputTokens: int64(resp.OutputTokens), StepLimit: 1,
		WallClock: resp.Latency,
	}
	e.Budget.Settle(cctx, res, llmCost)
	out.SpentDelta = out.SpentDelta.Add(llmCost)
	out.Events = append(out.Events, types.Event{
		ID: newEventID(), WorkflowID: w.ID, StepID: stepID,
		Type: types.EventLLMCallMade, At: time.Now(),
		Payload: mustJSON(map[string]any{
			"model": req.Model, "input_tokens": resp.InputTokens,
			"output_tokens": resp.OutputTokens, "cost_micros": resp.CostMicros,
			"cached": resp.CachedHit,
		}),
	})

	// ── 4. Decide next action based on the planner's stop reason. ──
	if resp.StopReason == "end_turn" || len(resp.ToolUses) == 0 {
		out.NextAction = NextFinish
		out.FinalResult = mustJSON(resp.Content)
		out.Events = append(out.Events, types.Event{
			ID: newEventID(), WorkflowID: w.ID, StepID: stepID,
			Type: types.EventStepCompleted, At: time.Now(),
			Payload: mustJSON(map[string]any{"kind": "finish"}),
		})
		out.Events = append(out.Events, types.Event{
			ID: newEventID(), WorkflowID: w.ID,
			Type: types.EventWorkflowCompleted, At: time.Now(),
			Payload: out.FinalResult,
		})
		_ = e.Memory.Write(cctx, MemoryRecord{
			ID: string(newEventID()), WorkflowID: w.ID, TenantID: w.TenantID,
			Kind: "summary", Content: resp.Content, At: time.Now(),
		})
		return out, nil
	}

	// ── 5. Execute the tool the planner chose. ──
	use := resp.ToolUses[0]
	if use.Name == "request_approval" {
		// Tool-shaped approval request: the planner expresses "I want a human
		// to OK this" by calling a synthetic tool. The handler is the
		// approval service; treat it as a parking step.
		out.NextAction = NextWaitApproval
		out.ApprovalID = string(newEventID())
		out.Events = append(out.Events, types.Event{
			ID: newEventID(), WorkflowID: w.ID, StepID: stepID,
			Type: types.EventApprovalRequested, At: time.Now(),
			Payload: use.Input,
		})
		return out, nil
	}
	if use.Name == "sleep" {
		var dur struct {
			Seconds int `json:"seconds"`
		}
		_ = json.Unmarshal(use.Input, &dur)
		out.NextAction = NextSleep
		out.SleepUntil = time.Now().Add(time.Duration(dur.Seconds) * time.Second)
		return out, nil
	}

	perm := tools.Permission{AllowedTools: setOf(def.AllowedTools)}
	tres, terr := e.Tools.Invoke(cctx, perm, w.ID, stepID, use.Name, use.Input)
	if terr != nil {
		dir := def.RetryPolicy.Decide(terr, attemptOf(w))
		switch dir.Action {
		case retry.ActionRetry:
			out.NextAction = NextSleep
			out.SleepUntil = time.Now().Add(dir.Backoff)
			out.Events = append(out.Events, types.Event{
				ID: newEventID(), WorkflowID: w.ID, StepID: stepID,
				Type: types.EventStepFailed, At: time.Now(),
				Payload: mustJSON(map[string]any{
					"error": terr.Error(), "retry_in_ms": dir.Backoff.Milliseconds(),
				}),
			})
			return out, nil
		case retry.ActionFail:
			out.NextAction = NextFail
			out.Events = append(out.Events, failureEvent(w.ID, stepID, terr))
			return out, nil
		case retry.ActionAdapt:
			// Surface error to planner as a tool result so it can adapt.
			_ = e.Memory.Write(cctx, MemoryRecord{
				ID: string(newEventID()), WorkflowID: w.ID, TenantID: w.TenantID,
				Kind: "tool_result", Content: "ERROR: " + terr.Error(),
				At: time.Now(),
			})
		}
	} else {
		// Successful tool call — record output for the next planner turn.
		out.SpentDelta = out.SpentDelta.Add(types.Budget{
			USDMicros: tres.CostMicros, WallClock: tres.Latency,
		})
		out.Events = append(out.Events, types.Event{
			ID: newEventID(), WorkflowID: w.ID, StepID: stepID,
			Type: types.EventToolResult, At: time.Now(),
			Payload: mustJSON(map[string]any{
				"tool": tres.ToolName, "latency_ms": tres.Latency.Milliseconds(),
			}),
		})
		_ = e.Memory.Write(cctx, MemoryRecord{
			ID: string(newEventID()), WorkflowID: w.ID, TenantID: w.TenantID,
			Kind: "tool_result", Content: string(tres.Output), At: time.Now(),
		})
	}

	// More work to do — let the orchestrator re-enqueue immediately.
	out.NextAction = NextEnqueue
	out.Events = append(out.Events, types.Event{
		ID: newEventID(), WorkflowID: w.ID, StepID: stepID,
		Type: types.EventStepCompleted, At: time.Now(),
		Payload: mustJSON(map[string]any{"kind": "tool", "tool": use.Name}),
	})
	return out, nil
}

func buildPrompt(def Definition, w *types.Workflow, recent, recall []MemoryRecord, schemas []llm.ToolSchema) llm.Request {
	msgs := []llm.Message{{Role: "user", Content: w.Goal}}
	// Prepend recall context first so it's visible but de-emphasized; then
	// recent working memory which is most influential.
	if len(recall) > 0 {
		var b []byte
		b = append(b, "Relevant prior knowledge:\n"...)
		for _, r := range recall {
			b = append(b, "- "...)
			b = append(b, r.Content...)
			b = append(b, '\n')
		}
		msgs = append([]llm.Message{{Role: "user", Content: string(b)}}, msgs...)
	}
	for _, r := range recent {
		msgs = append(msgs, llm.Message{Role: "assistant", Content: r.Content})
	}
	return llm.Request{
		Model: def.Model, System: def.SystemPrompt, Messages: msgs,
		Tools: schemas, MaxTokens: 1024, Temperature: 0.2, Tenant: w.TenantID,
	}
}

func failed(out Outcome, stepID types.StepID, err error) (Outcome, error) {
	out.NextAction = NextFail
	out.Events = append(out.Events, failureEvent("", stepID, err))
	return out, err
}

func failureEvent(wfID types.WorkflowID, stepID types.StepID, err error) types.Event {
	return types.Event{
		ID: newEventID(), WorkflowID: wfID, StepID: stepID,
		Type: types.EventStepFailed, At: time.Now(),
		Payload: mustJSON(map[string]any{"error": err.Error()}),
	}
}

func attemptOf(w *types.Workflow) int {
	// In a fuller impl this is read from the current Step row. Approximate
	// here: use the workflow's step count as a coarse attempt counter.
	return w.StepCount
}

func defaultStepTimeout(d time.Duration) time.Duration {
	if d > 0 {
		return d
	}
	return 60 * time.Second
}

func setOf(s []string) map[string]bool {
	m := make(map[string]bool, len(s))
	for _, x := range s {
		m[x] = true
	}
	return m
}

func mustJSON(v any) json.RawMessage {
	b, err := json.Marshal(v)
	if err != nil {
		// Marshal of map[string]any can only fail on unsupported types, which
		// would be a programmer error caught in tests.
		panic(errors.New("agent: marshal: " + err.Error()))
	}
	return b
}

var eventCounter int64

func newEventID() types.EventID {
	eventCounter++
	return types.EventID("ev-" + strconv.FormatInt(eventCounter, 10) + "-" + strconv.FormatInt(time.Now().UnixNano(), 10))
}