// Package types defines the core domain entities of the agent orchestration
// platform: Workflow, Step, Event, and the value types they carry.
//
// These types are the substrate every other package speaks. They are
// intentionally plain data — no behavior, no IO — so that the workflow engine,
// store, queue, and observers can all share them without circular deps.
package types

import (
	"encoding/json"
	"fmt"
	"time"
)

// IDs are opaque strings. In production these are ULIDs/UUIDv7 so they sort
// by creation time and shard cleanly.
type (
	WorkflowID string
	StepID     string
	EventID    string
	TenantID   string
	UserID     string
	AgentID    string
)

// WorkflowStatus is the durable lifecycle of a workflow. State transitions are
// driven exclusively by appending events; never set directly by workers.
type WorkflowStatus string

const (
	StatusPending           WorkflowStatus = "pending"
	StatusRunning           WorkflowStatus = "running"
	StatusWaitingApproval   WorkflowStatus = "waiting_approval"
	StatusWaitingTool       WorkflowStatus = "waiting_tool"
	StatusSleeping          WorkflowStatus = "sleeping"
	StatusSucceeded         WorkflowStatus = "succeeded"
	StatusFailed            WorkflowStatus = "failed"
	StatusCancelled         WorkflowStatus = "cancelled"
	StatusBudgetExhausted   WorkflowStatus = "budget_exhausted"
)

// StepKind enumerates the action types an agent can take in a single decision.
type StepKind string

const (
	StepPlan     StepKind = "plan"      // LLM produces (thought, action)
	StepTool     StepKind = "tool"      // Invoke a registered tool
	StepSubAgent StepKind = "sub_agent" // Spawn a child workflow
	StepApproval StepKind = "approval"  // Wait for a human
	StepSleep    StepKind = "sleep"     // Durable timer
	StepFinish   StepKind = "finish"    // Terminal step
)

// EventType is the append-only fact stream the engine derives state from.
// New event types are additive only; old code must skip unknown types.
type EventType string

const (
	EventWorkflowStarted    EventType = "workflow.started"
	EventStepStarted        EventType = "step.started"
	EventStepCompleted      EventType = "step.completed"
	EventStepFailed         EventType = "step.failed"
	EventLLMCallMade        EventType = "llm.call_made"
	EventToolCalled         EventType = "tool.called"
	EventToolResult         EventType = "tool.result"
	EventMemoryWritten      EventType = "memory.written"
	EventApprovalRequested  EventType = "approval.requested"
	EventApprovalDecision   EventType = "approval.decision"
	EventBudgetCharged      EventType = "budget.charged"
	EventWorkflowCompleted  EventType = "workflow.completed"
	EventWorkflowFailed     EventType = "workflow.failed"
)

// Workflow is the durable, long-lived unit of execution. Everything else hangs
// off the WorkflowID. A worker never owns a workflow — it leases the right to
// process its next step. See pkg/workflow/orchestrator.go.
type Workflow struct {
	ID         WorkflowID     `json:"id"`
	TenantID   TenantID       `json:"tenant_id"`
	UserID     UserID         `json:"user_id"`
	AgentID    AgentID        `json:"agent_id"`
	Goal       string         `json:"goal"`
	Status     WorkflowStatus `json:"status"`
	Input      json.RawMessage `json:"input"`
	Result     json.RawMessage `json:"result,omitempty"`
	Budget     Budget         `json:"budget"`
	Spent      Budget         `json:"spent"`
	StepCount  int            `json:"step_count"`
	CreatedAt  time.Time      `json:"created_at"`
	UpdatedAt  time.Time      `json:"updated_at"`
	WakeAt     *time.Time     `json:"wake_at,omitempty"` // for sleeping/waiting workflows

	// Lease identifies the worker currently processing the next step. nil means
	// idle and claimable. The orchestrator clears this on every checkpoint.
	Lease *Lease `json:"lease,omitempty"`
}

// Lease is the soft-ownership token a worker holds while progressing a
// workflow. Expired leases are recovered by the recovery sweeper.
type Lease struct {
	WorkerID  string    `json:"worker_id"`
	ExpiresAt time.Time `json:"expires_at"`
	Epoch     int64     `json:"epoch"` // bumped on every claim; protects against split-brain
}

// Step is the unit of work executed inside an agent loop iteration. Steps are
// derived from the event log; they are not authoritative state.
type Step struct {
	ID         StepID         `json:"id"`
	WorkflowID WorkflowID     `json:"workflow_id"`
	Kind       StepKind       `json:"kind"`
	Index      int            `json:"index"`
	Input      json.RawMessage `json:"input"`
	Output     json.RawMessage `json:"output,omitempty"`
	Error      string         `json:"error,omitempty"`
	Attempt    int            `json:"attempt"`
	StartedAt  time.Time      `json:"started_at"`
	EndedAt    *time.Time     `json:"ended_at,omitempty"`
}

// Event is the atomic append-only fact. The event log is the source of truth;
// any other persisted state is a projection that can be rebuilt from events.
type Event struct {
	ID         EventID         `json:"id"`
	WorkflowID WorkflowID      `json:"workflow_id"`
	StepID     StepID          `json:"step_id,omitempty"`
	Type       EventType       `json:"type"`
	Payload    json.RawMessage `json:"payload"`
	At         time.Time       `json:"at"`
	// SeqNo is monotonic per workflow. Combined with the workflow's lease epoch
	// it's the fencing token the store uses to reject stale appends.
	SeqNo int64 `json:"seq_no"`
}

// Budget is per-workflow cost ceiling. Every dimension is checked independently
// so a runaway tool-use loop can't escape via the LLM-token budget.
type Budget struct {
	USDMicros   int64         `json:"usd_micros"`   // cost in micro-dollars (1e-6 USD)
	InputTokens int64         `json:"input_tokens"`
	OutputTokens int64        `json:"output_tokens"`
	WallClock   time.Duration `json:"wall_clock"`
	StepLimit   int           `json:"step_limit"`
}

// Add accumulates spend. Used on the Spent field. Returns the updated budget.
func (b Budget) Add(o Budget) Budget {
	return Budget{
		USDMicros:    b.USDMicros + o.USDMicros,
		InputTokens:  b.InputTokens + o.InputTokens,
		OutputTokens: b.OutputTokens + o.OutputTokens,
		WallClock:    b.WallClock + o.WallClock,
		StepLimit:    b.StepLimit + o.StepLimit,
	}
}

// Exceeds returns the first dimension that violates the limit, or "" if none.
// Returning the dimension (not a bool) lets callers attribute the failure.
func (limit Budget) Exceeds(spent Budget) string {
	switch {
	case limit.USDMicros > 0 && spent.USDMicros >= limit.USDMicros:
		return "usd"
	case limit.InputTokens > 0 && spent.InputTokens >= limit.InputTokens:
		return "input_tokens"
	case limit.OutputTokens > 0 && spent.OutputTokens >= limit.OutputTokens:
		return "output_tokens"
	case limit.WallClock > 0 && spent.WallClock >= limit.WallClock:
		return "wall_clock"
	case limit.StepLimit > 0 && spent.StepLimit >= limit.StepLimit:
		return "step_limit"
	}
	return ""
}

func (b Budget) String() string {
	return fmt.Sprintf("$%.4f / %d in / %d out / %v / %d steps",
		float64(b.USDMicros)/1e6, b.InputTokens, b.OutputTokens, b.WallClock, b.StepLimit)
}