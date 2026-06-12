// Package approval is the human-in-the-loop gateway.
//
// Approvals are first-class steps, not side-channel comments: when an agent
// requests one, the workflow transitions to WaitingApproval, releases its
// lease, and is parked off the runnable queue until a decision arrives.
// Properties this gives us:
//
//   - Workers don't burn slots blocked on a human (could be hours/days).
//   - Decisions are durable: re-running the workflow after restart sees the
//     same approval row.
//   - Timeouts are themselves a step — escalation is just another path the
//     planner can take.
//
// The Service here is the in-process API; production exposes a REST/Slack
// surface that calls Decide() with the same shape.
package approval

import (
	"context"
	"errors"
	"sync"
	"time"

	"github.com/vaibhav/agentorch/pkg/types"
)

type Decision string

const (
	DecisionPending  Decision = "pending"
	DecisionApprove  Decision = "approve"
	DecisionReject   Decision = "reject"
	DecisionTimeout  Decision = "timeout"
	DecisionEscalate Decision = "escalate"
)

type Request struct {
	ID         string
	WorkflowID types.WorkflowID
	TenantID   types.TenantID
	Question   string
	Context    string // what the agent told the human about what it wants to do
	RequestedBy types.AgentID
	ExpiresAt  time.Time
	Decision   Decision
	DecidedBy  types.UserID
	DecidedAt  *time.Time
	Comment    string
}

var (
	ErrNotFound = errors.New("approval not found")
	ErrAlreadyDecided = errors.New("approval already decided")
)

// Notifier is fired when a new approval request lands. Implementations push
// to Slack/email/PagerDuty. Failures here MUST NOT block the agent step —
// the request is durable; notification is best-effort.
type Notifier interface {
	Notify(ctx context.Context, r Request) error
}

// Service holds pending approvals and signals workflows when decisions land.
// Decide returns the channel a decision is broadcast on so the orchestrator
// can re-enqueue the workflow promptly without polling.
type Service struct {
	mu        sync.Mutex
	requests  map[string]*Request
	listeners map[string][]chan Decision
	notifier  Notifier
}

func NewService(n Notifier) *Service {
	return &Service{
		requests:  make(map[string]*Request),
		listeners: make(map[string][]chan Decision),
		notifier:  n,
	}
}

func (s *Service) Open(ctx context.Context, r Request) error {
	s.mu.Lock()
	r.Decision = DecisionPending
	s.requests[r.ID] = &r
	s.mu.Unlock()
	if s.notifier != nil {
		// Notify async — never block the caller. Failures are acceptable
		// because polling /approvals always finds the row.
		go func() {
			nctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			_ = s.notifier.Notify(nctx, r)
		}()
	}
	return nil
}

func (s *Service) Decide(_ context.Context, id string, decidedBy types.UserID, d Decision, comment string) error {
	if d != DecisionApprove && d != DecisionReject && d != DecisionEscalate {
		return errors.New("invalid decision")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	r, ok := s.requests[id]
	if !ok {
		return ErrNotFound
	}
	if r.Decision != DecisionPending {
		return ErrAlreadyDecided
	}
	now := time.Now()
	r.Decision = d
	r.DecidedBy = decidedBy
	r.DecidedAt = &now
	r.Comment = comment
	for _, ch := range s.listeners[id] {
		select {
		case ch <- d:
		default:
		}
	}
	delete(s.listeners, id)
	return nil
}

// Watch returns a channel that fires when the approval is decided. A worker
// uses this only when it's parking; long waits should NOT keep a worker.
func (s *Service) Watch(id string) <-chan Decision {
	s.mu.Lock()
	defer s.mu.Unlock()
	ch := make(chan Decision, 1)
	if r, ok := s.requests[id]; ok && r.Decision != DecisionPending {
		ch <- r.Decision
		close(ch)
		return ch
	}
	s.listeners[id] = append(s.listeners[id], ch)
	return ch
}

// Get returns the durable record. Used on resume after a restart.
func (s *Service) Get(id string) (Request, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	r, ok := s.requests[id]
	if !ok {
		return Request{}, ErrNotFound
	}
	return *r, nil
}

// Sweep marks expired requests as DecisionTimeout. Run on a leader-elected
// timer. Returns IDs whose timeout fired so the orchestrator can wake them.
func (s *Service) Sweep(now time.Time) []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	var fired []string
	for id, r := range s.requests {
		if r.Decision == DecisionPending && now.After(r.ExpiresAt) {
			r.Decision = DecisionTimeout
			r.DecidedAt = &now
			fired = append(fired, id)
			for _, ch := range s.listeners[id] {
				select {
				case ch <- DecisionTimeout:
				default:
				}
			}
			delete(s.listeners, id)
		}
	}
	return fired
}