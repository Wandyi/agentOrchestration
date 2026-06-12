// Package store is the durable state plane.
//
// In production this is backed by a sharded RDBMS (Postgres/CockroachDB/Spanner)
// for the workflow row and event log, plus an object store for large blobs.
// The interface here is the contract; the InMemoryStore is a reference impl
// used in tests and the demo.
//
// Two invariants drive the design:
//  1. Event appends are fenced by (workflow_id, lease_epoch, expected_seq).
//     Stale workers (zombie after GC pause) cannot corrupt the log.
//  2. State is a projection of events — Workflow row writes are convenience
//     caches. Replaying events must always reproduce the same state.
package store

import (
	"context"
	"errors"
	"sort"
	"sync"
	"time"

	"github.com/vaibhav/agentorch/pkg/types"
)

var (
	ErrNotFound         = errors.New("workflow not found")
	ErrLeaseConflict    = errors.New("lease epoch mismatch — stale worker")
	ErrSeqConflict      = errors.New("sequence conflict — concurrent append")
	ErrAlreadyTerminal  = errors.New("workflow already terminal")
)

// Store is the persistence interface used by every other subsystem. It is
// deliberately narrow — anything more complex composes these primitives.
type Store interface {
	// CreateWorkflow inserts a new workflow with status=pending. Idempotent on
	// (tenant_id, idempotency_key) — the orchestrator generates the key from
	// the API request so retries don't double-create.
	CreateWorkflow(ctx context.Context, w *types.Workflow) error

	// GetWorkflow returns the current materialized row.
	GetWorkflow(ctx context.Context, id types.WorkflowID) (*types.Workflow, error)

	// ClaimWorkflow atomically takes a lease on a runnable workflow. Returns
	// ErrNotFound if no workflow is claimable. The implementation uses
	// SELECT … FOR UPDATE SKIP LOCKED in production.
	ClaimWorkflow(ctx context.Context, workerID string, lease time.Duration) (*types.Workflow, error)

	// AppendEvents transactionally appends events and updates the workflow row.
	// Fenced by epoch + expectedSeq to reject stale-lease writers. This is the
	// only legal way to mutate workflow state.
	AppendEvents(ctx context.Context, w *types.Workflow, expectedSeq int64, events []types.Event) error

	// ReleaseLease clears the lease so the workflow becomes claimable again.
	// Called when a worker hands off (sleep, wait-for-tool, wait-for-human).
	ReleaseLease(ctx context.Context, id types.WorkflowID, epoch int64) error

	// LoadEvents replays events for recovery and observability.
	LoadEvents(ctx context.Context, id types.WorkflowID) ([]types.Event, error)

	// SweepExpiredLeases reclaims workflows whose worker died holding the lease.
	// Returns IDs that were reclaimed. The recovery sweeper calls this on a
	// timer; in production it runs as a leader-elected job.
	SweepExpiredLeases(ctx context.Context, now time.Time) ([]types.WorkflowID, error)

	// ListSleeping returns workflows whose WakeAt has passed. The timer wheel
	// polls this; in production it's served from a separate sorted index.
	ListSleeping(ctx context.Context, now time.Time, limit int) ([]types.WorkflowID, error)
}

// InMemoryStore is a reference implementation. Single-process, mutex-guarded;
// fine for tests, demos, and reasoning about correctness. A real deployment
// uses Postgres/Cockroach with the same semantics.
type InMemoryStore struct {
	mu        sync.Mutex
	workflows map[types.WorkflowID]*types.Workflow
	events    map[types.WorkflowID][]types.Event
	seq       map[types.WorkflowID]int64
}

func NewInMemoryStore() *InMemoryStore {
	return &InMemoryStore{
		workflows: make(map[types.WorkflowID]*types.Workflow),
		events:    make(map[types.WorkflowID][]types.Event),
		seq:       make(map[types.WorkflowID]int64),
	}
}

func (s *InMemoryStore) CreateWorkflow(_ context.Context, w *types.Workflow) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.workflows[w.ID]; ok {
		return nil // idempotent
	}
	cp := *w
	s.workflows[w.ID] = &cp
	s.events[w.ID] = nil
	s.seq[w.ID] = 0
	return nil
}

func (s *InMemoryStore) GetWorkflow(_ context.Context, id types.WorkflowID) (*types.Workflow, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	w, ok := s.workflows[id]
	if !ok {
		return nil, ErrNotFound
	}
	cp := *w
	return &cp, nil
}

func (s *InMemoryStore) ClaimWorkflow(_ context.Context, workerID string, lease time.Duration) (*types.Workflow, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := time.Now()
	// Iterate in deterministic order so demos behave predictably; production
	// uses an indexed scan keyed by (status, wake_at).
	ids := make([]string, 0, len(s.workflows))
	for id := range s.workflows {
		ids = append(ids, string(id))
	}
	sort.Strings(ids)
	for _, idStr := range ids {
		w := s.workflows[types.WorkflowID(idStr)]
		if !claimable(w, now) {
			continue
		}
		// Clone-and-mutate to keep the held copy isolated from caller mutations.
		cp := *w
		epoch := int64(0)
		if w.Lease != nil {
			epoch = w.Lease.Epoch
		}
		cp.Lease = &types.Lease{
			WorkerID:  workerID,
			ExpiresAt: now.Add(lease),
			Epoch:     epoch + 1,
		}
		cp.Status = types.StatusRunning
		cp.UpdatedAt = now
		s.workflows[w.ID] = &cp
		out := cp
		return &out, nil
	}
	return nil, ErrNotFound
}

func claimable(w *types.Workflow, now time.Time) bool {
	switch w.Status {
	case types.StatusSucceeded, types.StatusFailed,
		types.StatusCancelled, types.StatusBudgetExhausted:
		return false
	case types.StatusWaitingApproval, types.StatusWaitingTool:
		return false // these are released externally
	case types.StatusSleeping:
		return w.WakeAt != nil && !now.Before(*w.WakeAt)
	}
	if w.Lease != nil && now.Before(w.Lease.ExpiresAt) {
		return false
	}
	return true
}

func (s *InMemoryStore) AppendEvents(_ context.Context, w *types.Workflow, expectedSeq int64, events []types.Event) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	cur, ok := s.workflows[w.ID]
	if !ok {
		return ErrNotFound
	}
	if cur.Lease == nil || w.Lease == nil || cur.Lease.Epoch != w.Lease.Epoch {
		return ErrLeaseConflict
	}
	if s.seq[w.ID] != expectedSeq {
		return ErrSeqConflict
	}
	seq := expectedSeq
	for i := range events {
		seq++
		events[i].SeqNo = seq
	}
	s.events[w.ID] = append(s.events[w.ID], events...)
	s.seq[w.ID] = seq
	cp := *w
	cp.UpdatedAt = time.Now()
	s.workflows[w.ID] = &cp
	return nil
}

func (s *InMemoryStore) ReleaseLease(_ context.Context, id types.WorkflowID, epoch int64) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	w, ok := s.workflows[id]
	if !ok {
		return ErrNotFound
	}
	if w.Lease == nil || w.Lease.Epoch != epoch {
		return ErrLeaseConflict
	}
	cp := *w
	cp.Lease = nil
	s.workflows[id] = &cp
	return nil
}

func (s *InMemoryStore) LoadEvents(_ context.Context, id types.WorkflowID) ([]types.Event, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.workflows[id]; !ok {
		return nil, ErrNotFound
	}
	out := make([]types.Event, len(s.events[id]))
	copy(out, s.events[id])
	return out, nil
}

func (s *InMemoryStore) SweepExpiredLeases(_ context.Context, now time.Time) ([]types.WorkflowID, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var out []types.WorkflowID
	for id, w := range s.workflows {
		if w.Lease != nil && now.After(w.Lease.ExpiresAt) {
			cp := *w
			cp.Lease = nil
			s.workflows[id] = &cp
			out = append(out, id)
		}
	}
	return out, nil
}

func (s *InMemoryStore) ListSleeping(_ context.Context, now time.Time, limit int) ([]types.WorkflowID, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var out []types.WorkflowID
	for id, w := range s.workflows {
		if w.Status == types.StatusSleeping && w.WakeAt != nil && !now.Before(*w.WakeAt) {
			out = append(out, id)
			if len(out) >= limit {
				break
			}
		}
	}
	return out, nil
}