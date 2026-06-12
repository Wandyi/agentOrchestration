// Package workflow contains the orchestrator: the long-running coordinator
// that pulls runnable workflows off the queue, dispatches them to worker
// goroutines, and persists the outcome of each step.
//
// Crash semantics: every step is bracketed by lease + event-append. A worker
// that dies between Pull and AppendEvents leaves the workflow in StatusRunning
// with a stale lease — the recovery sweeper expires the lease and re-enqueues
// the workflow. Because event appends are fenced by epoch, a zombie worker
// that wakes up after the sweeper cannot corrupt state.
package workflow

import (
	"context"
	"errors"
	"sync"
	"time"

	"github.com/vaibhav/agentorch/pkg/agent"
	"github.com/vaibhav/agentorch/pkg/observability"
	"github.com/vaibhav/agentorch/pkg/queue"
	"github.com/vaibhav/agentorch/pkg/store"
	"github.com/vaibhav/agentorch/pkg/types"
)

type Orchestrator struct {
	Store   store.Store
	Queue   queue.Queue
	Engine  *agent.Engine
	Obs     observability.Observer
	Workers int
	Lease   time.Duration

	wg     sync.WaitGroup
	stopCh chan struct{}
}

func NewOrchestrator(s store.Store, q queue.Queue, e *agent.Engine, obs observability.Observer, workers int) *Orchestrator {
	return &Orchestrator{
		Store: s, Queue: q, Engine: e, Obs: obs,
		Workers: workers, Lease: 30 * time.Second,
		stopCh: make(chan struct{}),
	}
}

// Submit creates a new workflow and enqueues it. Idempotent on workflow ID.
func (o *Orchestrator) Submit(ctx context.Context, w *types.Workflow) error {
	if w.ID == "" {
		return errors.New("workflow: ID required")
	}
	w.Status = types.StatusPending
	w.CreatedAt = time.Now()
	w.UpdatedAt = w.CreatedAt
	if err := o.Store.CreateWorkflow(ctx, w); err != nil {
		return err
	}
	o.Obs.Counter("workflow.submitted", 1, map[string]string{"tenant_id": string(w.TenantID)})
	o.Obs.Event(ctx, types.Event{
		ID: types.EventID(string(w.ID) + ".start"), WorkflowID: w.ID,
		Type: types.EventWorkflowStarted, At: time.Now(),
	})
	return o.Queue.Push(ctx, w.TenantID, w.ID)
}

// Run starts the worker pool and the recovery + timer sweepers. Blocks until
// ctx is canceled or Stop() is called.
func (o *Orchestrator) Run(ctx context.Context) {
	for i := 0; i < o.Workers; i++ {
		o.wg.Add(1)
		go o.workerLoop(ctx, i)
	}
	o.wg.Add(2)
	go o.sweepLeases(ctx)
	go o.sweepTimers(ctx)
	<-ctx.Done()
	close(o.stopCh)
	_ = o.Queue.Close()
	o.wg.Wait()
}

func (o *Orchestrator) workerLoop(ctx context.Context, idx int) {
	defer o.wg.Done()
	workerID := workerName(idx)
	for {
		select {
		case <-ctx.Done():
			return
		default:
		}
		id, err := o.Queue.Pull(ctx)
		if err != nil {
			return
		}
		o.processOne(ctx, workerID, id)
	}
}

func (o *Orchestrator) processOne(ctx context.Context, workerID string, _ types.WorkflowID) {
	// We pulled an ID but the canonical claim is the lease; ClaimWorkflow
	// also serves as the read-current-state step so we don't trust the queue
	// payload as state.
	w, err := o.Store.ClaimWorkflow(ctx, workerID, o.Lease)
	if err != nil {
		// Queue + store can disagree briefly under concurrent claims; that's
		// fine — drop the message and continue.
		o.Obs.Counter("worker.claim_miss", 1, nil)
		return
	}

	// Pre-execution budget gate: if a workflow has accumulated past its
	// budget while sitting in the queue, terminate without spending another
	// dollar. This is the second layer behind Engine's per-step authorize.
	if dim := w.Budget.Exceeds(w.Spent); dim != "" {
		_ = o.Store.AppendEvents(ctx, &types.Workflow{
			ID: w.ID, Status: types.StatusBudgetExhausted, Lease: w.Lease, Spent: w.Spent,
		}, lastSeqOrZero(ctx, o.Store, w.ID), []types.Event{{
			ID: types.EventID("budget.fail." + string(w.ID)), WorkflowID: w.ID,
			Type: types.EventWorkflowFailed, At: time.Now(),
		}})
		o.Obs.Counter("workflow.budget_exhausted", 1, map[string]string{"dim": dim})
		return
	}

	// Run one step.
	outcome, err := o.Engine.Step(ctx, w)
	if err != nil {
		o.Obs.Counter("step.engine_error", 1, nil)
		// Release the lease so recovery doesn't have to wait. The events
		// emitted by Step() will already include a step.failed.
	}

	w.StepCount++
	w.Spent = w.Spent.Add(outcome.SpentDelta)
	w.Status = mapStatus(outcome.NextAction)
	if outcome.NextAction == NextSleep() {
		t := outcome.SleepUntil
		w.WakeAt = &t
	}
	if outcome.NextAction == NextFinish() && len(outcome.FinalResult) > 0 {
		w.Result = outcome.FinalResult
	}

	expectedSeq := lastSeqOrZero(ctx, o.Store, w.ID)
	if appendErr := o.Store.AppendEvents(ctx, w, expectedSeq, outcome.Events); appendErr != nil {
		// A fenced-write rejection means another worker has already advanced
		// this workflow. Drop our outcome silently — the durable state is
		// correct.
		o.Obs.Counter("step.append_conflict", 1, nil)
		return
	}

	switch outcome.NextAction {
	case NextEnqueue():
		_ = o.Store.ReleaseLease(ctx, w.ID, w.Lease.Epoch)
		_ = o.Queue.Push(ctx, w.TenantID, w.ID)
	case NextSleep():
		_ = o.Store.ReleaseLease(ctx, w.ID, w.Lease.Epoch)
		// sweepTimers will re-enqueue when WakeAt passes.
	case NextWaitApproval():
		_ = o.Store.ReleaseLease(ctx, w.ID, w.Lease.Epoch)
		// External callback into Resume() re-enqueues on decision.
	case NextFinish(), NextFail():
		// Terminal — release lease, do not re-enqueue.
		_ = o.Store.ReleaseLease(ctx, w.ID, w.Lease.Epoch)
		o.Obs.Counter("workflow.terminal", 1,
			map[string]string{"status": string(w.Status), "tenant_id": string(w.TenantID)})
	}
}

// Resume is called when an external event (approval decision, tool callback,
// timer fire) makes a parked workflow runnable again.
func (o *Orchestrator) Resume(ctx context.Context, id types.WorkflowID) error {
	w, err := o.Store.GetWorkflow(ctx, id)
	if err != nil {
		return err
	}
	switch w.Status {
	case types.StatusWaitingApproval, types.StatusWaitingTool, types.StatusSleeping:
		return o.Queue.Push(ctx, w.TenantID, id)
	default:
		return nil // already runnable or terminal — nothing to do
	}
}

func (o *Orchestrator) sweepLeases(ctx context.Context) {
	defer o.wg.Done()
	tick := time.NewTicker(2 * time.Second)
	defer tick.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-tick.C:
			ids, err := o.Store.SweepExpiredLeases(ctx, time.Now())
			if err != nil {
				continue
			}
			for _, id := range ids {
				w, err := o.Store.GetWorkflow(ctx, id)
				if err != nil {
					continue
				}
				_ = o.Queue.Push(ctx, w.TenantID, id)
				o.Obs.Counter("recovery.lease_reclaimed", 1, nil)
			}
		}
	}
}

func (o *Orchestrator) sweepTimers(ctx context.Context) {
	defer o.wg.Done()
	tick := time.NewTicker(500 * time.Millisecond)
	defer tick.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-tick.C:
			ids, err := o.Store.ListSleeping(ctx, time.Now(), 256)
			if err != nil {
				continue
			}
			for _, id := range ids {
				w, err := o.Store.GetWorkflow(ctx, id)
				if err != nil {
					continue
				}
				_ = o.Queue.Push(ctx, w.TenantID, id)
				o.Obs.Counter("timer.fired", 1, nil)
			}
		}
	}
}

func lastSeqOrZero(ctx context.Context, s store.Store, id types.WorkflowID) int64 {
	evs, err := s.LoadEvents(ctx, id)
	if err != nil || len(evs) == 0 {
		return 0
	}
	return evs[len(evs)-1].SeqNo
}

func mapStatus(a agent.NextAction) types.WorkflowStatus {
	switch a {
	case agent.NextEnqueue:
		return types.StatusRunning
	case agent.NextSleep:
		return types.StatusSleeping
	case agent.NextWaitApproval:
		return types.StatusWaitingApproval
	case agent.NextFinish:
		return types.StatusSucceeded
	case agent.NextFail:
		return types.StatusFailed
	}
	return types.StatusRunning
}

// Tiny aliases so processOne reads naturally without leaking the agent
// package's iota names everywhere.
func NextEnqueue() agent.NextAction      { return agent.NextEnqueue }
func NextSleep() agent.NextAction        { return agent.NextSleep }
func NextWaitApproval() agent.NextAction { return agent.NextWaitApproval }
func NextFinish() agent.NextAction       { return agent.NextFinish }
func NextFail() agent.NextAction         { return agent.NextFail }

func workerName(i int) string {
	return "worker-" + itoa(int64(i))
}

func itoa(n int64) string {
	if n == 0 {
		return "0"
	}
	var buf [20]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	return string(buf[i:])
}