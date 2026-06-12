// Package queue is the runnable-workflow dispatcher.
//
// Conceptually it's a fair, durable, multi-tenant work queue that hands
// claimable workflows to workers. In production this is Kafka/Pulsar/SQS
// fronted by a tenant-aware fair-share scheduler. Here we use a simple
// channel-backed implementation that demonstrates the contract:
//
//   - Workers Pull a WorkflowID, do one step's worth of work, and either
//     re-enqueue (still runnable), defer (sleep/wait), or mark terminal.
//   - The queue is the unit that backpressures: when worker pools are
//     saturated, Push blocks instead of allowing unbounded fan-in.
//   - Per-tenant lanes prevent a single tenant from starving others.
package queue

import (
	"context"
	"errors"
	"sync"

	"github.com/vaibhav/agentorch/pkg/types"
)

var ErrQueueClosed = errors.New("queue closed")

// Queue is intentionally minimal. Real impls add: priority lanes,
// tenant-fair-share scheduling, dead-letter queues, redrive, and per-tenant
// rate limits with token buckets.
type Queue interface {
	Push(ctx context.Context, tenant types.TenantID, id types.WorkflowID) error
	Pull(ctx context.Context) (types.WorkflowID, error)
	Close() error
}

// FairQueue is a round-robin-across-tenants implementation. When N tenants
// are active, each gets ≥ 1/N of dispatch slots regardless of how many
// workflows they have queued. This is the property that prevents a 100k-batch
// tenant from delaying interactive tenants.
type FairQueue struct {
	mu       sync.Mutex
	cond     *sync.Cond
	lanes    map[types.TenantID][]types.WorkflowID
	order    []types.TenantID // round-robin cursor, recomputed on push
	next     int
	closed   bool
	capacity int
	size     int
}

func NewFairQueue(capacity int) *FairQueue {
	q := &FairQueue{
		lanes:    make(map[types.TenantID][]types.WorkflowID),
		capacity: capacity,
	}
	q.cond = sync.NewCond(&q.mu)
	return q
}

func (q *FairQueue) Push(ctx context.Context, tenant types.TenantID, id types.WorkflowID) error {
	q.mu.Lock()
	defer q.mu.Unlock()
	for q.size >= q.capacity && !q.closed {
		// Backpressure: instead of unbounded growth we block. The orchestrator
		// honors ctx cancellation for shutdown; production replaces this with
		// a load-shedding policy that returns 429 to non-critical traffic.
		waitCh := make(chan struct{})
		go func() { q.cond.L.Lock(); q.cond.Wait(); q.cond.L.Unlock(); close(waitCh) }()
		q.mu.Unlock()
		select {
		case <-ctx.Done():
			q.mu.Lock()
			return ctx.Err()
		case <-waitCh:
			q.mu.Lock()
		}
	}
	if q.closed {
		return ErrQueueClosed
	}
	if _, ok := q.lanes[tenant]; !ok {
		q.order = append(q.order, tenant)
	}
	q.lanes[tenant] = append(q.lanes[tenant], id)
	q.size++
	q.cond.Broadcast()
	return nil
}

func (q *FairQueue) Pull(ctx context.Context) (types.WorkflowID, error) {
	q.mu.Lock()
	defer q.mu.Unlock()
	for q.size == 0 && !q.closed {
		// Park goroutines until work arrives or shutdown begins.
		waitCh := make(chan struct{})
		go func() { q.cond.L.Lock(); q.cond.Wait(); q.cond.L.Unlock(); close(waitCh) }()
		q.mu.Unlock()
		select {
		case <-ctx.Done():
			q.mu.Lock()
			return "", ctx.Err()
		case <-waitCh:
			q.mu.Lock()
		}
	}
	if q.closed && q.size == 0 {
		return "", ErrQueueClosed
	}
	// Round-robin across tenants. We advance until we find a non-empty lane;
	// empty lanes are reaped to keep the cursor sparse.
	for tries := 0; tries < len(q.order); tries++ {
		tenant := q.order[q.next%len(q.order)]
		q.next++
		lane := q.lanes[tenant]
		if len(lane) == 0 {
			delete(q.lanes, tenant)
			// Removing tenant from order is O(N) but N = active tenants which is
			// small relative to message rate; production uses an intrusive list.
			q.order = removeTenant(q.order, tenant)
			continue
		}
		id := lane[0]
		q.lanes[tenant] = lane[1:]
		q.size--
		q.cond.Broadcast() // wake blocked Pushers
		return id, nil
	}
	return "", ErrQueueClosed
}

func removeTenant(order []types.TenantID, t types.TenantID) []types.TenantID {
	for i, v := range order {
		if v == t {
			return append(order[:i], order[i+1:]...)
		}
	}
	return order
}

func (q *FairQueue) Close() error {
	q.mu.Lock()
	defer q.mu.Unlock()
	q.closed = true
	q.cond.Broadcast()
	return nil
}