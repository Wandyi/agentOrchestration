// Package tenant enforces multi-tenancy across data, compute, and tools.
//
// Three layers of isolation:
//
//   1. Data — every row keyed by tenant_id; queries never cross. The store
//      adds row-level filters in production (Postgres RLS, Spanner FGAC).
//   2. Compute — workers execute with the tenant's identity in context;
//      sandboxed tools (subprocess / WASM) run under per-tenant cgroups.
//   3. Capability — each tenant has a permission set: which tools, which
//      models, which budgets. The orchestrator consults this on every step.
//
// The Tenant struct here is the authoritative descriptor; the resolver loads
// it from the control plane and caches it (TTL ~30s) so step dispatch isn't
// I/O-bound on tenant lookups.
package tenant

import (
	"context"
	"errors"
	"sync"
	"time"

	"github.com/vaibhav/agentorch/pkg/types"
)

var ErrTenantNotFound = errors.New("tenant not found")
var ErrTenantSuspended = errors.New("tenant suspended")

type Tenant struct {
	ID           types.TenantID
	Name         string
	Suspended    bool
	AllowedTools []string                  // names; intersected with workflow's permission set
	AllowedModels []string                 // model IDs the tenant may invoke
	DailyBudget  types.Budget              // resets at UTC midnight
	StepBudget   types.Budget              // hard ceiling per step (defense vs runaway)
	WorkflowBudget types.Budget            // ceiling per workflow

	// Concurrency cap stops a single tenant from taking over the worker pool.
	// FairQueue ensures latency fairness; this caps absolute resource use.
	MaxConcurrentWorkflows int
}

type Repository interface {
	Get(ctx context.Context, id types.TenantID) (Tenant, error)
}

// CachedRepo wraps a backing repo with a small TTL cache. Cache hit cost
// dominates on the hot path; misses are rare (only on first dispatch per
// tenant per TTL window).
type CachedRepo struct {
	mu     sync.Mutex
	inner  Repository
	cache  map[types.TenantID]cacheEntry
	ttl    time.Duration
}

type cacheEntry struct {
	t  Tenant
	at time.Time
}

func NewCachedRepo(inner Repository, ttl time.Duration) *CachedRepo {
	return &CachedRepo{inner: inner, cache: map[types.TenantID]cacheEntry{}, ttl: ttl}
}

func (r *CachedRepo) Get(ctx context.Context, id types.TenantID) (Tenant, error) {
	r.mu.Lock()
	if e, ok := r.cache[id]; ok && time.Since(e.at) < r.ttl {
		r.mu.Unlock()
		return e.t, nil
	}
	r.mu.Unlock()
	t, err := r.inner.Get(ctx, id)
	if err != nil {
		return Tenant{}, err
	}
	r.mu.Lock()
	r.cache[id] = cacheEntry{t, time.Now()}
	r.mu.Unlock()
	return t, nil
}

// MemRepo is a static tenant table for tests/demos.
type MemRepo struct {
	mu      sync.Mutex
	tenants map[types.TenantID]Tenant
}

func NewMemRepo() *MemRepo {
	return &MemRepo{tenants: map[types.TenantID]Tenant{}}
}

func (m *MemRepo) Put(t Tenant) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.tenants[t.ID] = t
}

func (m *MemRepo) Get(_ context.Context, id types.TenantID) (Tenant, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	t, ok := m.tenants[id]
	if !ok {
		return Tenant{}, ErrTenantNotFound
	}
	if t.Suspended {
		return t, ErrTenantSuspended
	}
	return t, nil
}