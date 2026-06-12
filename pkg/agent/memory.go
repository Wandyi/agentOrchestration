// Package agent — memory.go
//
// Memory is split into three tiers because they have very different cost,
// latency, and lifetime characteristics. Conflating them is the most common
// reason agent memory systems get expensive without getting better:
//
//   - Working memory: in-process, per-execution. Cleared on workflow finish.
//     This is the scratchpad the planner reads/writes inside the loop.
//   - Episodic memory: per-workflow durable history. Survives crashes,
//     replayable, scoped to a single user/workflow's lifetime.
//   - Semantic memory: cross-workflow, cross-session knowledge — typically
//     vector-indexed. Used to retrieve "what we learned last week" when a
//     new workflow starts. Privacy-scoped per tenant.
//
// In production the semantic tier is a vector DB (pgvector / Pinecone /
// Vespa). Here we implement a substring-match stub so the contract is exercised
// without bringing in a vector dep.
package agent

import (
	"context"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/vaibhav/agentorch/pkg/types"
)

type MemoryRecord struct {
	ID         string
	WorkflowID types.WorkflowID
	TenantID   types.TenantID
	Kind       string // observation | plan | tool_result | summary
	Content    string
	At         time.Time
}

// Memory is the unified facade. The agent loop talks only to this; the impl
// fans out to working / episodic / semantic stores.
type Memory interface {
	// Write a record. Working-memory writes are non-durable; episodic and
	// semantic writes go through the store.
	Write(ctx context.Context, r MemoryRecord) error

	// Recent returns the K most recent records for the workflow — used to
	// build the planner's prompt (working + episodic).
	Recent(ctx context.Context, wf types.WorkflowID, k int) ([]MemoryRecord, error)

	// Recall does a semantic-similarity lookup, scoped to the tenant. The
	// query is what the planner thinks would be useful context.
	Recall(ctx context.Context, tenant types.TenantID, query string, k int) ([]MemoryRecord, error)
}

// InMemoryMemory is the reference implementation. Production splits the
// episodic store (rdbms) from the semantic store (vector index); the interface
// stays the same.
type InMemoryMemory struct {
	mu       sync.Mutex
	episodic map[types.WorkflowID][]MemoryRecord
	semantic map[types.TenantID][]MemoryRecord // dumb substring corpus
}

func NewMemory() *InMemoryMemory {
	return &InMemoryMemory{
		episodic: make(map[types.WorkflowID][]MemoryRecord),
		semantic: make(map[types.TenantID][]MemoryRecord),
	}
}

func (m *InMemoryMemory) Write(_ context.Context, r MemoryRecord) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.episodic[r.WorkflowID] = append(m.episodic[r.WorkflowID], r)
	// Promote summaries to the semantic tier — the agent decides what's worth
	// remembering long-term by tagging Kind="summary". Other kinds stay
	// episodic-only.
	if r.Kind == "summary" {
		m.semantic[r.TenantID] = append(m.semantic[r.TenantID], r)
	}
	return nil
}

func (m *InMemoryMemory) Recent(_ context.Context, wf types.WorkflowID, k int) ([]MemoryRecord, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	src := m.episodic[wf]
	if len(src) <= k {
		out := make([]MemoryRecord, len(src))
		copy(out, src)
		return out, nil
	}
	out := make([]MemoryRecord, k)
	copy(out, src[len(src)-k:])
	return out, nil
}

func (m *InMemoryMemory) Recall(_ context.Context, tenant types.TenantID, query string, k int) ([]MemoryRecord, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	pool := m.semantic[tenant]
	type scored struct {
		score int
		rec   MemoryRecord
	}
	var hits []scored
	q := strings.ToLower(query)
	for _, r := range pool {
		// Stand-in scoring: count of overlapping lowercased tokens. A vector
		// cosine replaces this in production; the API doesn't change.
		score := 0
		for _, tok := range strings.Fields(q) {
			if strings.Contains(strings.ToLower(r.Content), tok) {
				score++
			}
		}
		if score > 0 {
			hits = append(hits, scored{score, r})
		}
	}
	sort.Slice(hits, func(i, j int) bool { return hits[i].score > hits[j].score })
	if len(hits) > k {
		hits = hits[:k]
	}
	out := make([]MemoryRecord, len(hits))
	for i, h := range hits {
		out[i] = h.rec
	}
	return out, nil
}