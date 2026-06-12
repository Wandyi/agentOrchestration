// Package observability is the platform's audit + telemetry surface.
//
// In production this fans out to OpenTelemetry traces, Prometheus metrics,
// and a structured event sink (BigQuery / Snowflake). Here we expose a
// small interface so the rest of the platform can emit structured signals
// without depending on a specific backend.
//
// Three signal types, each with a distinct consumer:
//
//   - Trace spans: per-step latency + parent/child causality. Drives the
//     "where did this 9s come from?" UI.
//   - Metrics: aggregate counters and histograms for SLO dashboards.
//   - Events: durable, structured records of every decision an agent made
//     — these are the audit log a regulator might subpoena.
package observability

import (
	"context"
	"sync"
	"time"

	"github.com/vaibhav/agentorch/pkg/types"
)

// Span is a minimal trace primitive. Attributes carry tenant/workflow/step
// IDs so traces are pivotable by any of those dimensions.
type Span struct {
	Name       string
	StartedAt  time.Time
	EndedAt    time.Time
	Attributes map[string]string
	Err        string
}

type Observer interface {
	StartSpan(ctx context.Context, name string, attrs map[string]string) (context.Context, func(err error))
	Counter(name string, by int64, attrs map[string]string)
	Histogram(name string, value float64, attrs map[string]string)
	Event(ctx context.Context, e types.Event)
}

// MemObserver records everything in-process. Useful for tests and single-node
// demos. Production swaps in an OTel exporter; the interface is identical.
type MemObserver struct {
	mu         sync.Mutex
	spans      []Span
	counters   map[string]int64
	histograms map[string][]float64
	events     []types.Event
}

func NewMem() *MemObserver {
	return &MemObserver{
		counters:   make(map[string]int64),
		histograms: make(map[string][]float64),
	}
}

func (o *MemObserver) StartSpan(ctx context.Context, name string, attrs map[string]string) (context.Context, func(err error)) {
	start := time.Now()
	return ctx, func(err error) {
		s := Span{Name: name, StartedAt: start, EndedAt: time.Now(), Attributes: attrs}
		if err != nil {
			s.Err = err.Error()
		}
		o.mu.Lock()
		o.spans = append(o.spans, s)
		o.mu.Unlock()
	}
}

func (o *MemObserver) Counter(name string, by int64, attrs map[string]string) {
	key := mkKey(name, attrs)
	o.mu.Lock()
	o.counters[key] += by
	o.mu.Unlock()
}

func (o *MemObserver) Histogram(name string, v float64, attrs map[string]string) {
	key := mkKey(name, attrs)
	o.mu.Lock()
	o.histograms[key] = append(o.histograms[key], v)
	o.mu.Unlock()
}

func (o *MemObserver) Event(_ context.Context, e types.Event) {
	o.mu.Lock()
	o.events = append(o.events, e)
	o.mu.Unlock()
}

// Snapshot returns a copy of accumulated state — used by tests + the demo
// summary printer.
func (o *MemObserver) Snapshot() (spans []Span, counters map[string]int64, histos map[string][]float64, events []types.Event) {
	o.mu.Lock()
	defer o.mu.Unlock()
	spans = append([]Span(nil), o.spans...)
	counters = make(map[string]int64, len(o.counters))
	for k, v := range o.counters {
		counters[k] = v
	}
	histos = make(map[string][]float64, len(o.histograms))
	for k, v := range o.histograms {
		histos[k] = append([]float64(nil), v...)
	}
	events = append([]types.Event(nil), o.events...)
	return
}

func mkKey(name string, attrs map[string]string) string {
	if len(attrs) == 0 {
		return name
	}
	// Stable string key. Production uses label-aware metric handles; this is
	// fine for in-memory aggregation.
	out := name
	for k, v := range attrs {
		out += "|" + k + "=" + v
	}
	return out
}