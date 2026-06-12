// Package retry encapsulates the platform's failure policy.
//
// Three classes of failure, three different responses:
//
//   - Transient (network blip, 5xx, rate-limit): retry with exp backoff + jitter,
//     bounded by attempt and elapsed-time budgets.
//   - Permanent (4xx schema error, permission denied): fail-fast; the planner
//     receives the error as a tool result so it can adapt rather than loop.
//   - Poison (consistently failing tool, budget-killing planner): circuit-break
//     at the workflow level. Mark the workflow failed with a clear reason
//     instead of letting it grind through the retry budget.
//
// The Decider is intentionally pure: given an error and an attempt history it
// returns a directive. The orchestrator wires the directive to durable
// state — that separation makes the policy testable without faking time.
package retry

import (
	"errors"
	"math"
	"math/rand"
	"time"
)

type Action int

const (
	ActionFail   Action = iota // give up — emit step.failed
	ActionRetry                // sleep then re-attempt the same step
	ActionAdapt                // surface the error to the planner as a tool result
)

type Directive struct {
	Action  Action
	Backoff time.Duration
	Reason  string
}

// Classifier inspects an error and labels it. New error types extend the
// switch without touching the policy logic.
type Class int

const (
	ClassUnknown Class = iota
	ClassTransient
	ClassPermanent
	ClassPoison
)

type Classifier func(error) Class

// DefaultClassifier handles errors any package in this module may produce.
// External errors are unwrapped so callers can preserve their typed errors.
func DefaultClassifier(err error) Class {
	if err == nil {
		return ClassUnknown
	}
	var t Transient
	if errors.As(err, &t) {
		return ClassTransient
	}
	var p Permanent
	if errors.As(err, &p) {
		return ClassPermanent
	}
	var po Poison
	if errors.As(err, &po) {
		return ClassPoison
	}
	// Unknown errors are treated as transient up to a small attempt limit so
	// we don't hide real bugs but also don't fail-fast on actual flakes.
	return ClassTransient
}

// Sentinel error wrappers. Tools / handlers wrap their failures to opt into a
// non-default classification — no magic.
type Transient struct{ Err error }

func (e Transient) Error() string { return "transient: " + e.Err.Error() }
func (e Transient) Unwrap() error { return e.Err }

type Permanent struct{ Err error }

func (e Permanent) Error() string { return "permanent: " + e.Err.Error() }
func (e Permanent) Unwrap() error { return e.Err }

type Poison struct{ Err error }

func (e Poison) Error() string { return "poison: " + e.Err.Error() }
func (e Poison) Unwrap() error { return e.Err }

// Policy holds tuneable knobs. Reasonable defaults baked in; per-tool
// overrides applied via NewPolicy.
type Policy struct {
	MaxAttempts   int
	BaseBackoff   time.Duration
	MaxBackoff    time.Duration
	Classify      Classifier
	JitterFactor  float64 // 0..1; 0.3 means ±30% on each backoff
}

func DefaultPolicy() Policy {
	return Policy{
		MaxAttempts:  6,
		BaseBackoff:  200 * time.Millisecond,
		MaxBackoff:   30 * time.Second,
		Classify:     DefaultClassifier,
		JitterFactor: 0.3,
	}
}

// Decide is the one-shot decision. Workers hold no retry state — they ask
// Decide each time. The attempt counter is durable on the Step itself so a
// worker crash cannot accidentally reset it.
func (p Policy) Decide(err error, attempt int) Directive {
	if err == nil {
		return Directive{Action: ActionFail, Reason: "decide called without error"}
	}
	switch p.Classify(err) {
	case ClassPermanent:
		return Directive{Action: ActionAdapt, Reason: "permanent — surface to planner"}
	case ClassPoison:
		return Directive{Action: ActionFail, Reason: "poison — circuit-break workflow"}
	case ClassTransient, ClassUnknown:
		if attempt >= p.MaxAttempts {
			return Directive{Action: ActionAdapt, Reason: "max attempts — surface"}
		}
		return Directive{Action: ActionRetry, Backoff: p.backoff(attempt), Reason: "transient — retry"}
	}
	return Directive{Action: ActionFail, Reason: "unhandled class"}
}

func (p Policy) backoff(attempt int) time.Duration {
	d := min(time.Duration(float64(p.BaseBackoff)*math.Pow(2, float64(attempt))), p.MaxBackoff)
	if p.JitterFactor > 0 {
		jitter := (rand.Float64()*2 - 1) * p.JitterFactor
		d = time.Duration(float64(d) * (1 + jitter))
	}
	return d
}