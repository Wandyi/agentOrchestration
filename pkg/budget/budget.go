// Package budget tracks and enforces cost ceilings.
//
// Two pieces:
//
//   - Charge: post-call accounting. Workers call Charge after every LLM /
//     tool invocation. Charges are recorded against (workflow, tenant, day)
//     atomically so Authorize sees them.
//   - Authorize: pre-call check. Asks "may we spend up to <est> on this
//     workflow / tenant right now?". Returns either an allowance or a
//     denial with the dimension that would be exceeded.
//
// The split avoids the common bug of "checked before but spent after",
// which under-counts in-flight calls. Authorize reserves; Settle finalizes
// the actual charge; if the call fails, the worker calls Release.
package budget

import (
	"context"
	"errors"
	"sync"
	"time"

	"github.com/vaibhav/agentorch/pkg/tenant"
	"github.com/vaibhav/agentorch/pkg/types"
)

var ErrBudgetExceeded = errors.New("budget exceeded")

// Reservation is the receipt of an Authorize call. The caller MUST eventually
// Settle or Release it — leaks are inevitable, so we expire reservations on a
// timer (workflow's wall-clock budget).
type Reservation struct {
	ID         string
	Tenant     types.TenantID
	WorkflowID types.WorkflowID
	Reserved   types.Budget
	ExpiresAt  time.Time
}

type Manager struct {
	mu           sync.Mutex
	tenants      tenant.Repository
	dailySpent   map[types.TenantID]types.Budget
	wfSpent      map[types.WorkflowID]types.Budget
	reservations map[string]Reservation
	day          string // YYYY-MM-DD; rolls over at UTC midnight
	now          func() time.Time
	nextResID    int64
}

func NewManager(tr tenant.Repository) *Manager {
	return &Manager{
		tenants:      tr,
		dailySpent:   make(map[types.TenantID]types.Budget),
		wfSpent:      make(map[types.WorkflowID]types.Budget),
		reservations: make(map[string]Reservation),
		now:          time.Now,
		day:          time.Now().UTC().Format("2006-01-02"),
	}
}

// Authorize attempts to reserve <est> on behalf of (tenant, workflow). The
// estimate is the planner's best guess (based on the model's max_tokens and
// the tool's posted CostMicros). Settle later corrects to the real charge.
func (m *Manager) Authorize(ctx context.Context, t types.TenantID, wf types.WorkflowID, est types.Budget) (Reservation, error) {
	tn, err := m.tenants.Get(ctx, t)
	if err != nil {
		return Reservation{}, err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.rolloverLocked()
	// Sum of (committed + reserved) per dim must stay under tenant + workflow caps.
	dailyProj := m.dailySpent[t].Add(est)
	if dim := tn.DailyBudget.Exceeds(dailyProj); dim != "" {
		return Reservation{}, errBudget("daily", dim)
	}
	wfProj := m.wfSpent[wf].Add(est)
	if dim := tn.WorkflowBudget.Exceeds(wfProj); dim != "" {
		return Reservation{}, errBudget("workflow", dim)
	}
	if dim := tn.StepBudget.Exceeds(est); dim != "" {
		return Reservation{}, errBudget("step", dim)
	}
	m.nextResID++
	r := Reservation{
		ID:         resID(t, wf, m.nextResID),
		Tenant:     t,
		WorkflowID: wf,
		Reserved:   est,
		ExpiresAt:  m.now().Add(60 * time.Second),
	}
	m.reservations[r.ID] = r
	// Reservations are accounted as already-spent for the purpose of the next
	// Authorize. Settle/Release reconciles.
	m.dailySpent[t] = dailyProj
	m.wfSpent[wf] = wfProj
	return r, nil
}

// Settle finalizes the actual charge. If actual < reserved, the difference is
// returned to the budget. If actual > reserved, the overage is recorded and
// future Authorize calls see it.
func (m *Manager) Settle(_ context.Context, r Reservation, actual types.Budget) {
	m.mu.Lock()
	defer m.mu.Unlock()
	delta := diff(actual, r.Reserved)
	m.dailySpent[r.Tenant] = m.dailySpent[r.Tenant].Add(delta)
	m.wfSpent[r.WorkflowID] = m.wfSpent[r.WorkflowID].Add(delta)
	delete(m.reservations, r.ID)
}

// Release rolls back a reservation when the call didn't happen.
func (m *Manager) Release(_ context.Context, r Reservation) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.dailySpent[r.Tenant] = subtract(m.dailySpent[r.Tenant], r.Reserved)
	m.wfSpent[r.WorkflowID] = subtract(m.wfSpent[r.WorkflowID], r.Reserved)
	delete(m.reservations, r.ID)
}

func (m *Manager) Spent(wf types.WorkflowID) types.Budget {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.wfSpent[wf]
}

func (m *Manager) rolloverLocked() {
	d := m.now().UTC().Format("2006-01-02")
	if d != m.day {
		m.dailySpent = make(map[types.TenantID]types.Budget)
		m.day = d
	}
}

func diff(actual, reserved types.Budget) types.Budget {
	return types.Budget{
		USDMicros:    actual.USDMicros - reserved.USDMicros,
		InputTokens:  actual.InputTokens - reserved.InputTokens,
		OutputTokens: actual.OutputTokens - reserved.OutputTokens,
		WallClock:    actual.WallClock - reserved.WallClock,
		StepLimit:    actual.StepLimit - reserved.StepLimit,
	}
}

func subtract(a, b types.Budget) types.Budget {
	out := types.Budget{
		USDMicros:    a.USDMicros - b.USDMicros,
		InputTokens:  a.InputTokens - b.InputTokens,
		OutputTokens: a.OutputTokens - b.OutputTokens,
		WallClock:    a.WallClock - b.WallClock,
		StepLimit:    a.StepLimit - b.StepLimit,
	}
	// Avoid negative spent counters from races; they break the projection
	// without breaking correctness, but make dashboards confusing.
	if out.USDMicros < 0 {
		out.USDMicros = 0
	}
	if out.InputTokens < 0 {
		out.InputTokens = 0
	}
	if out.OutputTokens < 0 {
		out.OutputTokens = 0
	}
	if out.WallClock < 0 {
		out.WallClock = 0
	}
	if out.StepLimit < 0 {
		out.StepLimit = 0
	}
	return out
}

func errBudget(scope, dim string) error {
	return budgetErr{scope: scope, dim: dim}
}

type budgetErr struct{ scope, dim string }

func (e budgetErr) Error() string { return "budget exceeded: " + e.scope + "/" + e.dim }
func (e budgetErr) Is(target error) bool { return target == ErrBudgetExceeded }

func resID(t types.TenantID, wf types.WorkflowID, n int64) string {
	return string(t) + "/" + string(wf) + "/" + itoa(n)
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