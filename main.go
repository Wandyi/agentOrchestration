// Demo entrypoint for the agent orchestration platform.
//
// Wires together every subsystem with in-memory implementations, registers
// a couple of tools and a scripted LLM, then submits a workflow and prints
// the resulting trace + event log so you can see the loop end-to-end.
//
// Run:   go run .
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/vaibhav/agentorch/pkg/agent"
	"github.com/vaibhav/agentorch/pkg/api"
	"github.com/vaibhav/agentorch/pkg/approval"
	"github.com/vaibhav/agentorch/pkg/budget"
	"github.com/vaibhav/agentorch/pkg/llm"
	"github.com/vaibhav/agentorch/pkg/observability"
	"github.com/vaibhav/agentorch/pkg/queue"
	"github.com/vaibhav/agentorch/pkg/retry"
	"github.com/vaibhav/agentorch/pkg/store"
	"github.com/vaibhav/agentorch/pkg/tenant"
	"github.com/vaibhav/agentorch/pkg/tools"
	"github.com/vaibhav/agentorch/pkg/types"
	"github.com/vaibhav/agentorch/pkg/workflow"
)

func main() {
	ctx, cancel := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer cancel()

	// ── Wire the platform: replace any of these with a production impl
	// (Postgres store, Kafka queue, Anthropic LLM, OTel observer) and the
	// rest keeps working unchanged. ──
	st := store.NewInMemoryStore()
	q := queue.NewFairQueue(10_000)
	obs := observability.NewMem()
	tnts := tenant.NewMemRepo()
	tnts.Put(tenant.Tenant{
		ID: "acme", Name: "Acme Inc",
		AllowedTools:  []string{"web_search", "send_email", "request_approval", "sleep"},
		AllowedModels: []string{"opus-4.7"},
		DailyBudget:   types.Budget{USDMicros: 10_000_000, InputTokens: 10_000_000, OutputTokens: 5_000_000},
		WorkflowBudget: types.Budget{USDMicros: 1_000_000, StepLimit: 25},
		StepBudget:    types.Budget{USDMicros: 100_000, InputTokens: 100_000, OutputTokens: 50_000},
		MaxConcurrentWorkflows: 100,
	})
	bud := budget.NewManager(tenant.NewCachedRepo(tnts, 30*time.Second))

	// Tools — schemas double as both LLM-facing descriptions and the
	// validation contract on the server side.
	reg := tools.NewRegistry()
	_ = reg.Register(tools.Tool{
		Name: "web_search", Description: "Search the web; returns top results.",
		InputSchema: json.RawMessage(`{"type":"object","properties":{"q":{"type":"string"}},"required":["q"]}`),
		CostMicros:  1_000,
		Handler: func(_ context.Context, _ string, in json.RawMessage) (json.RawMessage, error) {
			return json.RawMessage(`{"results":["WikiPage on agent orchestration","Anthropic blog post"]}`), nil
		},
	})
	_ = reg.Register(tools.Tool{
		Name: "send_email", Description: "Send an email. Side-effectful — requires approval.",
		InputSchema:   json.RawMessage(`{"type":"object","properties":{"to":{"type":"string"},"body":{"type":"string"}},"required":["to","body"]}`),
		CostMicros:    100,
		SideEffectful: true,
		Handler: func(_ context.Context, idem string, _ json.RawMessage) (json.RawMessage, error) {
			fmt.Printf("    [tool] send_email idem=%s\n", idem)
			return json.RawMessage(`{"sent":true}`), nil
		},
	})
	_ = reg.Register(tools.Tool{
		Name: "request_approval", Description: "Pause and ask a human to approve.",
		InputSchema: json.RawMessage(`{"type":"object","properties":{"reason":{"type":"string"}}}`),
		Handler: func(_ context.Context, _ string, in json.RawMessage) (json.RawMessage, error) {
			return in, nil
		},
	})
	_ = reg.Register(tools.Tool{
		Name: "sleep", Description: "Sleep for N seconds (durable timer).",
		InputSchema: json.RawMessage(`{"type":"object","properties":{"seconds":{"type":"integer"}}}`),
		Handler: func(_ context.Context, _ string, in json.RawMessage) (json.RawMessage, error) {
			return in, nil
		},
	})

	// Scripted planner — drives one workflow through search → email → done.
	mockLLM := llm.NewMockClient()
	mockLLM.Script("research", llm.Response{
		StopReason: "tool_use", InputTokens: 200, OutputTokens: 30, CostMicros: 4_000,
		ToolUses: []llm.ToolUse{{ID: "1", Name: "web_search", Input: json.RawMessage(`{"q":"agent orchestration"}`)}},
	})
	mockLLM.Script("WikiPage", llm.Response{
		StopReason: "end_turn", Content: "Research summary: agent orchestration is the substrate for autonomous LLM workflows.",
		InputTokens: 400, OutputTokens: 40, CostMicros: 5_000,
	})

	mem := agent.NewMemory()
	apprSvc := approval.NewService(nil)

	eng := &agent.Engine{
		LLM: mockLLM, Tools: reg, Memory: mem, Budget: bud, Obs: obs,
		AgentDefs: map[types.AgentID]agent.Definition{
			"researcher": {
				ID: "researcher", Model: "opus-4.7",
				SystemPrompt: "You are a research agent. Use tools to investigate, then summarize.",
				AllowedTools: []string{"web_search", "send_email", "request_approval", "sleep"},
				MaxRecallK:   3, MaxRecentK: 8,
				StepTimeout:  10 * time.Second,
				RetryPolicy:  retry.DefaultPolicy(),
			},
		},
	}

	orch := workflow.NewOrchestrator(st, q, eng, obs, 4)
	go orch.Run(ctx)

	srv := &http.Server{
		Addr:    ":8080",
		Handler: (&api.Server{Store: st, Approval: apprSvc, Orch: orch}).Routes(),
	}
	go func() {
		fmt.Println("[api] listening on :8080  (POST /v1/workflows, GET /v1/workflows/{id})")
		_ = srv.ListenAndServe()
	}()

	// Submit a sample workflow programmatically so the demo is self-contained.
	wf := &types.Workflow{
		ID: "wf-demo-1", TenantID: "acme", UserID: "u1", AgentID: "researcher",
		Goal:   "research agent orchestration platforms and summarize the key tradeoffs",
		Budget: types.Budget{USDMicros: 500_000, StepLimit: 10, WallClock: 5 * time.Minute},
	}
	if err := orch.Submit(ctx, wf); err != nil {
		fmt.Println("submit:", err)
		os.Exit(1)
	}

	// Poll until terminal so the demo exits deterministically.
	deadline := time.Now().Add(15 * time.Second)
	for time.Now().Before(deadline) {
		w, err := st.GetWorkflow(ctx, wf.ID)
		if err == nil && isTerminal(w.Status) {
			break
		}
		time.Sleep(100 * time.Millisecond)
	}

	printSummary(ctx, st, obs, wf.ID)

	shutCtx, c := context.WithTimeout(context.Background(), 2*time.Second)
	defer c()
	_ = srv.Shutdown(shutCtx)
	cancel()
}

func isTerminal(s types.WorkflowStatus) bool {
	switch s {
	case types.StatusSucceeded, types.StatusFailed,
		types.StatusCancelled, types.StatusBudgetExhausted:
		return true
	}
	return false
}

func printSummary(ctx context.Context, st store.Store, obs *observability.MemObserver, id types.WorkflowID) {
	w, err := st.GetWorkflow(ctx, id)
	if err != nil {
		fmt.Println("could not fetch workflow:", err)
		return
	}
	fmt.Println()
	fmt.Println(strings.Repeat("─", 60))
	fmt.Printf("Workflow %s  status=%s steps=%d\n", w.ID, w.Status, w.StepCount)
	fmt.Printf("  goal:    %s\n", w.Goal)
	fmt.Printf("  spent:   %s\n", w.Spent)
	fmt.Printf("  result:  %s\n", string(w.Result))
	evs, _ := st.LoadEvents(ctx, id)
	fmt.Printf("  events (%d):\n", len(evs))
	for _, e := range evs {
		fmt.Printf("    seq=%d  %-25s  step=%s\n", e.SeqNo, e.Type, e.StepID)
	}
	_, counters, _, _ := obs.Snapshot()
	if len(counters) > 0 {
		fmt.Println("  counters:")
		for k, v := range counters {
			fmt.Printf("    %s = %d\n", k, v)
		}
	}
	fmt.Println(strings.Repeat("─", 60))
}