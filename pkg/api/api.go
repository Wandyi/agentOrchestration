// Package api exposes the HTTP control plane.
//
// Three endpoints, intentionally narrow:
//
//   POST /v1/workflows           — submit a new workflow
//   GET  /v1/workflows/{id}      — fetch current state + event log
//   POST /v1/approvals/{id}      — record a human decision (resumes workflow)
//
// Auth, rate-limiting, and tenant resolution are middleware concerns and are
// stubbed here as a single tenant header. Production wires these through an
// edge gateway with mTLS + JWT + per-tenant quotas.
package api

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"strings"
	"time"

	"github.com/vaibhav/agentorch/pkg/approval"
	"github.com/vaibhav/agentorch/pkg/store"
	"github.com/vaibhav/agentorch/pkg/types"
	"github.com/vaibhav/agentorch/pkg/workflow"
)

type Server struct {
	Store    store.Store
	Approval *approval.Service
	Orch     *workflow.Orchestrator
}

func (s *Server) Routes() *http.ServeMux {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/workflows", s.submit)
	mux.HandleFunc("GET /v1/workflows/{id}", s.get)
	mux.HandleFunc("POST /v1/approvals/{id}", s.decide)
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte("ok"))
	})
	return mux
}

type submitReq struct {
	WorkflowID string          `json:"workflow_id"`
	AgentID    string          `json:"agent_id"`
	Goal       string          `json:"goal"`
	Input      json.RawMessage `json:"input"`
	Budget     types.Budget    `json:"budget"`
}

func (s *Server) submit(w http.ResponseWriter, r *http.Request) {
	tenant := types.TenantID(r.Header.Get("X-Tenant-Id"))
	user := types.UserID(r.Header.Get("X-User-Id"))
	if tenant == "" {
		writeErr(w, http.StatusUnauthorized, errors.New("missing tenant"))
		return
	}
	var req submitReq
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, err)
		return
	}
	if req.WorkflowID == "" || req.AgentID == "" || req.Goal == "" {
		writeErr(w, http.StatusBadRequest, errors.New("workflow_id, agent_id, goal required"))
		return
	}
	wf := &types.Workflow{
		ID: types.WorkflowID(req.WorkflowID), TenantID: tenant, UserID: user,
		AgentID: types.AgentID(req.AgentID), Goal: req.Goal,
		Input: req.Input, Budget: req.Budget,
	}
	ctx, cancel := context.WithTimeout(r.Context(), 5*time.Second)
	defer cancel()
	if err := s.Orch.Submit(ctx, wf); err != nil {
		writeErr(w, http.StatusInternalServerError, err)
		return
	}
	writeJSON(w, http.StatusAccepted, map[string]string{"workflow_id": req.WorkflowID})
}

func (s *Server) get(w http.ResponseWriter, r *http.Request) {
	id := types.WorkflowID(r.PathValue("id"))
	wf, err := s.Store.GetWorkflow(r.Context(), id)
	if err != nil {
		writeErr(w, http.StatusNotFound, err)
		return
	}
	events, _ := s.Store.LoadEvents(r.Context(), id)
	writeJSON(w, http.StatusOK, map[string]any{"workflow": wf, "events": events})
}

type decideReq struct {
	Decision string `json:"decision"` // approve | reject | escalate
	Comment  string `json:"comment"`
}

func (s *Server) decide(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	user := types.UserID(r.Header.Get("X-User-Id"))
	var req decideReq
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, err)
		return
	}
	d := approval.Decision(strings.ToLower(req.Decision))
	if err := s.Approval.Decide(r.Context(), id, user, d, req.Comment); err != nil {
		writeErr(w, http.StatusBadRequest, err)
		return
	}
	rec, _ := s.Approval.Get(id)
	if err := s.Orch.Resume(r.Context(), rec.WorkflowID); err != nil {
		// Resume failure is non-fatal — the recovery sweeper will pick it up.
		writeJSON(w, http.StatusAccepted, map[string]string{"warning": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "decided"})
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}

func writeErr(w http.ResponseWriter, code int, err error) {
	writeJSON(w, code, map[string]string{"error": err.Error()})
}