package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sync/atomic"
	"time"

	"github.com/pingcap/kvproto/pkg/debugpb"
)

type inspectRequest struct {
	Addr      string `json:"addr"`
	RegionID  uint64 `json:"region_id"`
	TimeoutMS int64  `json:"timeout_ms"`
}

type inspectResult struct {
	OK           bool   `json:"ok"`
	Error        string `json:"error"`
	Term         uint64 `json:"term"`
	LastIndex    uint64 `json:"last_index"`
	AppliedIndex uint64 `json:"applied_index"`
	CommitIndex  uint64 `json:"commit_index"`
	PeerState    string `json:"peer_state"`
}

// Read-only readiness diagnostic, never a leadership timestamp. Paused-workload
// fence writes plus per-voter applied indices gate the next isolation trial.
func (g *gateway) inspect(w http.ResponseWriter, r *http.Request) {
	var result inspectResult
	code := http.StatusOK
	defer func() {
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Cache-Control", "no-store")
		w.WriteHeader(code)
		_ = json.NewEncoder(w).Encode(result)
	}()
	if r.Method != http.MethodPost || r.Header.Get("Content-Type") != "application/json" {
		code, result.Error = http.StatusBadRequest, "use POST application/json"
		return
	}
	defer r.Body.Close()
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, 8192))
	dec.DisallowUnknownFields()
	var req inspectRequest
	if err := dec.Decode(&req); err != nil {
		code, result.Error = http.StatusBadRequest, err.Error()
		return
	}
	if err := dec.Decode(new(any)); err != io.EOF {
		code, result.Error = http.StatusBadRequest, "expected exactly one JSON object"
		return
	}
	u, allowed := g.upstreams[req.Addr]
	if !allowed || req.RegionID == 0 || req.TimeoutMS < 1 || req.TimeoutMS > maxTimeoutMS {
		code, result.Error = http.StatusBadRequest, "invalid address, Region or timeout"
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), time.Duration(req.TimeoutMS)*time.Millisecond)
	defer cancel()
	ctx = context.WithValue(ctx, attemptKey{}, new(atomic.Bool))
	reply, err := u.debug.RegionInfo(ctx, &debugpb.RegionInfoRequest{RegionId: req.RegionID})
	if err != nil {
		result.Error = err.Error()
		return
	}
	if reply.GetRaftLocalState() == nil || reply.GetRaftApplyState() == nil || reply.GetRegionLocalState() == nil {
		result.Error = "incomplete local Region state"
		return
	}
	result.Term = reply.GetRaftLocalState().GetHardState().GetTerm()
	result.LastIndex = reply.GetRaftLocalState().GetLastIndex()
	result.AppliedIndex = reply.GetRaftApplyState().GetAppliedIndex()
	result.CommitIndex = reply.GetRaftApplyState().GetCommitIndex()
	result.PeerState = reply.GetRegionLocalState().GetState().String()
	result.OK = result.Term > 0 && result.AppliedIndex > 0 && result.PeerState == "Normal"
	if !result.OK {
		result.Error = fmt.Sprintf("unready local state: %s term %d index %d", result.PeerState, result.Term, result.AppliedIndex)
	}
}
