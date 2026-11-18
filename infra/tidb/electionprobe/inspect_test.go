package main

import (
	"context"
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/pingcap/kvproto/pkg/debugpb"
	"github.com/pingcap/kvproto/pkg/eraftpb"
	"github.com/pingcap/kvproto/pkg/raft_serverpb"
	"google.golang.org/grpc"
)

type inspectFixture struct {
	debugpb.UnimplementedDebugServer
	calls atomic.Int32
}

func (f *inspectFixture) RegionInfo(ctx context.Context, req *debugpb.RegionInfoRequest) (*debugpb.RegionInfoResponse, error) {
	f.calls.Add(1)
	return &debugpb.RegionInfoResponse{
		RaftLocalState:   &raft_serverpb.RaftLocalState{HardState: &eraftpb.HardState{Term: 7, Commit: 12}, LastIndex: 12},
		RaftApplyState:   &raft_serverpb.RaftApplyState{AppliedIndex: 12, CommitIndex: 12},
		RegionLocalState: &raft_serverpb.RegionLocalState{State: raft_serverpb.PeerState_Normal},
	}, nil
}

func TestReadOnlyPerVoterInspection(t *testing.T) {
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	server := grpc.NewServer()
	fixture := &inspectFixture{}
	debugpb.RegisterDebugServer(server, fixture)
	go server.Serve(listener)
	defer server.Stop()
	g, err := newGateway([]string{listener.Addr().String()})
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	body := `{"addr":"` + listener.Addr().String() + `","region_id":1,"timeout_ms":1000}`
	req := httptest.NewRequest(http.MethodPost, "/inspect", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	g.ServeHTTP(w, req)
	var result inspectResult
	if err := json.Unmarshal(w.Body.Bytes(), &result); err != nil {
		t.Fatal(err)
	}
	if w.Code != 200 || !result.OK || result.Term != 7 || result.AppliedIndex != 12 || result.PeerState != "Normal" {
		t.Fatalf("bad inspection response: %d %s", w.Code, w.Body.String())
	}
	if fixture.calls.Load() != 1 {
		t.Fatal("inspection unexpectedly retried")
	}
	bad := httptest.NewRequest(http.MethodPost, "/inspect", strings.NewReader(`{"addr":"127.0.0.2:1","region_id":1,"timeout_ms":1000}`))
	bad.Header.Set("Content-Type", "application/json")
	badw := httptest.NewRecorder()
	g.ServeHTTP(badw, bad)
	if badw.Code != 400 || fixture.calls.Load() != 1 {
		t.Fatal("non-allowlisted inspection was sent")
	}
}
