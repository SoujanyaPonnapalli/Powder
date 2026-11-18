package main

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/pingcap/kvproto/pkg/errorpb"
	"github.com/pingcap/kvproto/pkg/kvrpcpb"
	"github.com/pingcap/kvproto/pkg/metapb"
	"github.com/pingcap/kvproto/pkg/tikvpb"
	"golang.org/x/net/http2"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/connectivity"
	"google.golang.org/grpc/peer"
	"google.golang.org/grpc/status"
)

type fakeTiKV struct {
	tikvpb.UnimplementedTikvServer
	calls atomic.Int64
	put   func(context.Context, *kvrpcpb.RawPutRequest) (*kvrpcpb.RawPutResponse, error)
}

func (s *fakeTiKV) RawPut(ctx context.Context, req *kvrpcpb.RawPutRequest) (*kvrpcpb.RawPutResponse, error) {
	s.calls.Add(1)
	return s.put(ctx, req)
}

func testGateway(t *testing.T, put func(context.Context, *kvrpcpb.RawPutRequest) (*kvrpcpb.RawPutResponse, error)) (*gateway, *fakeTiKV, string) {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	s := grpc.NewServer()
	fake := &fakeTiKV{put: put}
	tikvpb.RegisterTikvServer(s, fake)
	go func() { _ = s.Serve(ln) }()
	t.Cleanup(func() { s.Stop(); _ = ln.Close() })
	addr := ln.Addr().String()
	g, err := newGateway([]string{addr, addr}) // Duplicates must not create channels.
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(g.Close)
	waitReady(t, g.upstreams[addr].conn)
	if len(g.upstreams) != 1 || fake.calls.Load() != 0 {
		t.Fatal("warming must create one connection and send no RawPut")
	}
	return g, fake, addr
}

func waitReady(t *testing.T, conn *grpc.ClientConn) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	for state := conn.GetState(); state != connectivity.Ready; state = conn.GetState() {
		if !conn.WaitForStateChange(ctx, state) {
			t.Fatalf("connection did not warm: %s", conn.GetState())
		}
	}
}

func validInput(addr string) map[string]any {
	return map[string]any{
		"addr": addr, "region_id": uint64(1<<53 + 17), "conf_ver": 3,
		"version": 7, "peer_id": 11, "store_id": 13,
		"key": "probe/\x00é", "value": "value", "timeout_ms": 1000,
	}
}

func encodeInput(t *testing.T, input map[string]any) []byte {
	t.Helper()
	body, err := json.Marshal(input)
	if err != nil {
		t.Fatal(err)
	}
	return body
}

func decodeResult(t *testing.T, body io.Reader) writeResult {
	t.Helper()
	var result writeResult
	if err := json.NewDecoder(body).Decode(&result); err != nil {
		t.Fatal(err)
	}
	return result
}

func postInput(t *testing.T, g *gateway, input map[string]any) (int, writeResult) {
	t.Helper()
	r := httptest.NewRequest(http.MethodPost, "/write", bytes.NewReader(encodeInput(t, input)))
	r.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	g.ServeHTTP(w, r)
	return w.Code, decodeResult(t, w.Body)
}

func assertTiming(t *testing.T, result writeResult) {
	t.Helper()
	if result.StartedUnixNS <= 0 || result.FinishedUnixNS < result.StartedUnixNS || result.ElapsedNS <= 0 {
		t.Fatalf("bad RPC timestamps: %+v", result)
	}
}

func TestRawPutContextAndWarmConnection(t *testing.T) {
	requests := make(chan *kvrpcpb.RawPutRequest, 2)
	remotes := make(chan string, 2)
	g, fake, addr := testGateway(t, func(ctx context.Context, req *kvrpcpb.RawPutRequest) (*kvrpcpb.RawPutResponse, error) {
		deadline, ok := ctx.Deadline()
		if !ok || time.Until(deadline) <= 0 || time.Until(deadline) > 1100*time.Millisecond {
			t.Errorf("missing or incorrect deadline: %v %v", deadline, ok)
		}
		p, _ := peer.FromContext(ctx)
		remotes <- p.Addr.String()
		requests <- req
		return &kvrpcpb.RawPutResponse{}, nil
	})
	httpServer := httptest.NewServer(g)
	t.Cleanup(httpServer.Close)
	for _, value := range []string{"value", ""} {
		input := validInput(addr)
		input["value"] = value
		before := time.Now().UnixNano()
		resp, err := httpServer.Client().Post(httpServer.URL+"/write", "application/json; charset=utf-8", bytes.NewReader(encodeInput(t, input)))
		if err != nil {
			t.Fatal(err)
		}
		result := decodeResult(t, resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK || !result.OK || result.ErrorKind != "" || result.Error != "" || result.NotLeader {
			t.Fatalf("unexpected success response: HTTP %d %+v", resp.StatusCode, result)
		}
		assertTiming(t, result)
		if result.StartedUnixNS < before || result.FinishedUnixNS > time.Now().UnixNano() {
			t.Fatalf("RPC times fall outside HTTP request: %+v", result)
		}
		req := <-requests
		ctx := req.GetContext()
		if ctx.GetRegionId() != 1<<53+17 || ctx.GetRegionEpoch().GetConfVer() != 3 || ctx.GetRegionEpoch().GetVersion() != 7 || ctx.GetPeer().GetId() != 11 || ctx.GetPeer().GetStoreId() != 13 || ctx.GetMaxExecutionDurationMs() != 1000 {
			t.Fatalf("incorrect routing context: %v", ctx)
		}
		if req.GetCf() != "default" || string(req.GetKey()) != "probe/\x00é" || string(req.GetValue()) != value || req.GetTtl() != 0 || req.GetForCas() || ctx.GetIsRetryRequest() || ctx.GetReplicaRead() {
			t.Fatalf("incorrect RawPut: %v", req)
		}
	}
	if first, second := <-remotes, <-remotes; first != second {
		t.Fatalf("connection was not reused: %q vs %q", first, second)
	}
	if fake.calls.Load() != 2 {
		t.Fatalf("got %d RawPut calls, want one per HTTP request", fake.calls.Load())
	}
}

func TestErrorsAreSingleAttempt(t *testing.T) {
	cases := []struct {
		name   string
		reply  *kvrpcpb.RawPutResponse
		err    error
		kind   string
		leader *metapb.Peer
	}{
		{name: "transport", err: status.Error(codes.Unavailable, "injected unavailable"), kind: "transport"},
		{name: "remote deadline", err: status.Error(codes.DeadlineExceeded, "injected deadline"), kind: "deadline"},
		{name: "region", reply: &kvrpcpb.RawPutResponse{RegionError: &errorpb.Error{EpochNotMatch: &errorpb.EpochNotMatch{}}}, kind: "region"},
		{name: "empty region error", reply: &kvrpcpb.RawPutResponse{RegionError: &errorpb.Error{}}, kind: "region"},
		{name: "not leader", reply: &kvrpcpb.RawPutResponse{RegionError: &errorpb.Error{NotLeader: &errorpb.NotLeader{RegionId: 17, Leader: &metapb.Peer{Id: 29, StoreId: 31}}}}, kind: "not_leader", leader: &metapb.Peer{Id: 29, StoreId: 31}},
		{name: "unknown leader", reply: &kvrpcpb.RawPutResponse{RegionError: &errorpb.Error{NotLeader: &errorpb.NotLeader{RegionId: 17}}}, kind: "not_leader"},
		{name: "kv", reply: &kvrpcpb.RawPutResponse{Error: "injected KV failure"}, kind: "kv"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			g, fake, addr := testGateway(t, func(context.Context, *kvrpcpb.RawPutRequest) (*kvrpcpb.RawPutResponse, error) {
				return tc.reply, tc.err
			})
			code, result := postInput(t, g, validInput(addr))
			if code != http.StatusOK || result.OK || result.ErrorKind != tc.kind || result.Error == "" || result.NotLeader != (tc.kind == "not_leader") {
				t.Fatalf("unexpected error response: HTTP %d %+v", code, result)
			}
			if result.LeaderPeerID != tc.leader.GetId() || result.LeaderStoreID != tc.leader.GetStoreId() {
				t.Fatalf("wrong leader extraction: %+v", result)
			}
			assertTiming(t, result)
			if fake.calls.Load() != 1 {
				t.Fatalf("got %d calls for one failed write", fake.calls.Load())
			}
		})
	}
}

func TestDeadlineCancelsSingleRPC(t *testing.T) {
	cancelled := make(chan struct{})
	g, fake, addr := testGateway(t, func(ctx context.Context, _ *kvrpcpb.RawPutRequest) (*kvrpcpb.RawPutResponse, error) {
		<-ctx.Done()
		close(cancelled)
		return nil, status.FromContextError(ctx.Err()).Err()
	})
	input := validInput(addr)
	input["timeout_ms"] = 80
	code, result := postInput(t, g, input)
	if code != http.StatusOK || result.OK || result.ErrorKind != "deadline" {
		t.Fatalf("unexpected deadline result: HTTP %d %+v", code, result)
	}
	assertTiming(t, result)
	if result.ElapsedNS < int64(50*time.Millisecond) || result.ElapsedNS > int64(time.Second) {
		t.Fatalf("deadline was not bounded: %v", time.Duration(result.ElapsedNS))
	}
	select {
	case <-cancelled:
	case <-time.After(time.Second):
		t.Fatal("deadline did not cancel server context")
	}
	if fake.calls.Load() != 1 {
		t.Fatalf("deadline retried: %d calls", fake.calls.Load())
	}
}

func TestHTTPContextCancellation(t *testing.T) {
	started := make(chan struct{})
	g, fake, addr := testGateway(t, func(ctx context.Context, _ *kvrpcpb.RawPutRequest) (*kvrpcpb.RawPutResponse, error) {
		close(started)
		<-ctx.Done()
		return nil, status.FromContextError(ctx.Err()).Err()
	})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	r := httptest.NewRequest(http.MethodPost, "/write", bytes.NewReader(encodeInput(t, validInput(addr)))).WithContext(ctx)
	r.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	done := make(chan struct{})
	go func() { g.ServeHTTP(w, r); close(done) }()
	select {
	case <-started:
	case <-time.After(time.Second):
		t.Fatal("RPC did not reach server")
	}
	cancel()
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("HTTP cancellation did not stop RPC")
	}
	result := decodeResult(t, w.Body)
	if result.OK || result.ErrorKind != "transport" || fake.calls.Load() != 1 {
		t.Fatalf("unexpected cancelled result: %+v, calls=%d", result, fake.calls.Load())
	}
}

func TestInputAndAddressProtection(t *testing.T) {
	g, fake, addr := testGateway(t, func(context.Context, *kvrpcpb.RawPutRequest) (*kvrpcpb.RawPutResponse, error) {
		return &kvrpcpb.RawPutResponse{}, nil
	})
	cases := []struct {
		name  string
		field string
		value any
		code  int
	}{
		{"unlisted", "addr", "127.0.0.2:20160", http.StatusForbidden},
		{"metadata service", "addr", "169.254.169.254:80", http.StatusForbidden},
		{"hostname", "addr", "localhost:20160", http.StatusForbidden},
		{"resolver scheme", "addr", "dns:///" + addr, http.StatusForbidden},
		{"URL", "addr", "http://" + addr, http.StatusForbidden},
		{"padded address", "addr", addr + " ", http.StatusForbidden},
		{"missing address", "addr", nil, http.StatusForbidden},
		{"negative ID", "region_id", -1, http.StatusBadRequest},
		{"fractional ID", "region_id", 1.5, http.StatusBadRequest},
		{"string ID", "region_id", "17", http.StatusBadRequest},
		{"overflow ID", "region_id", json.RawMessage("18446744073709551616"), http.StatusBadRequest},
		{"zero timeout", "timeout_ms", 0, http.StatusBadRequest},
		{"negative timeout", "timeout_ms", -1, http.StatusBadRequest},
		{"long timeout", "timeout_ms", maxTimeoutMS + 1, http.StatusBadRequest},
		{"fractional timeout", "timeout_ms", 1.5, http.StatusBadRequest},
		{"overflow timeout", "timeout_ms", json.RawMessage("9223372036854775808"), http.StatusBadRequest},
		{"null timeout", "timeout_ms", json.RawMessage("null"), http.StatusBadRequest},
		{"missing timeout", "timeout_ms", nil, http.StatusBadRequest},
		{"empty key", "key", "", http.StatusBadRequest},
		{"large key", "key", strings.Repeat("é", maxKeyBytes/2+1), http.StatusBadRequest},
		{"large value", "value", strings.Repeat("v", maxValueBytes+1), http.StatusBadRequest},
		{"missing value", "value", nil, http.StatusBadRequest},
		{"null value", "value", json.RawMessage("null"), http.StatusBadRequest},
		{"nonstring value", "value", []int{1, 2}, http.StatusBadRequest},
		{"unknown field", "retry", true, http.StatusBadRequest},
	}
	for _, field := range []string{"region_id", "conf_ver", "version", "peer_id", "store_id"} {
		cases = append(cases, struct {
			name  string
			field string
			value any
			code  int
		}{"zero " + field, field, 0, http.StatusBadRequest})
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			input := validInput(addr)
			if tc.value == nil {
				delete(input, tc.field)
			} else {
				input[tc.field] = tc.value
			}
			code, result := postInput(t, g, input)
			if code != tc.code || result.OK || result.ErrorKind == "" || result.Error == "" || result.StartedUnixNS != 0 || result.FinishedUnixNS != 0 || result.ElapsedNS != 0 {
				t.Fatalf("bad rejection: HTTP %d %+v", code, result)
			}
		})
	}
	for _, tc := range []struct {
		name, body string
		code       int
	}{
		{"empty", "", http.StatusBadRequest},
		{"array", "[]", http.StatusBadRequest},
		{"malformed", "{", http.StatusBadRequest},
		{"trailing object", string(encodeInput(t, validInput(addr))) + " {}", http.StatusBadRequest},
		{"trailing garbage", string(encodeInput(t, validInput(addr))) + " x", http.StatusBadRequest},
		{"oversize body", strings.Repeat(" ", maxBodyBytes+1), http.StatusRequestEntityTooLarge},
		{"oversize trailing body", string(encodeInput(t, validInput(addr))) + strings.Repeat(" ", maxBodyBytes), http.StatusRequestEntityTooLarge},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := httptest.NewRequest(http.MethodPost, "/write", strings.NewReader(tc.body))
			r.Header.Set("Content-Type", "application/json")
			w := httptest.NewRecorder()
			g.ServeHTTP(w, r)
			result := decodeResult(t, w.Body)
			if w.Code != tc.code || result.OK || result.StartedUnixNS != 0 {
				t.Fatalf("bad JSON rejection: HTTP %d %+v", w.Code, result)
			}
		})
	}
	if fake.calls.Load() != 0 {
		t.Fatalf("invalid input caused %d RawPut calls", fake.calls.Load())
	}
}

func TestHTTPRoutes(t *testing.T) {
	g, fake, addr := testGateway(t, func(context.Context, *kvrpcpb.RawPutRequest) (*kvrpcpb.RawPutResponse, error) {
		return &kvrpcpb.RawPutResponse{}, nil
	})
	for _, tc := range []struct {
		method, path, contentType string
		code                      int
	}{
		{http.MethodGet, "/health", "", http.StatusOK},
		{http.MethodPost, "/health", "application/json", http.StatusMethodNotAllowed},
		{http.MethodGet, "/write", "application/json", http.StatusMethodNotAllowed},
		{http.MethodPost, "/write", "", http.StatusUnsupportedMediaType},
		{http.MethodPost, "/write", "text/plain", http.StatusUnsupportedMediaType},
		{http.MethodOptions, "/write", "", http.StatusMethodNotAllowed},
		{http.MethodPost, "/write/", "application/json", http.StatusNotFound},
	} {
		r := httptest.NewRequest(tc.method, tc.path, bytes.NewReader(encodeInput(t, validInput(addr))))
		r.Header.Set("Content-Type", tc.contentType)
		w := httptest.NewRecorder()
		g.ServeHTTP(w, r)
		if w.Code != tc.code || w.Header().Get("Content-Type") != "application/json" || w.Header().Get("Access-Control-Allow-Origin") != "" {
			t.Fatalf("bad route response for %s %s: HTTP %d", tc.method, tc.path, w.Code)
		}
		var fields map[string]json.RawMessage
		if err := json.Unmarshal(w.Body.Bytes(), &fields); err != nil || len(fields) != 9 {
			t.Fatalf("unstable response schema: %s (%v)", w.Body, err)
		}
	}
	if fake.calls.Load() != 0 {
		t.Fatalf("health/rejected route sent %d RPCs", fake.calls.Load())
	}
}

func TestAddressAndCLIValidation(t *testing.T) {
	for _, tc := range []struct {
		addr     string
		loopback bool
		valid    bool
	}{
		{"127.0.0.1:8771", true, true}, {"127.0.0.1:0", true, true}, {"[::1]:8771", true, true},
		{"10.0.0.1:20160", false, true}, {"[::1]:20160", false, true},
		{"0.0.0.0:8771", true, false}, {"[::]:8771", true, false}, {":8771", true, false},
		{"10.0.0.1:8771", true, false}, {"8.8.8.8:8771", true, false}, {"localhost:8771", true, false},
		{"localhost:20160", false, false}, {"dns:///10.0.0.1:20160", false, false},
		{"127.0.0.1:0", false, false}, {"127.0.0.1:65536", false, false},
		{"0.0.0.0:20160", false, false}, {"224.0.0.1:20160", false, false}, {"[fe80::1%eth0]:20160", false, false},
	} {
		if err := validateAddress(tc.addr, tc.loopback); (err == nil) != tc.valid {
			t.Errorf("validateAddress(%q, %v) = %v, want valid=%v", tc.addr, tc.loopback, err, tc.valid)
		}
	}
	var addrs addressFlags
	if err := addrs.Set("10.0.0.1:20160, 10.0.0.2:20160"); err != nil {
		t.Fatal(err)
	}
	if err := addrs.Set("10.0.0.3:20160"); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual([]string(addrs), []string{"10.0.0.1:20160", "10.0.0.2:20160", "10.0.0.3:20160"}) {
		t.Fatalf("repeated/comma allowlist parsed incorrectly: %v", addrs)
	}
	if err := addrs.Set("10.0.0.4:20160,"); err == nil {
		t.Fatal("empty allowlist entry accepted")
	}
	if _, err := newGateway(nil); err == nil {
		t.Fatal("empty allowlist accepted")
	}
	for _, args := range [][]string{
		nil, {"other"}, {"serve"},
		{"serve", "--listen", "0.0.0.0:8771", "--allow-addr", "10.0.0.1:20160"},
		{"serve", "--allow-addr", "localhost:20160"},
		{"serve", "unexpected"},
	} {
		if err := run(context.Background(), args); err == nil {
			t.Fatalf("invalid CLI accepted: %v", args)
		}
	}
}

func TestTransparentRetryCannotSendSecondStream(t *testing.T) {
	// REFUSED_STREAM is transparently retried by gRPC even with WithDisableRetry.
	// A real HTTP/2 peer forces that path; count actual request HEADERS on wire.
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	var streams atomic.Int64
	serverDone := make(chan struct{})
	go func() {
		defer close(serverDone)
		conn, err := ln.Accept()
		if err != nil {
			return
		}
		defer conn.Close()
		_ = conn.SetDeadline(time.Now().Add(5 * time.Second))
		preface := make([]byte, len(http2.ClientPreface))
		if _, err := io.ReadFull(conn, preface); err != nil || string(preface) != http2.ClientPreface {
			return
		}
		framer := http2.NewFramer(conn, conn)
		if err := framer.WriteSettings(); err != nil {
			return
		}
		for {
			frame, err := framer.ReadFrame()
			if err != nil {
				return
			}
			switch f := frame.(type) {
			case *http2.SettingsFrame:
				if !f.IsAck() {
					_ = framer.WriteSettingsAck()
				}
			case *http2.HeadersFrame:
				streams.Add(1)
				_ = framer.WriteRSTStream(f.StreamID, http2.ErrCodeRefusedStream)
			case *http2.PingFrame:
				if !f.IsAck() {
					_ = framer.WritePing(true, f.Data)
				}
			}
		}
	}()
	t.Cleanup(func() {
		_ = ln.Close()
		select {
		case <-serverDone:
		case <-time.After(time.Second):
			t.Error("HTTP/2 peer failed to stop")
		}
	})
	addr := ln.Addr().String()
	g, err := newGateway([]string{addr})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(g.Close)
	waitReady(t, g.upstreams[addr].conn)
	code, result := postInput(t, g, validInput(addr))
	if code != http.StatusOK || result.OK || result.ErrorKind != "transport" || !strings.Contains(result.Error, "additional gRPC wire attempt disabled") {
		t.Fatalf("transparent retry was not explicitly blocked: HTTP %d %+v", code, result)
	}
	if streams.Load() != 1 {
		t.Fatalf("transparent retry sent %d streams, want exactly one", streams.Load())
	}
}
