package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime"
	"net/http"
	"net/netip"
	"sync/atomic"
	"time"

	"github.com/pingcap/kvproto/pkg/debugpb"
	"github.com/pingcap/kvproto/pkg/kvrpcpb"
	"github.com/pingcap/kvproto/pkg/metapb"
	"github.com/pingcap/kvproto/pkg/tikvpb"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"
)

const (
	maxKeyBytes   = 4 << 10
	maxValueBytes = 64 << 10
	maxBodyBytes  = 512 << 10 // Includes worst-case JSON escaping of key/value.
	maxTimeoutMS  = 15000
)

// Key and value are JSON strings used as UTF-8 bytes, not base64. An explicitly
// empty value is valid; omitted/null values are not. Every ID/epoch is positive.
type writeRequest struct {
	Addr      string  `json:"addr"`
	RegionID  uint64  `json:"region_id"`
	ConfVer   uint64  `json:"conf_ver"`
	Version   uint64  `json:"version"`
	PeerID    uint64  `json:"peer_id"`
	StoreID   uint64  `json:"store_id"`
	Key       string  `json:"key"`
	Value     *string `json:"value"`
	TimeoutMS int64   `json:"timeout_ms"`
}

// For attempted RPCs, times bracket just the RawPut call (not HTTP decoding or
// encoding); elapsed uses Go's monotonic clock. Rejected requests have zero times.
// HTTP 200 means an attempt completed, NOT that the write succeeded: inspect OK.
// A deadline/transport error cannot establish whether TiKV committed the write.
type writeResult struct {
	OK             bool   `json:"ok"`
	ErrorKind      string `json:"error_kind"`
	Error          string `json:"error"`
	NotLeader      bool   `json:"not_leader"`
	LeaderPeerID   uint64 `json:"leader_peer_id"`
	LeaderStoreID  uint64 `json:"leader_store_id"`
	StartedUnixNS  int64  `json:"started_unix_ns"`
	FinishedUnixNS int64  `json:"finished_unix_ns"`
	ElapsedNS      int64  `json:"elapsed_ns"`
}

type upstream struct {
	conn   *grpc.ClientConn
	client tikvpb.TikvClient
	debug  debugpb.DebugClient
}

type gateway struct {
	upstreams map[string]upstream // Immutable after construction; exact allowlist.
}

func validateAddress(addr string, loopback bool) error {
	ap, err := netip.ParseAddrPort(addr)
	if err != nil || ap.Addr().Zone() != "" || ap.Addr().IsUnspecified() || ap.Addr().IsMulticast() {
		return fmt.Errorf("address %q must be a numeric unicast IP:port", addr)
	}
	if loopback && !ap.Addr().IsLoopback() {
		return fmt.Errorf("listen address %q must be loopback", addr)
	}
	if ap.Port() == 0 && !loopback {
		return fmt.Errorf("upstream address %q must have a nonzero port", addr)
	}
	return nil
}

func newGateway(addrs []string) (*gateway, error) {
	if len(addrs) == 0 {
		return nil, errors.New("at least one --allow-addr is required")
	}
	for _, addr := range addrs {
		if err := validateAddress(addr, false); err != nil {
			return nil, err
		}
	}
	g := &gateway{upstreams: make(map[string]upstream, len(addrs))}
	for _, addr := range addrs {
		if _, exists := g.upstreams[addr]; exists {
			continue
		}
		conn, err := grpc.NewClient("passthrough:///"+addr,
			grpc.WithTransportCredentials(insecure.NewCredentials()),
			grpc.WithNoProxy(),
			grpc.WithDisableServiceConfig(),
			grpc.WithDisableRetry(),
			grpc.WithPerRPCCredentials(singleAttempt{}),
			grpc.WithDefaultCallOptions(grpc.WaitForReady(false)),
			grpc.WithIdleTimeout(0),
		)
		if err != nil {
			g.Close()
			return nil, fmt.Errorf("create connection for %s: %w", addr, err)
		}
		g.upstreams[addr] = upstream{conn: conn, client: tikvpb.NewTikvClient(conn), debug: debugpb.NewDebugClient(conn)}
		conn.Connect() // Warm once, retain the channel; never dial per HTTP request.
	}
	return g, nil
}

func (g *gateway) Close() {
	for _, u := range g.upstreams {
		_ = u.conn.Close()
	}
}

// WithDisableRetry does NOT disable transparent retries. The per-RPC metadata
// hook runs before each transport stream's headers are sent, including transparent
// retries. Supply no credentials, but fail closed before a second wire attempt.
// Each HTTP request gets its own guard, so later explicit probes are unaffected.
type singleAttempt struct{}
type attemptKey struct{}

func (singleAttempt) GetRequestMetadata(ctx context.Context, _ ...string) (map[string]string, error) {
	used, ok := ctx.Value(attemptKey{}).(*atomic.Bool)
	if !ok || !used.CompareAndSwap(false, true) {
		return nil, status.Error(codes.Unavailable, "additional gRPC wire attempt disabled")
	}
	return nil, nil
}

func (singleAttempt) RequireTransportSecurity() bool { return false }

func (g *gateway) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	switch r.URL.Path {
	case "/health":
		if r.Method != http.MethodGet {
			w.Header().Set("Allow", http.MethodGet)
			respond(w, http.StatusMethodNotAllowed, writeResult{ErrorKind: "invalid_request", Error: "use GET"})
			return
		}
		// Liveness only; no PD lookup or RPC on the health path.
		respond(w, http.StatusOK, writeResult{OK: true})
	case "/write":
		g.write(w, r)
	case "/inspect":
		g.inspect(w, r)
	default:
		respond(w, http.StatusNotFound, writeResult{ErrorKind: "invalid_request", Error: "unknown endpoint"})
	}
}

func (g *gateway) write(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", http.MethodPost)
		respond(w, http.StatusMethodNotAllowed, writeResult{ErrorKind: "invalid_request", Error: "use POST"})
		return
	}
	mediaType, _, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil || mediaType != "application/json" {
		respond(w, http.StatusUnsupportedMediaType, writeResult{ErrorKind: "invalid_request", Error: "Content-Type must be application/json"})
		return
	}
	r.Body = http.MaxBytesReader(w, r.Body, maxBodyBytes)
	defer r.Body.Close()
	dec := json.NewDecoder(r.Body)
	dec.DisallowUnknownFields()
	var req writeRequest
	if err := dec.Decode(&req); err != nil {
		rejectJSON(w, err)
		return
	}
	if err := dec.Decode(new(any)); err != io.EOF {
		if err == nil {
			err = errors.New("expected exactly one JSON object")
		}
		rejectJSON(w, err)
		return
	}
	u, allowed := g.upstreams[req.Addr]
	if !allowed {
		respond(w, http.StatusForbidden, writeResult{ErrorKind: "forbidden_addr", Error: "addr is not exactly allowlisted"})
		return
	}
	if req.RegionID == 0 || req.ConfVer == 0 || req.Version == 0 || req.PeerID == 0 || req.StoreID == 0 {
		respond(w, http.StatusBadRequest, writeResult{ErrorKind: "invalid_request", Error: "region_id, conf_ver, version, peer_id and store_id must be positive uint64 integers"})
		return
	}
	if req.TimeoutMS < 1 || req.TimeoutMS > maxTimeoutMS {
		respond(w, http.StatusBadRequest, writeResult{ErrorKind: "invalid_request", Error: "timeout_ms must be an integer in [1, 15000]"})
		return
	}
	if len(req.Key) == 0 || len(req.Key) > maxKeyBytes || req.Value == nil || len(*req.Value) > maxValueBytes {
		respond(w, http.StatusBadRequest, writeResult{ErrorKind: "invalid_request", Error: "key must be 1–4096 bytes and value must be a JSON string of 0–65536 bytes"})
		return
	}

	raw := &kvrpcpb.RawPutRequest{
		Context: &kvrpcpb.Context{
			RegionId:               req.RegionID,
			RegionEpoch:            &metapb.RegionEpoch{ConfVer: req.ConfVer, Version: req.Version},
			Peer:                   &metapb.Peer{Id: req.PeerID, StoreId: req.StoreID},
			MaxExecutionDurationMs: uint64(req.TimeoutMS),
		},
		Cf: "default", Key: []byte(req.Key), Value: []byte(*req.Value),
	}
	ctx, cancel := context.WithTimeout(r.Context(), time.Duration(req.TimeoutMS)*time.Millisecond)
	defer cancel()
	ctx = context.WithValue(ctx, attemptKey{}, new(atomic.Bool))
	start := time.Now()
	reply, err := u.client.RawPut(ctx, raw) // Exactly one invocation, no rerouting.
	finish := time.Now()
	result := writeResult{StartedUnixNS: start.UnixNano(), FinishedUnixNS: finish.UnixNano(), ElapsedNS: finish.Sub(start).Nanoseconds()}
	switch {
	case err != nil:
		result.ErrorKind, result.Error = "transport", err.Error()
		if status.Code(err) == codes.DeadlineExceeded || errors.Is(ctx.Err(), context.DeadlineExceeded) {
			result.ErrorKind = "deadline"
		}
	case reply.GetRegionError() != nil:
		regionErr := reply.GetRegionError()
		result.ErrorKind, result.Error = "region", regionErr.String()
		if result.Error == "" {
			result.Error = "TiKV region error"
		}
		if nl := regionErr.GetNotLeader(); nl != nil {
			result.ErrorKind, result.NotLeader = "not_leader", true
			result.LeaderPeerID, result.LeaderStoreID = nl.GetLeader().GetId(), nl.GetLeader().GetStoreId()
		}
	case reply.GetError() != "":
		result.ErrorKind, result.Error = "kv", reply.GetError()
	default:
		result.OK = true
	}
	respond(w, http.StatusOK, result)
}

func rejectJSON(w http.ResponseWriter, err error) {
	code := http.StatusBadRequest
	var tooLarge *http.MaxBytesError
	if errors.As(err, &tooLarge) {
		code = http.StatusRequestEntityTooLarge
	}
	respond(w, code, writeResult{ErrorKind: "invalid_request", Error: "invalid JSON: " + err.Error()})
}

func respond(w http.ResponseWriter, code int, result writeResult) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(result)
}
