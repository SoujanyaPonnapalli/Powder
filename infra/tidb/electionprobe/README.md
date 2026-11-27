# Direct RawKV diagnostic probe

This is measurement tooling for `docs/plans/figs-04-tikv-election-calibration.md`, **not a completed election
benchmark**. It does not launch AWS resources or infer leadership from PD. Internal Raft transition timing
still requires the capture-at-source instrumentation described in the plan.

Build with the project's pinned Go 1.25 toolchain; `CGO_ENABLED=0` makes the binary portable to the Ubuntu 24.04
benchmark hosts. Example (addresses/IDs here are illustrative, not measurements):

```sh
CGO_ENABLED=0 go build -trimpath -o /tmp/electionprobe .
/tmp/electionprobe serve --listen 127.0.0.1:8771 \
  --allow-addr 10.0.0.10:20160 --allow-addr 10.1.0.10:20160
```

`GET /health` checks only the gateway. `POST /write` accepts:

```json
{"addr":"10.0.0.10:20160","region_id":1,"conf_ver":1,"version":1,"peer_id":1,"store_id":1,"key":"probe","value":"trial-1","timeout_ms":200}
```

Use the actual current Region/epoch/peer metadata. Key/value are UTF-8 strings, not base64. An empty value is
allowed but must be present. The gateway reuses allowlisted gRPC channels and never reroutes to a leader,
queries PD, retries at the application layer, or permits a second gRPC wire attempt. It returns explicit
success/error classification, not-leader hints, invocation wall timestamps and a monotonic elapsed duration.
HTTP 200 means an attempt completed: callers **must inspect `ok`**. A deadline/transport error does not prove
the write was never committed.

`POST /inspect` accepts `{ "addr": "10.0.0.10:20160", "region_id": 1, "timeout_ms": 500 }` and uses the
read-only TiKV Debug `RegionInfo` RPC. It reports term, last/applied/commit indices and peer state. The controller
pauses writes, commits a fence and checks every voter's applied index before another trial; a connected socket
or stale PD map is not sufficient proof of catch-up. This endpoint does not report the leader-election time.

An acknowledged write is a useful **write-recovery diagnostic**, not an exact internal election timestamp.
Client/transport latency, timeout policy and probe cadence must be reported separately. The listener is
loopback-only and upstream addresses must be explicitly allowlisted; do not expose it as an unauthenticated
public service. No request content or credentials are logged by the gateway.

Tests use localhost fake TiKV gRPC services, including an HTTP/2 peer refusing a stream to detect transparent
retries. Run `go test ./...`, `go test -race ./...`, and `go vet ./...`; none creates cloud resources. A local
stock PD/TiKV prototype also verified one successful direct RawPut after all three voters had caught up.
