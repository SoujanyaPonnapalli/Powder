package main

import (
	"bufio"
	"encoding/json"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"testing"
	"time"
)

func TestBinsAreLogarithmicWithExplicitUnderAndOverflow(t *testing.T) {
	if binOf(-5) != 0 || binOf(999) != 0 || binOf(1000) != 1 {
		t.Fatalf("underflow edges: %d %d %d", binOf(-5), binOf(999), binOf(1000))
	}
	if got := binOf(int64(1e12) * 10); got != numBins-1 {
		t.Fatalf("overflow bin %d", got)
	}
	for _, ns := range []int64{1500, 13_000_000, 5_000_000, 250_000_000} {
		b := binOf(ns)
		lo, hi := BinLowerNs(b), BinLowerNs(b+1)
		if float64(ns) < lo*(1-1e-9) || float64(ns) >= hi*(1+1e-9) {
			t.Fatalf("%d ns in bin %d [%g, %g)", ns, b, lo, hi)
		}
		if math.Abs(hi/lo-math.Pow(10, 1.0/binsPerDecade)) > 1e-9 {
			t.Fatalf("bin width ratio %g", hi/lo)
		}
	}
}

func TestHistogramStats(t *testing.T) {
	var h hist
	for _, v := range []int64{5, 2_000_000, 1_000_000, -3} {
		h.add(v)
	}
	if h.N != 4 || h.Negative != 1 || h.Min != -3 || h.Max != 2_000_000 || h.SumNs != 3_000_002 {
		t.Fatalf("%+v", h)
	}
}

func TestUDPFrameRoundTrip(t *testing.T) {
	m := udpMsg{Kind: 2, Seq: 1 << 40, SendMono: 7, SendWall: -9, PeerRxWall: 11, PeerTxWall: 13}
	b := make([]byte, udpFrame)
	encodeUDP(b, m)
	got, ok := decodeUDP(b)
	if !ok || got != m {
		t.Fatalf("%+v %v", got, ok)
	}
	b[0] ^= 1
	if _, ok := decodeUDP(b); ok {
		t.Fatal("bad magic accepted")
	}
	if _, ok := decodeUDP(b[:10]); ok {
		t.Fatal("short frame accepted")
	}
}

// Two real processes on loopback, pinging each other for a few seconds.
func TestLoopbackPairProducesAllStreams(t *testing.T) {
	if testing.Short() {
		t.Skip("integration")
	}
	bin := filepath.Join(t.TempDir(), "pingpair")
	if out, err := exec.Command("go", "build", "-o", bin, ".").CombinedOutput(); err != nil {
		t.Fatalf("build: %v\n%s", err, out)
	}
	dir := t.TempDir()
	run := func(name string, udp, tcp, pudp, ptcp int) *exec.Cmd {
		c := exec.Command(bin, "run", "--name", name, "--peer", "127.0.0.1", "--out", filepath.Join(dir, name),
			"--duration", "4s", "--udp-port", strconv.Itoa(udp), "--tcp-port", strconv.Itoa(tcp),
			"--peer-udp-port", strconv.Itoa(pudp), "--peer-tcp-port", strconv.Itoa(ptcp), "--probe-delay", "200ms")
		c.Stderr = os.Stderr
		if err := c.Start(); err != nil {
			t.Fatal(err)
		}
		return c
	}
	a := run("a", 29100, 29101, 29200, 29201)
	b := run("b", 29200, 29201, 29100, 29101)
	for _, c := range []*exec.Cmd{a, b} {
		done := make(chan error, 1)
		go func() { done <- c.Wait() }()
		select {
		case err := <-done:
			if err != nil {
				t.Fatalf("process failed: %v", err)
			}
		case <-time.After(20 * time.Second):
			c.Process.Kill()
			t.Fatal("process did not stop at its duration")
		}
	}
	for _, name := range []string{"a", "b"} {
		totals := map[string]uint64{}
		counters := map[string]uint64{}
		f, err := os.Open(filepath.Join(dir, name, "summary.jsonl"))
		if err != nil {
			t.Fatal(err)
		}
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 1<<20), 1<<24)
		for sc.Scan() {
			var line struct {
				Streams  map[string]histJSON `json:"streams"`
				Counters map[string]uint64   `json:"counters"`
			}
			if err := json.Unmarshal(sc.Bytes(), &line); err != nil {
				t.Fatal(err)
			}
			for k, h := range line.Streams {
				totals[k] += h.N
			}
			for k, v := range line.Counters {
				counters[k] += v
			}
		}
		f.Close()
		for _, s := range []string{"udp_rtt", "udp_fwd_oneway", "udp_rev_oneway", "udp_in_gap", "tcp_in_gap",
			"tcp_in_oneway", "udp_send_lateness", "tcp_send_lateness"} {
			if totals[s] < 2000 { // ~4,000 expected at 1 kHz for 4 s, minus startup
				t.Errorf("%s: stream %s has only %d samples", name, s, totals[s])
			}
		}
		if counters["udp_sent"] < 3000 || counters["tcp_connects"] < 1 || counters["udp_lost"] > 0 {
			t.Errorf("%s: counters %v", name, counters)
		}
		if _, err := os.Stat(filepath.Join(dir, name, "meta.json")); err != nil {
			t.Error(err)
		}
	}
}
