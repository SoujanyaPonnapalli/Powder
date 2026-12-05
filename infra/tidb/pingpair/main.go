// pingpair measures delay, jitter, loss and send-scheduling stalls between two hosts, in both directions.
//
//	pingpair run --name a --peer 10.1.0.5 --out /data/pingpair --duration 24h
//
// Each instance runs: a UDP echo server (records gaps between the peer's incoming probes), a 1 kHz UDP prober
// (round trip and per-direction delay), a TCP heartbeat receiver (in-order delivery gaps) and a 1 kHz TCP heartbeat
// sender. Every stream is summarized each minute as a log-binned histogram; rare large values are also logged as
// individual events. See docs/plans/pingpair-va-oh-24h.md.
package main

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"net"
	"net/netip"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"sync"
	"syscall"
	"time"
)

const (
	magic         = 0x31305050 // "PP01"
	udpFrame      = 48
	tcpFrame      = 32
	binsPerDecade = 200 // 1.16% per bin: ~0.13 ms at the 11.5 ms Virginia-Ohio round trip
	decades       = 9   // 1 us .. 1000 s
	numBins       = binsPerDecade*decades + 2
	lossRing      = 4096 // probes outstanding before declared lost (4.1 s at 1 kHz)
	spinWindow    = 300 * time.Microsecond
)

// ---------------------------------------------------------------------------------------------- histograms

// binOf maps a duration in ns to a log bin: 0 = below 1 us (or negative), last = above 1000 s.
func binOf(ns int64) int {
	if ns < 1000 {
		return 0
	}
	b := int(math.Floor(math.Log10(float64(ns)/1000)*binsPerDecade)) + 1
	if b >= numBins-1 {
		return numBins - 1
	}
	return b
}

// BinLowerNs is the lower edge of bin b (b >= 1).
func BinLowerNs(b int) float64 { return 1000 * math.Pow(10, float64(b-1)/binsPerDecade) }

type hist struct {
	Counts    [numBins]uint64
	N         uint64
	Negative  uint64
	Min, Max  int64
	SumNs     float64
	SumSqNs   float64
	hasSample bool
}

func (h *hist) add(ns int64) {
	h.Counts[binOf(ns)]++
	h.N++
	if ns < 0 {
		h.Negative++
	}
	if !h.hasSample || ns < h.Min {
		h.Min = ns
	}
	if !h.hasSample || ns > h.Max {
		h.Max = ns
	}
	h.hasSample = true
	f := float64(ns)
	h.SumNs += f
	h.SumSqNs += f * f
}

type histJSON struct {
	N        uint64            `json:"n"`
	Negative uint64            `json:"negative,omitempty"`
	MinNs    int64             `json:"min_ns"`
	MaxNs    int64             `json:"max_ns"`
	SumNs    float64           `json:"sum_ns"`
	SumSqNs  float64           `json:"sumsq_ns"`
	Bins     map[string]uint64 `json:"bins"`
}

func (h *hist) json() histJSON {
	bins := map[string]uint64{}
	for i, c := range h.Counts {
		if c > 0 {
			bins[fmt.Sprint(i)] = c
		}
	}
	return histJSON{h.N, h.Negative, h.Min, h.Max, h.SumNs, h.SumSqNs, bins}
}

// ---------------------------------------------------------------------------------------------- recorder

// Recorder owns all per-minute state; methods are safe for concurrent use.
type Recorder struct {
	mu       sync.Mutex
	host     string
	hists    map[string]*hist
	counters map[string]uint64
	events   *bufio.Writer
	evFile   *os.File
	evCount  map[string]uint64
	evCap    uint64
	summary  *os.File
	minute   int64
}

func NewRecorder(dir, host string, evCap uint64) (*Recorder, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	s, err := os.OpenFile(filepath.Join(dir, "summary.jsonl"), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		return nil, err
	}
	e, err := os.OpenFile(filepath.Join(dir, "events.jsonl"), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		return nil, err
	}
	return &Recorder{host: host, hists: map[string]*hist{}, counters: map[string]uint64{}, events: bufio.NewWriter(e),
		evFile: e, evCount: map[string]uint64{}, evCap: evCap, summary: s, minute: time.Now().Unix() / 60}, nil
}

func (r *Recorder) Add(stream string, ns int64) {
	r.mu.Lock()
	h := r.hists[stream]
	if h == nil {
		h = &hist{}
		r.hists[stream] = h
	}
	h.add(ns)
	r.mu.Unlock()
}

func (r *Recorder) Count(name string, n uint64) {
	r.mu.Lock()
	r.counters[name] += n
	r.mu.Unlock()
}

// Event logs one rare occurrence; beyond the per-stream cap only the counter grows.
func (r *Recorder) Event(stream string, fields map[string]any) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.counters["events_"+stream]++
	if r.evCount[stream] >= r.evCap {
		r.counters["events_dropped_"+stream]++
		return
	}
	r.evCount[stream]++
	fields["stream"], fields["host"], fields["wall_ns"] = stream, r.host, time.Now().UnixNano()
	b, _ := json.Marshal(fields)
	r.events.Write(append(b, '\n'))
}

// Flush writes the minute summary (and buffered events) and starts a new minute.
func (r *Recorder) Flush() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := map[string]any{"host": r.host, "minute": r.minute, "written_ns": time.Now().UnixNano(),
		"counters": r.counters}
	streams := map[string]histJSON{}
	for k, h := range r.hists {
		streams[k] = h.json()
	}
	out["streams"] = streams
	b, err := json.Marshal(out)
	if err != nil {
		return err
	}
	if _, err := r.summary.Write(append(b, '\n')); err != nil {
		return err
	}
	if err := r.events.Flush(); err != nil {
		return err
	}
	r.hists, r.counters = map[string]*hist{}, map[string]uint64{}
	r.minute = time.Now().Unix() / 60
	return nil
}

func (r *Recorder) Close() error {
	err := r.Flush()
	r.summary.Close()
	r.evFile.Close()
	return err
}

// ---------------------------------------------------------------------------------------------- frames

type udpMsg struct {
	Kind                   byte // 1 probe, 2 echo
	Seq                    uint64
	SendMono, SendWall     int64
	PeerRxWall, PeerTxWall int64
}

func encodeUDP(b []byte, m udpMsg) {
	binary.LittleEndian.PutUint32(b[0:], magic)
	b[4] = m.Kind
	binary.LittleEndian.PutUint64(b[8:], m.Seq)
	binary.LittleEndian.PutUint64(b[16:], uint64(m.SendMono))
	binary.LittleEndian.PutUint64(b[24:], uint64(m.SendWall))
	binary.LittleEndian.PutUint64(b[32:], uint64(m.PeerRxWall))
	binary.LittleEndian.PutUint64(b[40:], uint64(m.PeerTxWall))
}

func decodeUDP(b []byte) (udpMsg, bool) {
	if len(b) < udpFrame || binary.LittleEndian.Uint32(b[0:]) != magic {
		return udpMsg{}, false
	}
	return udpMsg{b[4], binary.LittleEndian.Uint64(b[8:]), int64(binary.LittleEndian.Uint64(b[16:])),
		int64(binary.LittleEndian.Uint64(b[24:])), int64(binary.LittleEndian.Uint64(b[32:])),
		int64(binary.LittleEndian.Uint64(b[40:]))}, true
}

func encodeTCP(b []byte, seq uint64, wall int64) {
	binary.LittleEndian.PutUint32(b[0:], magic)
	binary.LittleEndian.PutUint64(b[8:], seq)
	binary.LittleEndian.PutUint64(b[16:], uint64(wall))
}

// ---------------------------------------------------------------------------------------------- clock

var start = time.Now()

func mono() int64 { return int64(time.Since(start)) } // monotonic ns since process start

// schedule calls send once per interval on a fixed grid; a late wake-up skips missed slots (no catch-up burst,
// like a Raft tick) and records how late it fired. It returns on stop or when send returns false.
func schedule(stop <-chan struct{}, interval time.Duration, rec *Recorder, name string, send func() bool) {
	next := mono()
	for {
		next += int64(interval)
		// Go timers wake coarsely (~0.5 ms late); sleep until shortly before the slot, then spin, so that
		// lateness measures the host, not the runtime's timer granularity.
		if d := next - mono() - int64(spinWindow); d > 0 {
			select {
			case <-stop:
				return
			case <-time.After(time.Duration(d)):
			}
		}
		for mono() < next {
			runtime.Gosched()
		}
		late := mono() - next
		rec.Add(name+"_send_lateness", late)
		if late >= int64(2*time.Millisecond) {
			rec.Event(name+"_send_lateness", map[string]any{"late_ns": late})
		}
		if skip := late / int64(interval); skip > 0 {
			rec.Count(name+"_skipped_slots", uint64(skip))
			next += skip * int64(interval)
		}
		if !send() {
			return
		}
		select {
		case <-stop:
			return
		default:
		}
	}
}

// ---------------------------------------------------------------------------------------------- UDP

type prober struct {
	mu       sync.Mutex
	sentMono [lossRing]int64
	sentSeq  [lossRing]uint64
	answered [lossRing]bool
	maxSeen  uint64
}

func runUDP(stop <-chan struct{}, wg *sync.WaitGroup, rec *Recorder, port int, peer netip.AddrPort,
	interval, probeDelay time.Duration, rttEvent int64, gapEvent int64) error {
	conn, err := net.ListenUDP("udp", &net.UDPAddr{Port: port})
	if err != nil {
		return err
	}
	p := &prober{}
	var lastIn int64
	var lastInSeq uint64
	wg.Add(2)
	go func() { // receiver: echoes probes, consumes echo replies
		defer wg.Done()
		buf, out := make([]byte, 2048), make([]byte, udpFrame)
		for {
			n, from, err := conn.ReadFromUDPAddrPort(buf)
			now, wall := mono(), time.Now().UnixNano()
			if err != nil {
				if errors.Is(err, net.ErrClosed) {
					return
				}
				rec.Count("udp_read_errors", 1)
				continue
			}
			m, ok := decodeUDP(buf[:n])
			if !ok {
				rec.Count("udp_bad_frames", 1)
				continue
			}
			switch m.Kind {
			case 1: // peer probe: record arrival gap, echo immediately
				if lastIn != 0 {
					gap := now - lastIn
					rec.Add("udp_in_gap", gap)
					if gap >= gapEvent {
						rec.Event("udp_in_gap", map[string]any{"gap_ns": gap, "seq": m.Seq, "prev_seq": lastInSeq})
					}
				}
				if m.Seq < lastInSeq {
					rec.Count("udp_in_reordered", 1)
				}
				lastIn, lastInSeq = now, m.Seq
				m.Kind, m.PeerRxWall, m.PeerTxWall = 2, wall, time.Now().UnixNano()
				encodeUDP(out, m)
				if _, err := conn.WriteToUDPAddrPort(out, from); err != nil {
					rec.Count("udp_echo_write_errors", 1)
				}
			case 2: // reply to our probe
				i := m.Seq % lossRing
				p.mu.Lock()
				current := p.sentSeq[i] == m.Seq && !p.answered[i]
				if current {
					p.answered[i] = true
				}
				reordered := m.Seq < p.maxSeen
				if m.Seq > p.maxSeen {
					p.maxSeen = m.Seq
				}
				p.mu.Unlock()
				if !current {
					rec.Count("udp_late_or_duplicate_replies", 1)
					continue
				}
				if reordered {
					rec.Count("udp_reply_reordered", 1)
				}
				rtt := now - m.SendMono
				rec.Add("udp_rtt", rtt)
				rec.Add("udp_fwd_oneway", m.PeerRxWall-m.SendWall)
				rec.Add("udp_rev_oneway", wall-m.PeerTxWall)
				if rtt >= rttEvent {
					rec.Event("udp_rtt", map[string]any{"rtt_ns": rtt, "seq": m.Seq, "fwd_ns": m.PeerRxWall - m.SendWall,
						"rev_ns": wall - m.PeerTxWall})
				}
			}
		}
	}()
	go func() { // prober: wait so that both peers' echo servers are listening before the first probe
		defer wg.Done()
		select {
		case <-stop:
			conn.Close()
			return
		case <-time.After(probeDelay):
		}
		buf := make([]byte, udpFrame)
		var seq uint64
		schedule(stop, interval, rec, "udp", func() bool {
			seq++
			i := seq % lossRing
			p.mu.Lock()
			if p.sentSeq[i] != 0 && !p.answered[i] {
				rec.Count("udp_lost", 1)
				rec.Event("udp_lost", map[string]any{"seq": p.sentSeq[i]})
			}
			now := mono()
			p.sentSeq[i], p.sentMono[i], p.answered[i] = seq, now, false
			p.mu.Unlock()
			encodeUDP(buf, udpMsg{Kind: 1, Seq: seq, SendMono: now, SendWall: time.Now().UnixNano()})
			if _, err := conn.WriteToUDPAddrPort(buf, peer); err != nil {
				rec.Count("udp_probe_write_errors", 1)
				return true
			}
			rec.Count("udp_sent", 1)
			return true
		})
		conn.Close()
	}()
	return nil
}

// ---------------------------------------------------------------------------------------------- TCP

func runTCPServer(stop <-chan struct{}, wg *sync.WaitGroup, rec *Recorder, port int, gapEvent int64) error {
	ln, err := net.ListenTCP("tcp", &net.TCPAddr{Port: port})
	if err != nil {
		return err
	}
	wg.Add(1)
	go func() {
		defer wg.Done()
		go func() { <-stop; ln.Close() }()
		for {
			c, err := ln.AcceptTCP()
			if err != nil {
				return
			}
			rec.Count("tcp_accepts", 1)
			go func(c *net.TCPConn) {
				defer c.Close()
				go func() { <-stop; c.Close() }()
				buf := make([]byte, tcpFrame)
				var last int64
				var lastSeq uint64
				for {
					if _, err := io.ReadFull(c, buf); err != nil {
						rec.Count("tcp_receiver_disconnects", 1)
						return
					}
					now, wall := mono(), time.Now().UnixNano()
					if binary.LittleEndian.Uint32(buf) != magic {
						rec.Count("tcp_bad_frames", 1)
						return
					}
					seq := binary.LittleEndian.Uint64(buf[8:])
					rec.Add("tcp_in_oneway", wall-int64(binary.LittleEndian.Uint64(buf[16:])))
					if last != 0 {
						gap := now - last
						rec.Add("tcp_in_gap", gap)
						if gap >= gapEvent {
							rec.Event("tcp_in_gap", map[string]any{"gap_ns": gap, "seq": seq, "prev_seq": lastSeq})
						}
					}
					last, lastSeq = now, seq
				}
			}(c)
		}
	}()
	return nil
}

func runTCPClient(stop <-chan struct{}, wg *sync.WaitGroup, rec *Recorder, peer string, interval time.Duration) {
	wg.Add(1)
	go func() {
		defer wg.Done()
		buf := make([]byte, tcpFrame)
		var seq uint64
		for {
			select {
			case <-stop:
				return
			default:
			}
			c, err := net.DialTimeout("tcp", peer, 3*time.Second)
			if err != nil {
				rec.Count("tcp_dial_failures", 1)
				time.Sleep(time.Second)
				continue
			}
			tc := c.(*net.TCPConn)
			tc.SetNoDelay(true)
			rec.Count("tcp_connects", 1)
			failed := false
			schedule(stop, interval, rec, "tcp", func() bool {
				seq++
				encodeTCP(buf, seq, time.Now().UnixNano())
				if _, err := tc.Write(buf); err != nil {
					failed = true
					rec.Event("tcp_reconnect", map[string]any{"error": err.Error()})
					return false
				}
				return true
			})
			tc.Close()
			if !failed {
				return // stopped
			}
			time.Sleep(time.Second) // then reconnect
		}
	}()
}

// ---------------------------------------------------------------------------------------------- main

func main() {
	if len(os.Args) < 2 || os.Args[1] != "run" {
		fmt.Fprintln(os.Stderr, "usage: pingpair run --name NAME --peer IP [--out DIR] [--duration D]")
		os.Exit(2)
	}
	fs := flag.NewFlagSet("run", flag.ExitOnError)
	name := fs.String("name", "", "host label")
	peerIP := fs.String("peer", "", "peer IPv4 address")
	out := fs.String("out", "/data/pingpair", "output directory")
	duration := fs.Duration("duration", 24*time.Hour, "measurement duration")
	interval := fs.Duration("interval", time.Millisecond, "send interval per stream")
	udpPort := fs.Int("udp-port", 9100, "UDP port (local and peer)")
	tcpPort := fs.Int("tcp-port", 9101, "TCP port (local and peer)")
	peerUDP := fs.Int("peer-udp-port", 0, "peer UDP port (default: --udp-port)")
	peerTCP := fs.Int("peer-tcp-port", 0, "peer TCP port (default: --tcp-port)")
	evCap := fs.Uint64("event-cap", 2_000_000, "max individual events per stream")
	probeDelay := fs.Duration("probe-delay", 10*time.Second, "wait before the first UDP probe (peer startup)")
	fs.Parse(os.Args[2:])
	if *name == "" || *peerIP == "" || *interval <= 0 || *duration <= 0 {
		fmt.Fprintln(os.Stderr, "--name, --peer, a positive --interval and --duration are required")
		os.Exit(2)
	}
	if *peerUDP == 0 {
		*peerUDP = *udpPort
	}
	if *peerTCP == 0 {
		*peerTCP = *tcpPort
	}
	addr, err := netip.ParseAddr(*peerIP)
	if err != nil {
		fmt.Fprintln(os.Stderr, "bad --peer:", err)
		os.Exit(2)
	}
	debug.SetGCPercent(400) // few allocations per packet; keep collector pauses rare and short
	rec, err := NewRecorder(*out, *name, *evCap)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	meta, _ := json.Marshal(map[string]any{"host": *name, "peer": *peerIP, "interval_ns": interval.Nanoseconds(),
		"duration_ns": duration.Nanoseconds(), "udp_port": *udpPort, "tcp_port": *tcpPort, "started_ns": time.Now().UnixNano(),
		"bins_per_decade": binsPerDecade, "bin_0_below_ns": 1000, "rtt_event_ns": 25e6, "gap_event_ns": 5e6})
	os.WriteFile(filepath.Join(*out, "meta.json"), append(meta, '\n'), 0o644)

	stop := make(chan struct{})
	var wg sync.WaitGroup
	gapEvent, rttEvent := int64(5*time.Millisecond), int64(25*time.Millisecond)
	if err := runUDP(stop, &wg, rec, *udpPort, netip.AddrPortFrom(addr, uint16(*peerUDP)), *interval, *probeDelay,
		rttEvent, gapEvent); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	if err := runTCPServer(stop, &wg, rec, *tcpPort, gapEvent); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	runTCPClient(stop, &wg, rec, netip.AddrPortFrom(addr, uint16(*peerTCP)).String(), *interval)

	sig := make(chan os.Signal, 1)
	signal.Notify(sig, syscall.SIGTERM, syscall.SIGINT)
	deadline := time.After(*duration)
	tick := time.NewTicker(time.Until(time.Now().Truncate(time.Minute).Add(time.Minute)))
	first := true
	for running := true; running; {
		select {
		case <-tick.C:
			if first {
				tick.Reset(time.Minute)
				first = false
			}
			if err := rec.Flush(); err != nil {
				fmt.Fprintln(os.Stderr, "flush:", err)
			}
		case <-deadline:
			running = false
		case <-sig:
			running = false
		}
	}
	close(stop)
	done := make(chan struct{})
	go func() { wg.Wait(); close(done) }()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
	}
	if err := rec.Close(); err != nil {
		fmt.Fprintln(os.Stderr, "close:", err)
		os.Exit(1)
	}
}
