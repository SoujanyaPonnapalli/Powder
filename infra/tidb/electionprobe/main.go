// electionprobe is a loopback HTTP gateway to direct, single-attempt TiKV RawPut.
// It has no PD client, Region cache, leader following, or application backoff.
package main

import (
	"context"
	"errors"
	"flag"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"
)

type addressFlags []string

func (a *addressFlags) String() string { return strings.Join(*a, ",") }
func (a *addressFlags) Set(value string) error {
	for _, addr := range strings.Split(value, ",") {
		addr = strings.TrimSpace(addr)
		if err := validateAddress(addr, false); err != nil {
			return err
		}
		*a = append(*a, addr)
	}
	return nil
}

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	if err := run(ctx, os.Args[1:]); err != nil && !errors.Is(err, flag.ErrHelp) {
		log.Print(err)
		os.Exit(1)
	}
}

func run(ctx context.Context, args []string) error {
	if len(args) == 0 || args[0] != "serve" {
		return errors.New("usage: electionprobe serve --listen 127.0.0.1:8771 --allow-addr IP:20160 [--allow-addr IP:20160,...]")
	}
	fs := flag.NewFlagSet("electionprobe serve", flag.ContinueOnError)
	listen := fs.String("listen", "127.0.0.1:8771", "numeric loopback IP:port for HTTP")
	var addrs addressFlags
	fs.Var(&addrs, "allow-addr", "exact numeric TiKV IP:port; repeat or comma-separate (required)")
	if err := fs.Parse(args[1:]); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return errors.New("unexpected positional arguments")
	}
	if err := validateAddress(*listen, true); err != nil {
		return err
	}
	g, err := newGateway(addrs)
	if err != nil {
		return err
	}
	defer g.Close()
	ln, err := net.Listen("tcp", *listen)
	if err != nil {
		return err
	}
	defer ln.Close()
	server := &http.Server{
		Handler:           g,
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       5 * time.Second,
		WriteTimeout:      (maxTimeoutMS + 5000) * time.Millisecond,
		IdleTimeout:       time.Minute,
		MaxHeaderBytes:    16 << 10,
	}
	defer server.Close()
	done := make(chan error, 1)
	go func() { done <- server.Serve(ln) }()
	log.Printf("electionprobe listening on %s (%d allowlisted upstreams)", ln.Addr(), len(g.upstreams))
	select {
	case err := <-done:
		return err
	case <-ctx.Done():
		shutdownCtx, cancel := context.WithTimeout(context.Background(), (maxTimeoutMS+5000)*time.Millisecond)
		defer cancel()
		return server.Shutdown(shutdownCtx)
	}
}
