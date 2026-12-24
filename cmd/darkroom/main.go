package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"os"
	"os/signal"
	"syscall"
	"time"

	"darkroom/artifacts"
	"darkroom/embedder"
	"darkroom/internal/scan"
	"darkroom/internal/status"
	"darkroom/internal/store"
	"darkroom/internal/worker"
)

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "darkroom:", err)
		os.Exit(1)
	}
}

// signalContext cancels on the first SIGINT or SIGTERM and returns the function
// that uninstalls the handler. The handler is uninstalled as soon as the first
// signal arrives, so a second Ctrl-C takes the default action and terminates the
// process instead of being swallowed by a context that is already cancelled.
func signalContext() (context.Context, context.CancelFunc) {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	go func() {
		<-ctx.Done()
		stop()
	}()
	return ctx, stop
}

func run(args []string) error {
	if len(args) == 0 {
		return fmt.Errorf("usage: darkroom init|scan|work|search|status [flags]")
	}

	switch args[0] {
	case "init":
		fs := flag.NewFlagSet("init", flag.ContinueOnError)
		dbPath := fs.String("db", "./darkroom.db", "path to the SQLite database")
		if err := fs.Parse(args[1:]); err != nil {
			return err
		}
		if fs.NArg() > 0 {
			return fmt.Errorf("init: unexpected arguments: %v", fs.Args())
		}

		s, err := store.Open(*dbPath)
		if err != nil {
			return err
		}
		if err := s.Close(); err != nil {
			return fmt.Errorf("init: close database: %w", err)
		}

		fmt.Printf("initialised %s (schema v%d)\n", *dbPath, store.SchemaVersion)
		return nil
	case "scan":
		fs := flag.NewFlagSet("scan", flag.ContinueOnError)
		dbPath := fs.String("db", "./darkroom.db", "path to the SQLite database")
		root := fs.String("root", "", "directory to scan recursively")
		if err := fs.Parse(args[1:]); err != nil {
			return err
		}
		if fs.NArg() > 0 {
			return fmt.Errorf("scan: unexpected arguments: %v", fs.Args())
		}
		if *root == "" {
			return fmt.Errorf("scan: --root is required")
		}

		s, err := store.Open(*dbPath)
		if err != nil {
			return err
		}
		defer s.Close()

		ctx, stop := signalContext()
		defer stop()

		sum, err := scan.New(s, slog.New(slog.NewTextHandler(os.Stderr, nil))).Run(ctx, *root)
		if err != nil {
			return err
		}
		fmt.Printf("files seen %d, new %d, changed %d, skipped %d, removed %d, jobs enqueued %d\n",
			sum.Seen, sum.New, sum.Changed, sum.Skipped, sum.Removed, sum.Enqueued)
		return nil
	case "work":
		fs := flag.NewFlagSet("work", flag.ContinueOnError)
		dbPath := fs.String("db", "./darkroom.db", "path to the SQLite database")
		models := fs.String("models", artifacts.Directory, "directory containing ONNX models")
		poll := fs.Duration("poll", worker.DefaultPoll, "wait between empty polls")
		leaseSeconds := fs.Int("lease", int(worker.DefaultLease/time.Second), "lease duration in seconds")
		graceSeconds := fs.Int("grace", int(worker.DefaultGrace/time.Second), "longest a single job may run, and the shutdown grace period, in seconds")
		if err := fs.Parse(args[1:]); err != nil {
			return err
		}
		if fs.NArg() > 0 {
			return fmt.Errorf("work: unexpected arguments: %v", fs.Args())
		}
		if *poll <= 0 {
			return fmt.Errorf("work: --poll must be positive")
		}
		if *leaseSeconds <= 0 {
			return fmt.Errorf("work: --lease must be positive")
		}
		if *graceSeconds <= 0 {
			return fmt.Errorf("work: --grace must be positive")
		}

		s, err := store.Open(*dbPath)
		if err != nil {
			return err
		}
		defer s.Close()

		ctx, stop := signalContext()
		defer stop()

		client := embedder.New(*models, embedder.Image)
		defer client.Close()
		w := worker.New(s, "", worker.Options{
			Embedder: client,
			Poll:     *poll,
			Lease:    time.Duration(*leaseSeconds) * time.Second,
			Grace:    time.Duration(*graceSeconds) * time.Second,
			Logger:   slog.New(slog.NewTextHandler(os.Stderr, nil)),
		})
		sum, err := w.Run(ctx)
		if err != nil {
			return err
		}
		fmt.Printf("jobs done %d, failed %d, dead %d, dropped %d, write failed (job still live) %d\n",
			sum.Done, sum.Failed, sum.Dead, sum.Dropped, sum.WriteFailed)
		return nil
	case "search":
		return search(args[1:])
	case "status":
		fs := flag.NewFlagSet("status", flag.ContinueOnError)
		dbPath := fs.String("db", "./darkroom.db", "path to the SQLite database")
		if err := fs.Parse(args[1:]); err != nil {
			return err
		}
		if fs.NArg() > 0 {
			return fmt.Errorf("status: unexpected arguments: %v", fs.Args())
		}

		if _, err := os.Stat(*dbPath); err != nil {
			if errors.Is(err, os.ErrNotExist) {
				return fmt.Errorf("status: database %s does not exist", *dbPath)
			}
			return fmt.Errorf("status: %w", err)
		}

		s, err := store.Open(*dbPath)
		if err != nil {
			return err
		}
		defer s.Close()

		return status.Print(context.Background(), s)
	default:
		return fmt.Errorf("unknown subcommand %q (usage: darkroom init|scan|work|search|status [flags])", args[0])
	}
}
