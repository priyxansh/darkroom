package main

import (
	"context"
	"flag"
	"fmt"
	"log/slog"
	"os"
	"os/signal"
	"syscall"

	"darkroom/internal/scan"
	"darkroom/internal/store"
)

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "darkroom:", err)
		os.Exit(1)
	}
}

func run(args []string) error {
	if len(args) == 0 {
		return fmt.Errorf("usage: darkroom init|scan [flags]")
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

		ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
		defer stop()

		sum, err := scan.New(s, slog.New(slog.NewTextHandler(os.Stderr, nil))).Run(ctx, *root)
		if err != nil {
			return err
		}
		fmt.Printf("files seen %d, new %d, changed %d, skipped %d, jobs enqueued %d\n",
			sum.Seen, sum.New, sum.Changed, sum.Skipped, sum.Enqueued)
		return nil
	default:
		return fmt.Errorf("unknown subcommand %q (usage: darkroom init|scan [flags])", args[0])
	}
}
