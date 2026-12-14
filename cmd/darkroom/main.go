package main

import (
	"flag"
	"fmt"
	"os"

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
		return fmt.Errorf("usage: darkroom init [--db PATH]")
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
	default:
		return fmt.Errorf("unknown subcommand %q (usage: darkroom init [--db PATH])", args[0])
	}
}
