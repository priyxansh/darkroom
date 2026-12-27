package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"darkroom/artifacts"
	"darkroom/embedder"
	"darkroom/internal/store"
)

func search(args []string) error {
	fs := flag.NewFlagSet("search", flag.ContinueOnError)
	db := fs.String("db", "./darkroom.db", "path to the SQLite database")
	models := fs.String("models", artifacts.Directory, "directory containing ONNX models")
	limit := fs.Int("limit", 10, "maximum results")
	asJSON := fs.Bool("json", false, "print a JSON array")
	// flag stops at the first positional argument.
	if len(args) > 0 && !strings.HasPrefix(args[0], "-") {
		args = append(args[1:], args[0])
	}
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 1 || strings.TrimSpace(fs.Arg(0)) == "" || *limit < 1 {
		return fmt.Errorf("usage: darkroom search \"query\" [--limit N] [--json]")
	}
	if _, err := os.Stat(*db); err != nil {
		return err
	}
	s, err := store.Open(*db)
	if err != nil {
		return err
	}
	defer s.Close()
	ctx, stop := signalContext()
	defer stop()
	// Each CLI query loads its own text model.
	c := embedder.New(*models, embedder.Text)
	defer c.Close()
	if err := c.Ready(ctx); err != nil {
		return err
	}
	v, err := c.Embed(ctx, embedder.Text, fs.Arg(0))
	if err != nil {
		return err
	}
	return searchAndPrint(ctx, s, v, *limit, *asJSON, os.Stdout, os.Stderr)
}

func searchAndPrint(ctx context.Context, s *store.Store, v []int8, limit int, asJSON bool, out, stderr io.Writer) error {
	matches, err := s.Search(ctx, v, limit)
	if err != nil {
		return err
	}
	if len(matches) == 0 {
		count, err := s.VectorCount(ctx)
		if err != nil {
			return err
		}
		if count == 0 {
			fmt.Fprintln(stderr, "No indexed photos. Run darkroom work to create embeddings.")
		}
	}
	return printMatches(out, matches, asJSON)
}

func printMatches(out io.Writer, matches []store.Match, asJSON bool) error {
	if asJSON {
		return json.NewEncoder(out).Encode(matches)
	}
	for _, m := range matches {
		if _, err := fmt.Fprintf(out, "%d\t%.6f\t%s\n", m.Rank, m.Distance, m.Path); err != nil {
			return err
		}
	}
	return nil
}
