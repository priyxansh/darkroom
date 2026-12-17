package review

// Shared helpers for the review reproductions. This file is identical on every
// fix branch so the branches merge without touching each other's tests.

import (
	"context"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"testing"
	"time"

	"darkroom/internal/scan"
	"darkroom/internal/store"
)

func openStore(t *testing.T) *store.Store {
	t.Helper()
	st, err := store.Open(filepath.Join(t.TempDir(), "darkroom.db"))
	if err != nil {
		t.Fatalf("open store: %v", err)
	}
	t.Cleanup(func() { _ = st.Close() })
	return st
}

func quietLogger() *slog.Logger {
	return slog.New(slog.NewTextHandler(io.Discard, nil))
}

func writeImage(t *testing.T, path, body string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir: %v", err)
	}
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

func scanOnce(t *testing.T, st *store.Store, root string) scan.Summary {
	t.Helper()
	sum, err := scan.New(st, quietLogger()).Run(context.Background(), root)
	if err != nil {
		t.Fatalf("scan %s: %v", root, err)
	}
	return sum
}

// jobFor returns the newest job state and attempt count for path, plus how many
// live (queued or claimed) jobs the file has.
func jobFor(t *testing.T, st *store.Store, path string) (state string, attempts, live int) {
	t.Helper()
	if err := st.DB().QueryRow(`
		SELECT state, attempts FROM jobs j
		JOIN files f ON f.id = j.file_id
		WHERE f.path = ? ORDER BY j.id DESC LIMIT 1`, path).Scan(&state, &attempts); err != nil {
		t.Fatalf("read job for %s: %v", path, err)
	}
	if err := st.DB().QueryRow(`
		SELECT COUNT(*) FROM jobs j JOIN files f ON f.id = j.file_id
		WHERE f.path = ? AND j.state IN ('queued','claimed')`, path).Scan(&live); err != nil {
		t.Fatalf("count live jobs for %s: %v", path, err)
	}
	return state, attempts, live
}

// waitForJob polls until the newest job for path reaches one of want.
func waitForJob(t *testing.T, st *store.Store, path string, want ...string) string {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		state, _, _ := jobFor(t, st, path)
		for _, w := range want {
			if state == w {
				return state
			}
		}
		if time.Now().After(deadline) {
			t.Fatalf("job for %s stayed %q, want one of %v", path, state, want)
		}
		time.Sleep(5 * time.Millisecond)
	}
}
