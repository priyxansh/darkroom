package status

import (
	"context"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"darkroom/internal/store"
)

func newStore(t *testing.T) *store.Store {
	t.Helper()
	st, err := store.Open(filepath.Join(t.TempDir(), "darkroom.db"))
	if err != nil {
		t.Fatalf("open store: %v", err)
	}
	t.Cleanup(func() { _ = st.Close() })
	return st
}

// captureStdout runs fn with os.Stdout redirected to a pipe and returns
// everything written to it.
func captureStdout(t *testing.T, fn func() error) (string, error) {
	t.Helper()

	r, w, err := os.Pipe()
	if err != nil {
		t.Fatalf("pipe: %v", err)
	}
	orig := os.Stdout
	os.Stdout = w

	runErr := fn()

	os.Stdout = orig
	if err := w.Close(); err != nil {
		t.Fatalf("close pipe: %v", err)
	}
	out, err := io.ReadAll(r)
	if err != nil {
		t.Fatalf("read pipe: %v", err)
	}
	if err := r.Close(); err != nil {
		t.Fatalf("close reader: %v", err)
	}
	return string(out), runErr
}

// addFile records one file with a sha256 and returns its id.
func addFile(t *testing.T, st *store.Store, path, sha string) int64 {
	t.Helper()
	id, _, err := st.RecordFileAndEnqueue(context.Background(), store.FileRecord{
		Path: path, SizeBytes: 10, MTimeNS: 1, SHA256: sha,
	}, store.JobKindEmbed, false)
	if err != nil {
		t.Fatalf("record %s: %v", path, err)
	}
	return id
}

func TestPrintMixedStates(t *testing.T) {
	st := newStore(t)
	ctx := context.Background()

	// Six files; each RecordFileAndEnqueue also inserts one queued job, so job
	// ids track file ids one to one. The last file is inserted with a NULL
	// sha256, the way a row looks before hashing finishes.
	addFile(t, st, "/photos/queued.jpg", "sha-q")
	doneFile := addFile(t, st, "/photos/done.jpg", "sha-d")
	claimedFile := addFile(t, st, "/photos/claimed.jpg", "sha-c")
	deadFile := addFile(t, st, "/photos/dead.jpg", "sha-x")
	addFile(t, st, "/photos/queued2.jpg", "sha-q2")
	if _, err := st.DB().Exec(`
		INSERT INTO files (path, size_bytes, mtime_ns) VALUES ('/photos/unhashed.jpg', 10, 1)`,
	); err != nil {
		t.Fatalf("insert unhashed: %v", err)
	}

	if _, err := st.DB().Exec(`UPDATE jobs SET state = 'done' WHERE file_id = ?`, doneFile); err != nil {
		t.Fatalf("done: %v", err)
	}
	if _, err := st.DB().Exec(`
		UPDATE jobs SET state = 'claimed', attempts = 1, lease_owner = 'worker-a',
		                lease_expires_at = ?
		WHERE file_id = ?`, time.Now().Add(90*time.Second).UnixMilli(), claimedFile); err != nil {
		t.Fatalf("claimed: %v", err)
	}
	if _, err := st.DB().Exec(`
		UPDATE jobs SET state = 'dead', attempts = 5, last_error = 'decode: bad header'
		WHERE file_id = ?`, deadFile); err != nil {
		t.Fatalf("dead: %v", err)
	}

	out, err := captureStdout(t, func() error { return Print(ctx, st) })
	if err != nil {
		t.Fatalf("print: %v", err)
	}

	for _, want := range []string{
		"Files: 6 total, 5 with sha256",
		"Index: 6 files, 0 vectors, 6 files without a vector",
		"queued   2",
		"claimed  1",
		"done     1",
		"dead     1",
		"job 3  embed  /photos/claimed.jpg  owner worker-a  lease 1m30s left",
		"job 4  /photos/dead.jpg  attempts 5/5  error: decode: bad header",
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("output missing %q\n--- got ---\n%s", want, out)
		}
	}
	if strings.Contains(out, "Claimed: none") || strings.Contains(out, "Dead: none") {
		t.Fatalf("output claims nothing to report\n--- got ---\n%s", out)
	}
}

func TestPrintEmptyDatabase(t *testing.T) {
	st := newStore(t)

	out, err := captureStdout(t, func() error { return Print(context.Background(), st) })
	if err != nil {
		t.Fatalf("print: %v", err)
	}

	for _, want := range []string{
		"Files: 0 total, 0 with sha256",
		"queued   0",
		"claimed  0",
		"done     0",
		"dead     0",
		"Claimed: none",
		"Dead: none",
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("output missing %q\n--- got ---\n%s", want, out)
		}
	}
}
