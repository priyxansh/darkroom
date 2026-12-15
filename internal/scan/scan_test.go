package scan

import (
	"context"
	"database/sql"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"testing"
	"time"

	"darkroom/internal/store"
)

func newScanner(t *testing.T, dbPath string) (*Scanner, *store.Store) {
	t.Helper()
	st, err := store.Open(dbPath)
	if err != nil {
		t.Fatalf("open store: %v", err)
	}
	t.Cleanup(func() { _ = st.Close() })
	return New(st, slog.New(slog.NewTextHandler(io.Discard, nil))), st
}

func writeFile(t *testing.T, path string, data []byte) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir: %v", err)
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

func jobCount(t *testing.T, st *store.Store, kind, filePath string) int {
	t.Helper()
	var n int
	err := st.DB().QueryRow(`
		SELECT COUNT(*) FROM jobs j
		JOIN files f ON f.id = j.file_id
		WHERE j.kind = ? AND f.path = ?`, kind, filePath).Scan(&n)
	if err != nil {
		t.Fatalf("count jobs: %v", err)
	}
	return n
}

func TestScanTwiceEnqueuesOneJob(t *testing.T) {
	dir := t.TempDir()
	root := filepath.Join(dir, "photos")
	writeFile(t, filepath.Join(root, "a.jpg"), []byte("jpeg bytes"))
	writeFile(t, filepath.Join(root, "nested", "b.png"), []byte("png bytes"))

	sc, st := newScanner(t, filepath.Join(dir, "darkroom.db"))
	ctx := context.Background()

	first, err := sc.Run(ctx, root)
	if err != nil {
		t.Fatalf("first scan: %v", err)
	}
	if first.New != 2 || first.Enqueued != 2 || first.Seen != 2 {
		t.Fatalf("first scan summary = %+v, want 2 seen / 2 new / 2 jobs", first)
	}

	second, err := sc.Run(ctx, root)
	if err != nil {
		t.Fatalf("second scan: %v", err)
	}
	if second.Skipped != 2 || second.Enqueued != 0 {
		t.Fatalf("second scan summary = %+v, want 2 skipped / 0 jobs", second)
	}

	for _, p := range []string{
		filepath.Join(root, "a.jpg"),
		filepath.Join(root, "nested", "b.png"),
	} {
		if n := jobCount(t, st, store.JobKindEmbed, p); n != 1 {
			t.Fatalf("jobs for %s = %d, want 1", p, n)
		}
	}
}

func TestScanChangedFileEnqueuesAgain(t *testing.T) {
	dir := t.TempDir()
	root := filepath.Join(dir, "photos")
	path := filepath.Join(root, "a.jpg")
	writeFile(t, path, []byte("first version"))

	sc, st := newScanner(t, filepath.Join(dir, "darkroom.db"))
	ctx := context.Background()

	if _, err := sc.Run(ctx, root); err != nil {
		t.Fatalf("first scan: %v", err)
	}
	if n := jobCount(t, st, store.JobKindEmbed, path); n != 1 {
		t.Fatalf("jobs after first scan = %d, want 1", n)
	}

	writeFile(t, path, []byte("second version, longer"))
	changed := time.Now().Add(2 * time.Second)
	if err := os.Chtimes(path, changed, changed); err != nil {
		t.Fatalf("chtimes: %v", err)
	}

	second, err := sc.Run(ctx, root)
	if err != nil {
		t.Fatalf("second scan: %v", err)
	}
	if second.Changed != 1 || second.Enqueued != 1 {
		t.Fatalf("second scan summary = %+v, want 1 changed / 1 job", second)
	}

	if n := jobCount(t, st, store.JobKindEmbed, path); n != 1 {
		t.Fatalf("jobs after content change = %d, want 1 (row reused, no history)", n)
	}

	var live, dead int
	if err := st.DB().QueryRow(`
		SELECT
			SUM(CASE WHEN state IN ('queued','claimed') THEN 1 ELSE 0 END),
			SUM(CASE WHEN state = 'dead' THEN 1 ELSE 0 END)
		FROM jobs`).Scan(&live, &dead); err != nil {
		t.Fatalf("count jobs: %v", err)
	}
	if live != 1 || dead != 0 {
		t.Fatalf("live=%d dead=%d, want live=1 dead=0", live, dead)
	}
}

func TestScanChangedFileClearsClaimedLease(t *testing.T) {
	dir := t.TempDir()
	root := filepath.Join(dir, "photos")
	path := filepath.Join(root, "a.jpg")
	writeFile(t, path, []byte("first version"))

	sc, st := newScanner(t, filepath.Join(dir, "darkroom.db"))
	ctx := context.Background()

	if _, err := sc.Run(ctx, root); err != nil {
		t.Fatalf("first scan: %v", err)
	}

	// Simulate a worker holding the job.
	if _, err := st.DB().Exec(`
		UPDATE jobs
		SET state = 'claimed', attempts = 2,
		    lease_owner = 'worker-1',
		    lease_expires_at = unixepoch() * 1000 + 60000
		WHERE kind = ?`, store.JobKindEmbed); err != nil {
		t.Fatalf("claim job: %v", err)
	}

	writeFile(t, path, []byte("second version, longer"))
	changed := time.Now().Add(2 * time.Second)
	if err := os.Chtimes(path, changed, changed); err != nil {
		t.Fatalf("chtimes: %v", err)
	}

	sum, err := sc.Run(ctx, root)
	if err != nil {
		t.Fatalf("second scan: %v", err)
	}
	if sum.Changed != 1 || sum.Enqueued != 1 {
		t.Fatalf("summary = %+v, want 1 changed / 1 job", sum)
	}

	var (
		state     string
		attempts  int
		owner     sql.NullString
		expires   sql.NullInt64
		lastError sql.NullString
	)
	if err := st.DB().QueryRow(`
		SELECT state, attempts, lease_owner, lease_expires_at, last_error
		FROM jobs WHERE kind = ?`, store.JobKindEmbed,
	).Scan(&state, &attempts, &owner, &expires, &lastError); err != nil {
		t.Fatalf("read job: %v", err)
	}
	if state != "queued" || attempts != 0 || owner.Valid || expires.Valid || lastError.Valid {
		t.Fatalf("job = state %q attempts %d owner %v expires %v last_error %v, want a fresh queued job with no lease",
			state, attempts, owner, expires, lastError)
	}

	var n int
	if err := st.DB().QueryRow(`SELECT COUNT(*) FROM jobs`).Scan(&n); err != nil {
		t.Fatalf("count jobs: %v", err)
	}
	if n != 1 {
		t.Fatalf("jobs = %d, want 1", n)
	}
}

func TestScanTouchedFileKeepsLiveJob(t *testing.T) {
	dir := t.TempDir()
	root := filepath.Join(dir, "photos")
	path := filepath.Join(root, "a.jpg")
	writeFile(t, path, []byte("unchanged bytes"))

	sc, st := newScanner(t, filepath.Join(dir, "darkroom.db"))
	ctx := context.Background()

	if _, err := sc.Run(ctx, root); err != nil {
		t.Fatalf("first scan: %v", err)
	}

	// Same bytes, new mtime: the row is updated but the content is unchanged,
	// so the existing queued job must survive untouched.
	touched := time.Now().Add(3 * time.Second)
	if err := os.Chtimes(path, touched, touched); err != nil {
		t.Fatalf("chtimes: %v", err)
	}

	sum, err := sc.Run(ctx, root)
	if err != nil {
		t.Fatalf("second scan: %v", err)
	}
	if sum.Changed != 1 || sum.Enqueued != 0 {
		t.Fatalf("summary = %+v, want 1 changed / 0 enqueued", sum)
	}

	var live, dead int
	if err := st.DB().QueryRow(`
		SELECT
			SUM(CASE WHEN state IN ('queued','claimed') THEN 1 ELSE 0 END),
			SUM(CASE WHEN state = 'dead' THEN 1 ELSE 0 END)
		FROM jobs`).Scan(&live, &dead); err != nil {
		t.Fatalf("count jobs: %v", err)
	}
	if live != 1 || dead != 0 {
		t.Fatalf("live=%d dead=%d, want live=1 dead=0", live, dead)
	}
}

func TestScanSkipsHiddenDirectory(t *testing.T) {
	dir := t.TempDir()
	root := filepath.Join(dir, "photos")
	writeFile(t, filepath.Join(root, "visible.jpg"), []byte("visible"))
	writeFile(t, filepath.Join(root, ".hidden", "secret.jpg"), []byte("hidden"))
	writeFile(t, filepath.Join(root, "nested", ".thumb.jpg"), []byte("hidden file"))

	sc, st := newScanner(t, filepath.Join(dir, "darkroom.db"))
	sum, err := sc.Run(context.Background(), root)
	if err != nil {
		t.Fatalf("scan: %v", err)
	}
	if sum.Seen != 1 || sum.New != 1 {
		t.Fatalf("summary = %+v, want 1 seen / 1 new", sum)
	}

	var n int
	if err := st.DB().QueryRow(`SELECT COUNT(*) FROM files`).Scan(&n); err != nil {
		t.Fatalf("count files: %v", err)
	}
	if n != 1 {
		var paths []string
		rows, _ := st.DB().Query(`SELECT path FROM files`)
		for rows.Next() {
			var p string
			_ = rows.Scan(&p)
			paths = append(paths, p)
		}
		rows.Close()
		t.Fatalf("files = %d (%v), want 1", n, paths)
	}
}
