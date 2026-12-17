package review

import (
	"path/filepath"
	"testing"

	"darkroom/internal/store"
)

// The unchanged fast path returned before RecordFileAndEnqueue, and only that
// call could give a file a new job. A file whose job dead-lettered (one corrupt
// HEIC is enough) was therefore never embedded again.
func TestDeadJobIsRetriedByRescan(t *testing.T) {
	dir := t.TempDir()
	root := filepath.Join(dir, "photos")
	path := filepath.Join(root, "broken.heic")
	writeImage(t, path, "corrupt heic bytes")

	st := openStore(t)
	scanOnce(t, st, root)

	// Five failed attempts dead-letter the job, as a failing embedder would.
	if _, err := st.DB().Exec(`
		UPDATE jobs SET state = 'dead', attempts = 5, last_error = 'corrupt heic'
		WHERE kind = ?`, store.JobKindEmbed); err != nil {
		t.Fatalf("dead-letter: %v", err)
	}

	scanOnce(t, st, root)

	state, _, live := jobFor(t, st, path)
	if live != 1 {
		t.Fatalf("after rescanning the unchanged file: live jobs = %d (newest %q), want 1 so it is embedded again", live, state)
	}
}

// The other side of it: a file that is embedded and finished must not be queued
// again on every scan.
func TestFinishedJobIsNotRequeued(t *testing.T) {
	dir := t.TempDir()
	root := filepath.Join(dir, "photos")
	path := filepath.Join(root, "a.jpg")
	writeImage(t, path, "jpeg bytes")

	st := openStore(t)
	scanOnce(t, st, root)
	if _, err := st.DB().Exec(`UPDATE jobs SET state = 'done' WHERE kind = ?`, store.JobKindEmbed); err != nil {
		t.Fatalf("finish job: %v", err)
	}

	for i := 0; i < 3; i++ {
		scanOnce(t, st, root)
	}

	var total, live int
	if err := st.DB().QueryRow(`SELECT COUNT(*), SUM(CASE WHEN state IN ('queued','claimed') THEN 1 ELSE 0 END) FROM jobs`).
		Scan(&total, &live); err != nil {
		t.Fatalf("count jobs: %v", err)
	}
	if total != 1 || live != 0 {
		t.Fatalf("jobs = %d (%d live) after three rescans of a finished file, want 1 and none live", total, live)
	}
}
