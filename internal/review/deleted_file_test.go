package review

import (
	"context"
	"os"
	"path/filepath"
	"testing"
)

// A deleted photo used to keep its row, its job and its place in the file
// count, because the scan only ever touched paths that still existed.
func TestDeletedPhotoIsPruned(t *testing.T) {
	dir := t.TempDir()
	root := filepath.Join(dir, "photos")
	kept := filepath.Join(root, "kept.jpg")
	gone := filepath.Join(root, "nested", "gone.jpg")
	writeImage(t, kept, "kept bytes")
	writeImage(t, gone, "gone bytes")

	st := openStore(t)
	scanOnce(t, st, root)

	before, err := st.FileStats(context.Background())
	if err != nil {
		t.Fatalf("file stats: %v", err)
	}
	if before.Total != 2 {
		t.Fatalf("files after first scan = %d, want 2", before.Total)
	}

	if err := os.Remove(gone); err != nil {
		t.Fatalf("remove: %v", err)
	}
	scanOnce(t, st, root)

	stats, err := st.FileStats(context.Background())
	if err != nil {
		t.Fatalf("file stats: %v", err)
	}
	if stats.Total != 1 {
		t.Fatalf("FileStats total = %d after deleting one of two, want 1", stats.Total)
	}

	var rows int
	if err := st.DB().QueryRow(`SELECT COUNT(*) FROM files WHERE path = ?`, gone).Scan(&rows); err != nil {
		t.Fatalf("count deleted row: %v", err)
	}
	if rows != 0 {
		t.Fatalf("row for deleted %s survived the rescan", gone)
	}

	var orphans int
	if err := st.DB().QueryRow(`
		SELECT COUNT(*) FROM jobs j LEFT JOIN files f ON f.id = j.file_id
		WHERE f.id IS NULL`).Scan(&orphans); err != nil {
		t.Fatalf("count orphan jobs: %v", err)
	}
	if orphans != 0 {
		t.Fatalf("jobs = %d with no file row, want 0 (cascade)", orphans)
	}

	var keptRows int
	if err := st.DB().QueryRow(`SELECT COUNT(*) FROM files WHERE path = ?`, kept).Scan(&keptRows); err != nil {
		t.Fatalf("count kept row: %v", err)
	}
	if keptRows != 1 {
		t.Fatalf("row for %s disappeared, want it kept", kept)
	}
}

// A pass that could not read part of the tree must not treat the unreadable
// part as deleted.
func TestUnreadableSubtreeDoesNotPrune(t *testing.T) {
	dir := t.TempDir()
	root := filepath.Join(dir, "photos")
	locked := filepath.Join(root, "locked")
	writeImage(t, filepath.Join(root, "kept.jpg"), "kept bytes")
	writeImage(t, filepath.Join(locked, "inside.jpg"), "inside bytes")

	st := openStore(t)
	scanOnce(t, st, root)

	if err := os.Chmod(locked, 0o000); err != nil {
		t.Fatalf("chmod: %v", err)
	}
	t.Cleanup(func() { _ = os.Chmod(locked, 0o755) })

	scanOnce(t, st, root)

	var rows int
	if err := st.DB().QueryRow(`SELECT COUNT(*) FROM files WHERE path = ?`, filepath.Join(locked, "inside.jpg")).Scan(&rows); err != nil {
		t.Fatalf("count row: %v", err)
	}
	if rows != 1 {
		t.Fatalf("row for a file inside an unreadable directory was deleted, want it kept")
	}
}
