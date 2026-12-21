package scan

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"io/fs"
	"log/slog"
	"os"
	"path/filepath"
	"strings"

	"darkroom/internal/store"
)

var imageExts = map[string]bool{
	".jpg":  true,
	".jpeg": true,
	".png":  true,
	".heic": true,
	".webp": true,
	".gif":  true,
	".tiff": true,
}

// Summary counts what one scan pass did. Seen always equals
// New+Changed+Skipped, where Skipped covers both unchanged files and files
// that could not be read. Removed counts rows deleted because the file behind
// them is gone.
type Summary struct {
	Seen     int
	New      int
	Changed  int
	Skipped  int
	Removed  int
	Enqueued int
}

// Scanner walks a directory tree and records image files and their embed jobs.
type Scanner struct {
	store *store.Store
	log   *slog.Logger
}

// New returns a Scanner that reports unreadable paths to logger. A nil logger
// uses slog.Default.
func New(st *store.Store, logger *slog.Logger) *Scanner {
	if logger == nil {
		logger = slog.Default()
	}
	return &Scanner{store: st, log: logger}
}

// Run walks root and returns what it did. Unreadable files and directories are
// logged and skipped; an error is returned only when the walk cannot start or
// is cancelled.
func (s *Scanner) Run(ctx context.Context, root string) (Summary, error) {
	var sum Summary

	abs, err := filepath.Abs(root)
	if err != nil {
		return sum, fmt.Errorf("scan: resolve root %s: %w", root, err)
	}
	root = filepath.Clean(abs)

	info, err := os.Stat(root)
	if err != nil {
		return sum, fmt.Errorf("scan: stat root: %w", err)
	}
	if !info.IsDir() {
		return sum, fmt.Errorf("scan: root %s is not a directory", root)
	}

	// Paths that still exist this pass. Every row under root that is not in
	// here belongs to a file that has been deleted since the last pass.
	seen := make(map[string]struct{})
	// A subtree that could not be read is not evidence that its files are
	// gone, so any walk error turns the removal pass off for this scan.
	prunable := true

	err = filepath.WalkDir(root, func(path string, d fs.DirEntry, walkErr error) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		if walkErr != nil {
			prunable = false
			s.log.Warn("skipping unreadable path", "path", path, "error", walkErr)
			if d != nil && d.IsDir() {
				return filepath.SkipDir
			}
			if isImage(path) {
				sum.Seen++
				sum.Skipped++
			}
			return nil
		}

		// The root itself is walked even when its name starts with a dot; only
		// entries below it are subject to the hidden-name rule.
		if path != root && strings.HasPrefix(d.Name(), ".") {
			if d.IsDir() {
				return filepath.SkipDir
			}
			return nil
		}
		if d.Type()&os.ModeSymlink != 0 {
			return nil
		}
		if d.IsDir() {
			return nil
		}
		if !isImage(path) {
			return nil
		}
		seen[path] = struct{}{}

		fi, err := d.Info()
		if err != nil {
			s.log.Warn("skipping file", "path", path, "error", err)
			sum.Seen++
			sum.Skipped++
			return nil
		}
		if !fi.Mode().IsRegular() {
			return nil
		}

		sum.Seen++
		outcome, enqueued, err := s.process(ctx, path, fi)
		if err != nil {
			s.log.Warn("skipping file", "path", path, "error", err)
			sum.Skipped++
			return nil
		}
		switch outcome {
		case outcomeNew:
			sum.New++
		case outcomeChanged:
			sum.Changed++
		case outcomeUnchanged:
			sum.Skipped++
		}
		if enqueued {
			sum.Enqueued++
		}
		return nil
	})
	if err != nil {
		return sum, err
	}
	if !prunable {
		s.log.Warn("skipping removal pass: some paths could not be read", "root", root)
		return sum, nil
	}

	removed, err := s.store.DeleteMissingFiles(ctx, root, seen)
	if err != nil {
		return sum, err
	}
	sum.Removed = removed
	if removed > 0 {
		s.log.Info("removed files that are no longer on disk", "root", root, "removed", removed)
	}
	return sum, nil
}

type outcome int

const (
	outcomeUnchanged outcome = iota
	outcomeNew
	outcomeChanged
)

// process hashes path when its size or mtime no longer matches the recorded
// row, then upserts the row and enqueues an embed job. A live job for the same
// file already existing is left alone; the partial unique index decides that.
func (s *Scanner) process(ctx context.Context, path string, fi fs.FileInfo) (outcome, bool, error) {
	existing, found, err := s.store.FileByPath(ctx, path)
	if err != nil {
		return outcomeUnchanged, false, err
	}
	if found && existing.SizeBytes == fi.Size() && existing.MTimeNS == fi.ModTime().UnixNano() && existing.SHA256 != nil {
		// Nothing to rehash, but the file still needs a job unless one is
		// already finished or in flight. This is the only place a file whose
		// job dead-lettered is picked up again, since an unchanged file never
		// reaches RecordFileAndEnqueue below.
		enqueued, err := s.store.EnqueueIfNotDone(ctx, existing.ID, store.JobKindEmbed)
		if err != nil {
			return outcomeUnchanged, false, err
		}
		return outcomeUnchanged, enqueued, nil
	}

	f, err := os.Open(path)
	if err != nil {
		return outcomeUnchanged, false, err
	}
	defer f.Close()

	st, err := f.Stat()
	if err != nil {
		return outcomeUnchanged, false, err
	}
	if !st.Mode().IsRegular() {
		return outcomeUnchanged, false, fmt.Errorf("not a regular file")
	}

	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return outcomeUnchanged, false, err
	}

	rec := store.FileRecord{
		Path:      path,
		SizeBytes: st.Size(),
		MTimeNS:   st.ModTime().UnixNano(),
		SHA256:    hex.EncodeToString(h.Sum(nil)),
	}
	// A live job is only retired when the bytes actually changed. Touching a
	// file updates its row but leaves any live job in place.
	contentChanged := found && (existing.SHA256 == nil || *existing.SHA256 != rec.SHA256)
	_, enqueued, err := s.store.RecordFileAndEnqueue(ctx, rec, store.JobKindEmbed, contentChanged)
	if err != nil {
		return outcomeUnchanged, false, err
	}
	if found {
		return outcomeChanged, enqueued, nil
	}
	return outcomeNew, enqueued, nil
}

func isImage(path string) bool {
	return imageExts[strings.ToLower(filepath.Ext(path))]
}
