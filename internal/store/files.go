package store

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"os"
	"strings"
)

// JobKindEmbed is the kind of job that produces a file's embedding.
const JobKindEmbed = "embed"

// File is a row of the files table.
type File struct {
	ID        int64
	Path      string
	SizeBytes int64
	MTimeNS   int64
	SHA256    *string
}

// FileRecord is the content identity of a file on disk.
type FileRecord struct {
	Path      string
	SizeBytes int64
	MTimeNS   int64
	SHA256    string
}

// FileByPath returns the row for path. The boolean is false when no row exists.
func (s *Store) FileByPath(ctx context.Context, path string) (File, bool, error) {
	var (
		f   File
		sha sql.NullString
	)
	err := s.db.QueryRowContext(ctx,
		`SELECT id, path, size_bytes, mtime_ns, sha256 FROM files WHERE path = ?`, path,
	).Scan(&f.ID, &f.Path, &f.SizeBytes, &f.MTimeNS, &sha)
	if errors.Is(err, sql.ErrNoRows) {
		return File{}, false, nil
	}
	if err != nil {
		return File{}, false, fmt.Errorf("store: read file %s: %w", path, err)
	}
	if sha.Valid {
		v := sha.String
		f.SHA256 = &v
	}
	return f, true, nil
}

// RecordFileAndEnqueue upserts the file row and enqueues one job of the given
// kind for it, in a single transaction. When contentChanged is true a live job
// of that kind for the file is reset in place to a fresh queued state instead
// of inserting a second row, so a changed file never accumulates job history.
// The boolean reports whether the file now has a job from this call, whether
// that job was reused or newly inserted.
func (s *Store) RecordFileAndEnqueue(ctx context.Context, rec FileRecord, kind string, contentChanged bool) (int64, bool, error) {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return 0, false, err
	}
	defer func() { _ = tx.Rollback() }()

	var id int64
	err = tx.QueryRowContext(ctx, `
		INSERT INTO files (path, size_bytes, mtime_ns, sha256)
		VALUES (?, ?, ?, ?)
		ON CONFLICT (path) DO UPDATE SET
			size_bytes = excluded.size_bytes,
			mtime_ns   = excluded.mtime_ns,
			sha256     = excluded.sha256,
			updated_at = unixepoch() * 1000
		RETURNING id`,
		rec.Path, rec.SizeBytes, rec.MTimeNS, rec.SHA256,
	).Scan(&id)
	if err != nil {
		return 0, false, fmt.Errorf("store: upsert file %s: %w", rec.Path, err)
	}

	if contentChanged {
		res, err := tx.ExecContext(ctx, `
			UPDATE jobs
			SET state            = 'queued',
			    attempts         = 0,
			    available_at     = unixepoch() * 1000,
			    lease_owner      = NULL,
			    lease_expires_at = NULL,
			    last_error       = NULL,
			    updated_at       = unixepoch() * 1000
			WHERE kind = ? AND file_id = ? AND state IN ('queued', 'claimed')`,
			kind, id,
		)
		if err != nil {
			return 0, false, fmt.Errorf("store: requeue %s job for file %s: %w", kind, rec.Path, err)
		}
		n, err := res.RowsAffected()
		if err != nil {
			return 0, false, fmt.Errorf("store: requeue %s job for file %s: %w", kind, rec.Path, err)
		}
		if n > 0 {
			if err := tx.Commit(); err != nil {
				return 0, false, fmt.Errorf("store: record file %s: %w", rec.Path, err)
			}
			return id, true, nil
		}
	}

	res, err := tx.ExecContext(ctx,
		`INSERT INTO jobs (kind, file_id) VALUES (?, ?) ON CONFLICT DO NOTHING`,
		kind, id,
	)
	if err != nil {
		return 0, false, fmt.Errorf("store: enqueue %s job for file %s: %w", kind, rec.Path, err)
	}
	n, err := res.RowsAffected()
	if err != nil {
		return 0, false, fmt.Errorf("store: enqueue %s job for file %s: %w", kind, rec.Path, err)
	}

	if err := tx.Commit(); err != nil {
		return 0, false, fmt.Errorf("store: record file %s: %w", rec.Path, err)
	}
	return id, n > 0, nil
}

// EnqueueIfNotDone enqueues one job of kind for fileID unless the file already
// has a finished job of that kind or a live one, and reports whether a job was
// inserted. A file whose last job dead-lettered gets a fresh queued job, which
// is what makes a failed file retryable without the file itself changing.
func (s *Store) EnqueueIfNotDone(ctx context.Context, fileID int64, kind string) (bool, error) {
	// The WHERE clause is not optional here: it keeps the parser out of the
	// upsert's ON keyword and makes the INSERT ... SELECT unambiguous.
	res, err := s.db.ExecContext(ctx, `
		INSERT INTO jobs (kind, file_id)
		SELECT ?, ?
		WHERE NOT EXISTS (
			SELECT 1 FROM jobs
			WHERE kind = ? AND file_id = ? AND state = 'done'
		)
		ON CONFLICT DO NOTHING`,
		kind, fileID, kind, fileID,
	)
	if err != nil {
		return false, fmt.Errorf("store: enqueue %s job for file %d: %w", kind, fileID, err)
	}
	n, err := res.RowsAffected()
	if err != nil {
		return false, fmt.Errorf("store: enqueue %s job for file %d: %w", kind, fileID, err)
	}
	return n > 0, nil
}

// DeleteMissingFiles removes every file row under root whose path is not in
// keep and returns how many rows went. The file's jobs go with it through the
// ON DELETE CASCADE on jobs.file_id, so a deleted photo cannot leave a job that
// keeps opening a path that is no longer there.
func (s *Store) DeleteMissingFiles(ctx context.Context, root string, keep map[string]struct{}) (int, error) {
	rows, err := s.db.QueryContext(ctx,
		`SELECT id, path FROM files WHERE path LIKE ? ESCAPE '\'`, likeUnder(root))
	if err != nil {
		return 0, fmt.Errorf("store: list files under %s: %w", root, err)
	}

	var stale []int64
	for rows.Next() {
		var (
			id   int64
			path string
		)
		if err := rows.Scan(&id, &path); err != nil {
			rows.Close()
			return 0, fmt.Errorf("store: list files under %s: %w", root, err)
		}
		if _, ok := keep[path]; !ok {
			stale = append(stale, id)
		}
	}
	if err := rows.Err(); err != nil {
		rows.Close()
		return 0, fmt.Errorf("store: list files under %s: %w", root, err)
	}
	rows.Close()

	if len(stale) == 0 {
		return 0, nil
	}

	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return 0, err
	}
	defer func() { _ = tx.Rollback() }()

	// Chunked so a large library does not hit the bound on statement variables.
	const chunk = 400
	removed := 0
	for start := 0; start < len(stale); start += chunk {
		end := start + chunk
		if end > len(stale) {
			end = len(stale)
		}
		batch := stale[start:end]
		args := make([]any, len(batch))
		marks := make([]string, len(batch))
		for i, id := range batch {
			args[i] = id
			marks[i] = "?"
		}
		res, err := tx.ExecContext(ctx,
			`DELETE FROM files WHERE id IN (`+strings.Join(marks, ", ")+`)`, args...)
		if err != nil {
			return 0, fmt.Errorf("store: delete missing files under %s: %w", root, err)
		}
		n, err := res.RowsAffected()
		if err != nil {
			return 0, fmt.Errorf("store: delete missing files under %s: %w", root, err)
		}
		removed += int(n)
	}

	if err := tx.Commit(); err != nil {
		return 0, fmt.Errorf("store: delete missing files under %s: %w", root, err)
	}
	return removed, nil
}

// likeUnder returns a LIKE pattern matching every path below root, with the
// pattern metacharacters in root itself escaped.
func likeUnder(root string) string {
	prefix := root
	if !strings.HasSuffix(prefix, string(os.PathSeparator)) {
		prefix += string(os.PathSeparator)
	}
	escaped := strings.NewReplacer(`\`, `\\`, `%`, `\%`, `_`, `\_`).Replace(prefix)
	return escaped + "%"
}

func (s *Store) FilePath(ctx context.Context, id int64) (string, error) {
	var path string
	err := s.db.QueryRowContext(ctx, "SELECT path FROM files WHERE id=?", id).Scan(&path)
	return path, err
}
