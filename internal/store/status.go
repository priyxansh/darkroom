package store

import (
	"context"
	"database/sql"
	"fmt"
)

// FileStats summarises the files table.
type FileStats struct {
	Total   int
	Hashed  int
	Vectors int
	Missing int
}

// FileStats returns the number of file rows and how many carry a sha256.
func (s *Store) FileStats(ctx context.Context) (FileStats, error) {
	var st FileStats
	err := s.db.QueryRowContext(ctx, `
		SELECT COUNT(*), COUNT(sha256), (SELECT COUNT(*) FROM vectors),
 COUNT(*) FILTER (WHERE v.rowid IS NULL)
 FROM files f LEFT JOIN vectors v ON v.rowid=f.id`,
	).Scan(&st.Total, &st.Hashed, &st.Vectors, &st.Missing)
	if err != nil {
		return FileStats{}, fmt.Errorf("store: read file stats: %w", err)
	}
	return st, nil
}

// JobStateCounts returns a count per job state. Every state in the schema's
// CHECK constraint is present, with zero when no row has it.
func (s *Store) JobStateCounts(ctx context.Context) (map[string]int, error) {
	counts := map[string]int{"queued": 0, "claimed": 0, "done": 0, "dead": 0}

	rows, err := s.db.QueryContext(ctx,
		`SELECT state, COUNT(*) FROM jobs GROUP BY state`)
	if err != nil {
		return nil, fmt.Errorf("store: read job counts: %w", err)
	}
	defer rows.Close()

	for rows.Next() {
		var (
			state string
			n     int
		)
		if err := rows.Scan(&state, &n); err != nil {
			return nil, fmt.Errorf("store: read job counts: %w", err)
		}
		counts[state] = n
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("store: read job counts: %w", err)
	}
	return counts, nil
}

// ClaimedJob is a currently claimed job with the details status reports.
type ClaimedJob struct {
	ID        int64
	Kind      string
	FilePath  string
	Owner     string
	ExpiresAt int64
}

// ClaimedJobs returns the claimed jobs, oldest lease first. An expired lease is
// still claimed until a worker takes it over, so those rows are included.
func (s *Store) ClaimedJobs(ctx context.Context) ([]ClaimedJob, error) {
	rows, err := s.db.QueryContext(ctx, `
		SELECT j.id, j.kind, f.path, COALESCE(j.lease_owner, ''), COALESCE(j.lease_expires_at, 0)
		FROM jobs j
		JOIN files f ON f.id = j.file_id
		WHERE j.state = 'claimed'
		ORDER BY j.lease_expires_at, j.id`)
	if err != nil {
		return nil, fmt.Errorf("store: read claimed jobs: %w", err)
	}
	defer rows.Close()

	var out []ClaimedJob
	for rows.Next() {
		var c ClaimedJob
		if err := rows.Scan(&c.ID, &c.Kind, &c.FilePath, &c.Owner, &c.ExpiresAt); err != nil {
			return nil, fmt.Errorf("store: read claimed jobs: %w", err)
		}
		out = append(out, c)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("store: read claimed jobs: %w", err)
	}
	return out, nil
}

// DeadJob is a dead-lettered job with the details status reports.
type DeadJob struct {
	ID          int64
	Kind        string
	FilePath    string
	Attempts    int
	MaxAttempts int
	LastError   sql.NullString
}

// DeadJobs returns the dead-lettered jobs, oldest first.
func (s *Store) DeadJobs(ctx context.Context) ([]DeadJob, error) {
	rows, err := s.db.QueryContext(ctx, `
		SELECT j.id, j.kind, f.path, j.attempts, j.max_attempts, j.last_error
		FROM jobs j
		JOIN files f ON f.id = j.file_id
		WHERE j.state = 'dead'
		ORDER BY j.id`)
	if err != nil {
		return nil, fmt.Errorf("store: read dead jobs: %w", err)
	}
	defer rows.Close()

	var out []DeadJob
	for rows.Next() {
		var d DeadJob
		if err := rows.Scan(&d.ID, &d.Kind, &d.FilePath, &d.Attempts, &d.MaxAttempts, &d.LastError); err != nil {
			return nil, fmt.Errorf("store: read dead jobs: %w", err)
		}
		out = append(out, d)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("store: read dead jobs: %w", err)
	}
	return out, nil
}
