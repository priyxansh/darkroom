package store

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"time"
)

// Job is a row of the jobs table.
type Job struct {
	ID             int64
	Kind           string
	FileID         int64
	State          string
	Attempts       int
	MaxAttempts    int
	AvailableAt    int64
	LeaseOwner     *string
	LeaseExpiresAt *int64
	LastError      *string
}

// ClaimJob takes the next runnable job for owner. A queued job is runnable once
// available_at has passed; a claimed job whose lease has expired is runnable
// again. The select and the update share one transaction, and the connection
// begins transactions with BEGIN IMMEDIATE, so the write lock is held from the
// moment the candidate is read: a second worker waits on busy_timeout and then
// re-runs the select against the committed state, where the row is no longer
// eligible. The boolean is false when nothing is runnable.
func (s *Store) ClaimJob(ctx context.Context, owner string, lease time.Duration) (Job, bool, error) {
	now := time.Now().UnixMilli()
	expires := now + lease.Milliseconds()

	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return Job{}, false, err
	}
	defer func() { _ = tx.Rollback() }()

	var id int64
	err = tx.QueryRowContext(ctx, `
		SELECT id FROM jobs
		WHERE (state = 'queued'  AND available_at <= ?)
		   OR (state = 'claimed' AND COALESCE(lease_expires_at, 0) <= ?)
		ORDER BY available_at, id
		LIMIT 1`,
		now, now,
	).Scan(&id)
	if errors.Is(err, sql.ErrNoRows) {
		return Job{}, false, nil
	}
	if err != nil {
		return Job{}, false, fmt.Errorf("store: select job to claim: %w", err)
	}

	var (
		j            Job
		leaseOwner   sql.NullString
		leaseExpires sql.NullInt64
		lastError    sql.NullString
	)
	err = tx.QueryRowContext(ctx, `
		UPDATE jobs
		SET state            = 'claimed',
		    lease_owner      = ?,
		    lease_expires_at = ?,
		    updated_at       = ?
		WHERE id = ?
		RETURNING id, kind, file_id, state, attempts, max_attempts, available_at,
		          lease_owner, lease_expires_at, last_error`,
		owner, expires, now, id,
	).Scan(
		&j.ID, &j.Kind, &j.FileID, &j.State, &j.Attempts, &j.MaxAttempts,
		&j.AvailableAt, &leaseOwner, &leaseExpires, &lastError,
	)
	if err != nil {
		return Job{}, false, fmt.Errorf("store: claim job %d: %w", id, err)
	}

	if err := tx.Commit(); err != nil {
		return Job{}, false, fmt.Errorf("store: claim job %d: %w", id, err)
	}

	if leaseOwner.Valid {
		v := leaseOwner.String
		j.LeaseOwner = &v
	}
	if leaseExpires.Valid {
		v := leaseExpires.Int64
		j.LeaseExpiresAt = &v
	}
	if lastError.Valid {
		v := lastError.String
		j.LastError = &v
	}
	return j, true, nil
}

// CompleteJob marks a claimed job done. The update only applies while the row
// is still claimed by owner, so a worker whose job was reset by a rescan, or
// reclaimed by another worker after its lease expired, cannot flip it. The
// boolean is false when the row no longer matched and nothing was written.
func (s *Store) CompleteJob(ctx context.Context, jobID int64, owner string) (bool, error) {
	res, err := s.db.ExecContext(ctx, `
		UPDATE jobs
		SET state            = 'done',
		    lease_owner      = NULL,
		    lease_expires_at = NULL,
		    last_error       = NULL,
		    updated_at       = ?
		WHERE id = ? AND state = 'claimed' AND lease_owner = ?`,
		time.Now().UnixMilli(), jobID, owner,
	)
	if err != nil {
		return false, fmt.Errorf("store: complete job %d: %w", jobID, err)
	}
	n, err := res.RowsAffected()
	if err != nil {
		return false, fmt.Errorf("store: complete job %d: %w", jobID, err)
	}
	return n > 0, nil
}

// FailJob records a failed attempt. attempts is incremented, the lease is
// cleared, and the job goes back to queued with available_at set to
// nextAvailableAt, unless that increment reaches max_attempts, in which case
// the job becomes dead and stays there. The update only applies while the row
// is still claimed by owner. It returns the resulting state and false when the
// row no longer matched.
func (s *Store) FailJob(ctx context.Context, jobID int64, owner string, nextAvailableAt int64, lastError string) (string, bool, error) {
	var state string
	err := s.db.QueryRowContext(ctx, `
		UPDATE jobs
		SET attempts         = attempts + 1,
		    state            = CASE WHEN attempts + 1 >= max_attempts THEN 'dead' ELSE 'queued' END,
		    available_at     = CASE WHEN attempts + 1 >= max_attempts THEN available_at ELSE ? END,
		    lease_owner      = NULL,
		    lease_expires_at = NULL,
		    last_error       = ?,
		    updated_at       = ?
		WHERE id = ? AND state = 'claimed' AND lease_owner = ?
		RETURNING state`,
		nextAvailableAt, lastError, time.Now().UnixMilli(), jobID, owner,
	).Scan(&state)
	if errors.Is(err, sql.ErrNoRows) {
		return "", false, nil
	}
	if err != nil {
		return "", false, fmt.Errorf("store: fail job %d: %w", jobID, err)
	}
	return state, true, nil
}
