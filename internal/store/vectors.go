package store

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"time"

	"darkroom/artifacts"
)

func vectorJSON(v []int8) (string, error) {
	if len(v) != artifacts.Dimension {
		return "", fmt.Errorf("invalid vector dimension %d", len(v))
	}
	data, err := json.Marshal(v)
	return string(data), err
}

func (s *Store) CompleteEmbedding(ctx context.Context, id int64, owner string, v []int8) (bool, error) {
	data, err := vectorJSON(v)
	if err != nil {
		return false, err
	}
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return false, err
	}
	defer tx.Rollback()
	var fileID int64
	err = tx.QueryRowContext(ctx, `UPDATE jobs SET state='done',lease_owner=NULL,
 lease_expires_at=NULL,last_error=NULL,updated_at=?
 WHERE id=? AND state='claimed' AND lease_owner=? AND kind=?
 RETURNING file_id`, time.Now().UnixMilli(), id, owner, JobKindEmbed).Scan(&fileID)
	if errors.Is(err, sql.ErrNoRows) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	// vec0 does not support UPSERT.
	if _, err = tx.ExecContext(ctx, "DELETE FROM vectors WHERE rowid=?", fileID); err != nil {
		return false, err
	}
	if _, err = tx.ExecContext(ctx, "INSERT INTO vectors(rowid,embedding) VALUES(?,vec_int8(?))", fileID, data); err != nil {
		return false, err
	}
	if err = tx.Commit(); err != nil {
		return false, err
	}
	return true, nil
}
