package store

import (
	"context"
	"database/sql"
	_ "embed"
	"errors"
	"fmt"
	"net/url"
	"os"
	"path/filepath"

	_ "modernc.org/sqlite"
)

// SchemaVersion is the version recorded in schema_version by this binary.
const SchemaVersion = 1

//go:embed schema.sql
var schemaSQL string

// Store owns the SQLite handle. Callers reach the database through DB.
type Store struct {
	db *sql.DB
}

// Open opens the SQLite database at path, enables WAL and foreign keys, and
// applies the schema if it has not been applied yet. It is safe to call more
// than once on the same file.
func Open(path string) (*Store, error) {
	if path == "" {
		return nil, errors.New("store: database path is empty")
	}
	if abs, err := filepath.Abs(path); err == nil {
		path = abs
	}
	if dir := filepath.Dir(path); dir != "" {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return nil, fmt.Errorf("store: create database directory: %w", err)
		}
	}

	// Pragmas in the DSN apply to every connection the pool opens. foreign_keys
	// is per-connection, and journal_mode is persistent once set on the file.
	// Path segments are escaped so spaces, '?' and '#' in a directory name work.
	// _txlock=immediate makes BeginTx take the write lock up front, so a
	// read-then-write transaction cannot lose an upgrade race with another
	// process; busy_timeout then serialises the contenders instead of failing.
	dsn := "file:" + (&url.URL{Path: path}).EscapedPath() +
		"?_pragma=journal_mode(WAL)" +
		"&_pragma=foreign_keys(1)" +
		"&_pragma=busy_timeout(5000)" +
		"&_txlock=immediate"

	db, err := sql.Open("sqlite", dsn)
	if err != nil {
		return nil, fmt.Errorf("store: open %s: %w", path, err)
	}

	s := &Store{db: db}
	if err := s.migrate(context.Background()); err != nil {
		_ = db.Close()
		return nil, fmt.Errorf("store: initialise %s: %w", path, err)
	}
	return s, nil
}

// DB exposes the underlying handle for queries and tests.
func (s *Store) DB() *sql.DB { return s.db }

// Close releases the database handle.
func (s *Store) Close() error { return s.db.Close() }

func (s *Store) migrate(ctx context.Context) error {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback() }()

	if _, err := tx.ExecContext(ctx, schemaSQL); err != nil {
		return fmt.Errorf("apply schema: %w", err)
	}

	var applied int
	if err := tx.QueryRowContext(ctx, `SELECT COUNT(*) FROM schema_version`).Scan(&applied); err != nil {
		return fmt.Errorf("read schema_version: %w", err)
	}
	if applied == 0 {
		if _, err := tx.ExecContext(ctx,
			`INSERT INTO schema_version (version) VALUES (?) ON CONFLICT DO NOTHING`,
			SchemaVersion,
		); err != nil {
			return fmt.Errorf("record schema version: %w", err)
		}
	}

	return tx.Commit()
}
