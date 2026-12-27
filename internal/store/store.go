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
	"strconv"
	"strings"

	"darkroom/artifacts"
	_ "modernc.org/sqlite/vec"

	_ "modernc.org/sqlite"
)

// SchemaVersion is the version recorded in schema_version by this binary.
const SchemaVersion = len(migrations)

//go:embed schema.sql
var schemaSQL string

//go:embed schema_v2.sql
var schemaV2SQL string

// Each entry advances the schema by one version, starting at v1.
var migrations = [...]func(context.Context, *sql.Tx) error{
	migrateV1,
	migrateV2,
}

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

	var hasVersionTable bool
	if err := tx.QueryRowContext(ctx, `SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE type='table' AND name='schema_version')`).Scan(&hasVersionTable); err != nil {
		return err
	}
	var version int
	if hasVersionTable {
		if err := tx.QueryRowContext(ctx, "SELECT coalesce(max(version),0) FROM schema_version").Scan(&version); err != nil {
			return err
		}
	}
	if version > SchemaVersion {
		return fmt.Errorf("unsupported schema version %d", version)
	}
	// New vector indexes get their initial fingerprint in migrateV2.
	if version >= 2 {
		if err := ensureFingerprint(ctx, tx); err != nil {
			return err
		}
	}
	for i, apply := range migrations {
		next := i + 1
		if next <= version {
			continue
		}
		if err := apply(ctx, tx); err != nil {
			return fmt.Errorf("migrate to v%d: %w", next, err)
		}
		if _, err := tx.ExecContext(ctx, "DELETE FROM schema_version"); err != nil {
			return err
		}
		if _, err := tx.ExecContext(ctx, "INSERT INTO schema_version(version) VALUES (?)", next); err != nil {
			return err
		}
	}
	return tx.Commit()
}

func migrateV1(ctx context.Context, tx *sql.Tx) error {
	_, err := tx.ExecContext(ctx, schemaSQL)
	return err
}

func migrateV2(ctx context.Context, tx *sql.Tx) error {
	dim := strconv.Itoa(artifacts.Dimension)
	ddl := strings.NewReplacer("{{element}}", artifacts.Element, "{{dimension}}", dim).Replace(schemaV2SQL)
	if _, err := tx.ExecContext(ctx, ddl); err != nil {
		return fmt.Errorf("create vector index: %w", err)
	}
	if err := ensureFingerprint(ctx, tx); err != nil {
		return err
	}
	// Finished and dead legacy jobs have no vectors. Preserve their history.
	_, err := tx.ExecContext(ctx, `INSERT INTO jobs(kind,file_id)
 SELECT DISTINCT kind,file_id FROM jobs WHERE kind='embed' AND state IN ('done','dead')
 ON CONFLICT DO NOTHING`)
	return err
}

func ensureFingerprint(ctx context.Context, tx *sql.Tx) error {
	for _, field := range []struct{ key, expected string }{
		{"model", artifacts.Model},
		{"dimension", strconv.Itoa(artifacts.Dimension)},
		{"element_type", artifacts.Element},
		{"preprocessing_hash", artifacts.Hash()},
	} {
		var saved string
		err := tx.QueryRowContext(ctx, "SELECT value FROM meta WHERE key=?", field.key).Scan(&saved)
		switch {
		case errors.Is(err, sql.ErrNoRows):
			if _, err := tx.ExecContext(ctx, "INSERT INTO meta(key,value) VALUES(?,?)", field.key, field.expected); err != nil {
				return err
			}
		case err != nil:
			return err
		case saved != field.expected:
			return fmt.Errorf("model fingerprint mismatch for %s: saved %q, expected %q", field.key, saved, field.expected)
		}
	}
	return nil
}
