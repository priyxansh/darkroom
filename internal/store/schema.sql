-- Darkroom schema: scanned files, their jobs, and the applied schema version.
--
-- All timestamps are Unix milliseconds (INTEGER) so lease and backoff arithmetic
-- stays exact and does not depend on SQLite date parsing.

CREATE TABLE IF NOT EXISTS schema_version (
    version    INTEGER PRIMARY KEY,
    applied_at INTEGER NOT NULL DEFAULT (unixepoch() * 1000)
);

CREATE TABLE IF NOT EXISTS files (
    id         INTEGER PRIMARY KEY,
    path       TEXT    NOT NULL UNIQUE,
    size_bytes INTEGER NOT NULL,
    mtime_ns   INTEGER NOT NULL,
    sha256     TEXT,
    created_at INTEGER NOT NULL DEFAULT (unixepoch() * 1000),
    updated_at INTEGER NOT NULL DEFAULT (unixepoch() * 1000)
);

-- Hashing the same content at two paths is normal; lookup still needs to be cheap.
CREATE INDEX IF NOT EXISTS files_sha256_idx ON files (sha256);

CREATE TABLE IF NOT EXISTS jobs (
    id               INTEGER PRIMARY KEY,
    kind             TEXT    NOT NULL,
    file_id          INTEGER NOT NULL REFERENCES files (id) ON DELETE CASCADE,
    state            TEXT    NOT NULL DEFAULT 'queued'
                     CHECK (state IN ('queued', 'claimed', 'done', 'dead')),
    attempts         INTEGER NOT NULL DEFAULT 0,
    max_attempts     INTEGER NOT NULL DEFAULT 5,
    available_at     INTEGER NOT NULL DEFAULT (unixepoch() * 1000),
    lease_owner      TEXT,
    lease_expires_at INTEGER,
    last_error       TEXT,
    created_at       INTEGER NOT NULL DEFAULT (unixepoch() * 1000),
    updated_at       INTEGER NOT NULL DEFAULT (unixepoch() * 1000)
);

-- Idempotent enqueue: at most one live job per (kind, file). Finished and
-- dead-lettered jobs are kept as history and do not block a later enqueue.
CREATE UNIQUE INDEX IF NOT EXISTS jobs_live_unique
    ON jobs (kind, file_id)
    WHERE state IN ('queued', 'claimed');

-- Claim query: pick the next due queued job, oldest first.
CREATE INDEX IF NOT EXISTS jobs_claim_idx ON jobs (state, available_at, id);

-- Lease expiry sweep for crashed workers.
CREATE INDEX IF NOT EXISTS jobs_lease_idx ON jobs (state, lease_expires_at);

-- v2
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE VIRTUAL TABLE vectors USING vec0(
    embedding {{element}}[{{dimension}}] distance_metric=cosine
);

-- Virtual tables cannot participate in foreign key cascades.
CREATE TRIGGER files_delete_vector AFTER DELETE ON files BEGIN
    DELETE FROM vectors WHERE rowid = OLD.id;
END;

CREATE TRIGGER files_invalidate_vector AFTER UPDATE OF sha256 ON files
WHEN OLD.sha256 IS NOT NEW.sha256 BEGIN
    DELETE FROM vectors WHERE rowid = OLD.id;
END;
