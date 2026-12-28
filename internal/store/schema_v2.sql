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
