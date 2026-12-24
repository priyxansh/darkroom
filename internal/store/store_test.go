package store

import (
	"database/sql"
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"darkroom/artifacts"
)

func TestOpenTwiceKeepsOneSchemaVersion(t *testing.T) {
	path := filepath.Join(t.TempDir(), "darkroom.db")

	first, err := Open(path)
	if err != nil {
		t.Fatalf("first Open: %v", err)
	}
	if err := first.Close(); err != nil {
		t.Fatalf("first Close: %v", err)
	}

	second, err := Open(path)
	if err != nil {
		t.Fatalf("second Open: %v", err)
	}
	defer second.Close()

	var rows int
	if err := second.DB().QueryRow(`SELECT COUNT(*) FROM schema_version`).Scan(&rows); err != nil {
		t.Fatalf("count schema_version: %v", err)
	}
	if rows != 1 {
		t.Fatalf("schema_version rows = %d, want 1", rows)
	}
}

func TestIndexUpgrade(t *testing.T) {
	for _, legacy := range []bool{false, true} {
		path := filepath.Join(t.TempDir(), "index.db")
		if legacy {
			db, err := sql.Open("sqlite", path)
			if err != nil {
				t.Fatal(err)
			}
			base, _, _ := strings.Cut(schemaSQL, "-- v2")
			if _, err = db.Exec(base + `INSERT INTO schema_version(version) VALUES(1);
 INSERT INTO files(path,size_bytes,mtime_ns) VALUES('a',1,2);
 INSERT INTO jobs(kind,file_id,state) VALUES('embed',1,'done');`); err != nil {
				t.Fatal(err)
			}
			db.Close()
		}
		st, err := Open(path)
		if err != nil {
			t.Fatal(err)
		}
		defer st.Close()
		var version int
		if err := st.db.QueryRow("SELECT version FROM schema_version").Scan(&version); err != nil || version != 2 {
			t.Fatal(version, err)
		}
		if !legacy {
			continue
		}
		var pathName string
		if err := st.db.QueryRow("SELECT path FROM files JOIN jobs ON files.id=jobs.file_id WHERE jobs.id=1 AND state='done'").Scan(&pathName); err != nil || pathName != "a" {
			t.Fatal(pathName, err)
		}
		v, _ := json.Marshal([artifacts.Dimension]int8{1})
		if _, err := st.db.Exec("INSERT INTO vectors(rowid,embedding) VALUES(1,vec_int8(?))", string(v)); err != nil {
			t.Fatal(err)
		}
		if _, err := st.db.Exec("DELETE FROM files"); err != nil {
			t.Fatal(err)
		}
		var n int
		if err := st.db.QueryRow("SELECT count(*) FROM vectors").Scan(&n); err != nil || n != 0 {
			t.Fatal(n, err)
		}
	}
}

func TestEmbeddingOwnershipAndRollback(t *testing.T) {
	s := newTestStore(t)
	ctx := t.Context()
	enqueueOne(t, s, "photo")
	j, ok, err := s.ClaimJob(ctx, "owner", time.Minute)
	if !ok || err != nil {
		t.Fatal(err)
	}
	v := make([]int8, artifacts.Dimension)
	v[0] = 1
	if ok, err := s.CompleteEmbedding(ctx, j.ID, "stale", v); ok || err != nil {
		t.Fatal(ok, err)
	}
	var n int
	if err := s.db.QueryRow("SELECT count(*) FROM vectors").Scan(&n); err != nil || n != 0 {
		t.Fatal(n, err)
	}
	if _, err := s.db.Exec("DROP TABLE vectors"); err != nil {
		t.Fatal(err)
	}
	if ok, err := s.CompleteEmbedding(ctx, j.ID, "owner", v); ok || err == nil {
		t.Fatal(ok, err)
	}
	if state, _ := jobState(t, s, j.ID); state != "claimed" {
		t.Fatal(state)
	}
}
