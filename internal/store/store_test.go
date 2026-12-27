package store

import (
	"database/sql"
	"encoding/json"
	"path/filepath"
	"strconv"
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

	assertV2Schema(t, second)
}

func assertV2Schema(t *testing.T, s *Store) {
	t.Helper()
	var rows, version int
	if err := s.db.QueryRow("SELECT count(*), max(version) FROM schema_version").Scan(&rows, &version); err != nil || rows != 1 || version != 2 {
		t.Fatalf("schema_version rows=%d version=%d err=%v", rows, version, err)
	}
	for name, kind := range map[string]string{
		"meta": "table", "vectors": "table",
		"files_delete_vector": "trigger", "files_invalidate_vector": "trigger",
	} {
		var got string
		if err := s.db.QueryRow("SELECT type FROM sqlite_schema WHERE name=?", name).Scan(&got); err != nil || got != kind {
			t.Fatalf("%s: type=%q want %q err=%v", name, got, kind, err)
		}
	}
	var fields int
	if err := s.db.QueryRow("SELECT count(*) FROM meta").Scan(&fields); err != nil || fields != 4 {
		t.Fatalf("metadata fields=%d err=%v", fields, err)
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
			if _, err = db.Exec(schemaSQL + `INSERT INTO schema_version(version) VALUES(1);
 INSERT INTO files(path,size_bytes,mtime_ns) VALUES('a',1,2),('b',1,2);
 INSERT INTO jobs(kind,file_id,state) VALUES('embed',1,'done'),('embed',2,'dead');`); err != nil {
				t.Fatal(err)
			}
			db.Close()
		}
		st, err := Open(path)
		if err != nil {
			t.Fatal(err)
		}
		defer st.Close()
		assertV2Schema(t, st)
		if !legacy {
			continue
		}
		for pathName, state := range map[string]string{"a": "done", "b": "dead"} {
			var history, queued int
			err := st.db.QueryRow(`SELECT count(*) FILTER (WHERE state=?), count(*) FILTER (WHERE state='queued')
 FROM files JOIN jobs ON files.id=jobs.file_id WHERE path=? AND kind='embed'`, state, pathName).Scan(&history, &queued)
			if err != nil || history != 1 || queued != 1 {
				t.Fatalf("%s: history=%d queued=%d err=%v", pathName, history, queued, err)
			}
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

func TestOpenFingerprint(t *testing.T) {
	for key, want := range map[string]string{
		"model": artifacts.Model, "dimension": strconv.Itoa(artifacts.Dimension),
		"element_type": artifacts.Element, "preprocessing_hash": artifacts.Hash(),
	} {
		t.Run(key, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "index.db")
			s, err := Open(path)
			if err != nil {
				t.Fatal(err)
			}
			defer s.Close()
			if _, err := s.db.Exec("DELETE FROM meta WHERE key=?", key); err != nil {
				t.Fatal(err)
			}
			repaired, err := Open(path)
			if err != nil {
				t.Fatal(err)
			}
			repaired.Close()
			var got string
			if err := s.db.QueryRow("SELECT value FROM meta WHERE key=?", key).Scan(&got); err != nil || got != want {
				t.Fatal(got, err)
			}
			if _, err := s.db.Exec("UPDATE meta SET value='changed' WHERE key=?", key); err != nil {
				t.Fatal(err)
			}
			reopened, err := Open(path)
			if err == nil {
				reopened.Close()
				t.Fatal("accepted changed fingerprint")
			}
			for _, part := range []string{key, "changed", want} {
				if !strings.Contains(err.Error(), part) {
					t.Fatalf("missing %q in %v", part, err)
				}
			}
			if err := s.db.QueryRow("SELECT value FROM meta WHERE key=?", key).Scan(&got); err != nil || got != "changed" {
				t.Fatal(got, err)
			}
		})
	}
}
