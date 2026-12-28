package store

import (
	"testing"
	"time"

	"darkroom/artifacts"
)

func TestCosineOrder(t *testing.T) {
	s := newTestStore(t)
	ctx := t.Context()
	for path, v := range map[string][artifacts.Dimension]int8{"opposite": {-1}, "close": {1, 1}, "best": {120}} {
		enqueueOne(t, s, path)
		j, ok, err := s.ClaimJob(ctx, "worker", time.Minute)
		if !ok || err != nil {
			t.Fatal(err)
		}
		if ok, err := s.CompleteEmbedding(ctx, j.ID, "worker", v[:]); !ok || err != nil {
			t.Fatal(err)
		}
	}
	query := [artifacts.Dimension]int8{1}
	got, err := s.Search(ctx, query[:], 2)
	if err != nil || len(got) != 2 || got[0].Path != "best" || got[1].Path != "close" || got[0].Distance != 0 || got[1].Rank != 2 {
		t.Fatal(got, err)
	}
}

func TestVectorCountWithoutMatches(t *testing.T) {
	s := newTestStore(t)
	ctx := t.Context()
	query := [artifacts.Dimension]int8{1}
	for _, want := range []int64{0, 1} {
		if want == 1 {
			// A vector without a file is excluded by the search join.
			data, err := vectorJSON(query[:])
			if err != nil {
				t.Fatal(err)
			}
			if _, err := s.db.Exec("INSERT INTO vectors(rowid,embedding) VALUES(1,vec_int8(?))", data); err != nil {
				t.Fatal(err)
			}
		}
		if matches, err := s.Search(ctx, query[:], 1); err != nil || len(matches) != 0 {
			t.Fatal(matches, err)
		}
		if got, err := s.VectorCount(ctx); err != nil || got != want {
			t.Fatalf("count = %d, want %d, err = %v", got, want, err)
		}
	}
}
