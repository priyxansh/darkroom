package main

import (
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"

	"darkroom/artifacts"
	"darkroom/internal/store"
)

func TestPrintMatches(t *testing.T) {
	matches := []store.Match{{Rank: 1, Distance: 0.25, Path: "pink flower.jpg"}, {Rank: 2, Distance: 0.5, Path: "rose.jpg"}}
	for json, want := range map[bool]string{
		false: "1\t0.250000\tpink flower.jpg\n2\t0.500000\trose.jpg\n",
		true:  `[{"rank":1,"distance":0.25,"path":"pink flower.jpg"},{"rank":2,"distance":0.5,"path":"rose.jpg"}]` + "\n",
	} {
		var out strings.Builder
		if err := printMatches(&out, matches, json); err != nil || out.String() != want {
			t.Fatal(out.String(), err)
		}
	}
}

func TestSearchWithoutMatches(t *testing.T) {
	s, err := store.Open(filepath.Join(t.TempDir(), "index.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	query := [artifacts.Dimension]int8{1}
	for _, tc := range []struct {
		name    string
		vector  bool
		warning string
	}{
		{"empty", false, "No indexed photos. Run darkroom work to create embeddings.\n"},
		{"unmatched vector", true, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if tc.vector {
				data, err := json.Marshal(query)
				if err != nil {
					t.Fatal(err)
				}
				if _, err := s.DB().Exec("INSERT INTO vectors(rowid,embedding) VALUES(1,vec_int8(?))", string(data)); err != nil {
					t.Fatal(err)
				}
			}
			var out, stderr strings.Builder
			if err := searchAndPrint(t.Context(), s, query[:], 1, true, &out, &stderr); err != nil {
				t.Fatal(err)
			}
			if out.String() != "[]\n" || stderr.String() != tc.warning {
				t.Fatalf("stdout %q, stderr %q", out.String(), stderr.String())
			}
		})
	}
}
