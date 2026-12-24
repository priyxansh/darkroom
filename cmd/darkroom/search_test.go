package main

import (
	"strings"
	"testing"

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
