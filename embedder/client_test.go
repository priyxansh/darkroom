package embedder

import (
	"context"
	"encoding/json"
	"fmt"
	"image"
	"image/png"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	"darkroom/artifacts"
)

func TestProtocol(t *testing.T) {
	if os.Getenv("STUB_EMBEDDER") == "1" {
		fmt.Println(`{"id":0,"ready":true}`)
		in := json.NewDecoder(os.Stdin)
		for {
			var req struct {
				ID   int64
				Path string
			}
			if in.Decode(&req) != nil {
				os.Exit(0)
			}
			switch req.Path {
			case "bad":
				fmt.Printf("{\"id\":%d,\"error\":\"broken image\"}\n", req.ID)
			case "hang":
				time.Sleep(time.Minute)
			case "exit":
				os.Exit(1)
			default:
				json.NewEncoder(os.Stdout).Encode(response{ID: req.ID, Vector: stubVector()})
			}
		}
	}
	c := &Client{command: func() *exec.Cmd {
		cmd := exec.Command(os.Args[0], "-test.run=^TestProtocol$")
		cmd.Env = append(os.Environ(), "STUB_EMBEDDER=1")
		return cmd
	}}
	defer c.Close()
	ctx := t.Context()
	for _, path := range []string{"bad", "good", "exit", "good", "hang", "good"} {
		if err := c.Ready(ctx); err != nil {
			t.Fatal(err)
		}
		run, cancel := context.WithTimeout(ctx, 200*time.Millisecond)
		v, err := c.Embed(run, Image, path)
		cancel()
		if path == "good" {
			if err != nil || v[0] != -12 {
				t.Fatal(v, err)
			}
		} else if err == nil || path == "bad" && (err.Error() != "broken image" || c.cmd == nil) {
			t.Fatal(path, err)
		}
	}
}
func stubVector() []int8 { v := make([]int8, artifacts.Dimension); v[0] = -12; return v }

func TestRealImage(t *testing.T) {
	dir := os.Getenv("DARKROOM_MODELS")
	if dir == "" {
		t.Skip("set DARKROOM_MODELS to run inference")
	}
	c := New(dir, Image)
	defer c.Close()
	if err := c.Ready(t.Context()); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "test.png")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err = png.Encode(f, image.NewRGBA(image.Rect(0, 0, 321, 207))); err != nil {
		t.Fatal(err)
	}
	f.Close()
	v, err := c.Embed(t.Context(), Image, path)
	if err != nil || len(v) != artifacts.Dimension {
		t.Fatal(len(v), err)
	}
	for _, x := range v {
		if x != 0 {
			return
		}
	}
	t.Fatal("zero embedding")
}
