package embedder

import (
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"

	"darkroom/artifacts"
)

//go:embed main.py
var script string

const (
	Image = "embed_image"
	Text  = "embed_text"
)

// Client serves one caller at a time so a deadline can discard both pipes.
type Client struct {
	command func() *exec.Cmd
	cmd     *exec.Cmd
	stdin   io.WriteCloser
	out     *json.Decoder
	id      int64
}

func New(dir, op string) *Client {
	return &Client{command: func() *exec.Cmd {
		return exec.Command("python3", "-c", script, artifacts.Preprocess, filepath.Join(dir, artifacts.Image), filepath.Join(dir, artifacts.Text), op)
	}}
}

type response struct {
	ID     int64
	Ready  bool
	Error  string
	Vector []int8
}

func (c *Client) Ready(ctx context.Context) error {
	if c.cmd != nil {
		return nil
	}
	cmd := c.command()
	cmd.Stderr = os.Stderr
	in, err := cmd.StdinPipe()
	if err != nil {
		return err
	}
	out, err := cmd.StdoutPipe()
	if err != nil {
		in.Close()
		return err
	}
	if err = cmd.Start(); err != nil {
		in.Close()
		out.Close()
		return err
	}
	c.cmd, c.stdin, c.out = cmd, in, json.NewDecoder(out)
	r, err := c.exchange(ctx, nil, 0)
	if err != nil || !r.Ready {
		c.Close()
		if err == nil {
			err = errors.New("missing ready handshake")
		}
		return fmt.Errorf("start embedder: %w", err)
	}
	return nil
}

func (c *Client) Close() {
	if c.cmd != nil {
		c.cmd.Process.Kill()
		c.stdin.Close()
		c.cmd.Wait()
		c.cmd = nil
	}
}

func (c *Client) exchange(ctx context.Context, req any, id int64) (response, error) {
	var r response
	proc := c.cmd.Process
	stop := context.AfterFunc(ctx, func() { proc.Kill() })
	var err error
	if req != nil {
		err = json.NewEncoder(c.stdin).Encode(req)
	}
	if err == nil {
		err = c.out.Decode(&r)
	}
	if !stop() {
		err = ctx.Err()
	}
	if err == nil && r.ID != id {
		err = fmt.Errorf("response id %d, expected %d", r.ID, id)
	}
	if err != nil {
		c.Close()
		return r, fmt.Errorf("embedder protocol: %w", err)
	}
	if r.Error != "" {
		return r, errors.New(r.Error)
	}
	return r, nil
}

func (c *Client) Embed(ctx context.Context, op, value string) ([]int8, error) {
	if c.cmd == nil {
		return nil, errors.New("embedder is not ready")
	}
	key := "path"
	if op == Text {
		key = "text"
	}
	c.id++
	r, err := c.exchange(ctx, map[string]any{"id": c.id, "op": op, key: value}, c.id)
	if err != nil {
		return nil, err
	}
	if len(r.Vector) != artifacts.Dimension {
		return nil, fmt.Errorf("unexpected embedding length %d", len(r.Vector))
	}
	return r.Vector, nil
}
