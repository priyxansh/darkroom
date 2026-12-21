package review

import (
	"context"
	"errors"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"

	"darkroom/internal/store"
	"darkroom/internal/worker"
)

// The handler used to run on context.WithoutCancel(context.Background()), so no
// handler could ever observe a cancellation or a deadline.
func TestHandlerContextIsBounded(t *testing.T) {
	dir := t.TempDir()
	root := filepath.Join(dir, "photos")
	path := filepath.Join(root, "a.jpg")
	writeImage(t, path, "jpeg bytes")

	st := openStore(t)
	scanOnce(t, st, root)

	var bounded atomic.Bool
	w := worker.New(st, "review", worker.Options{
		Poll:        time.Millisecond,
		Lease:       time.Minute,
		BackoffBase: time.Millisecond,
		BackoffMax:  time.Millisecond,
		Logger:      quietLogger(),
		Handler: func(ctx context.Context, job store.Job) error {
			_, ok := ctx.Deadline()
			bounded.Store(ok)
			if !ok {
				return errors.New("handler context has no deadline")
			}
			return nil
		},
	})

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go func() { _, _ = w.Run(ctx) }()

	state := waitForJob(t, st, path, "done", "dead")
	if !bounded.Load() {
		t.Fatalf("handler ran on a context with no deadline (job ended %q): nothing bounds a running job", state)
	}
	if state != "done" {
		t.Fatalf("job ended %q, want done", state)
	}
}

// A job already running when the loop is cancelled gets the grace period to
// finish, and its outcome is still recorded.
func TestCancelStopsInFlightJob(t *testing.T) {
	dir := t.TempDir()
	root := filepath.Join(dir, "photos")
	path := filepath.Join(root, "a.jpg")
	writeImage(t, path, "jpeg bytes")

	st := openStore(t)
	scanOnce(t, st, root)

	started := make(chan struct{})
	var sawCancel atomic.Bool
	w := worker.New(st, "review", worker.Options{
		Poll:        time.Millisecond,
		Lease:       time.Minute,
		BackoffBase: time.Millisecond,
		BackoffMax:  time.Millisecond,
		Grace:       150 * time.Millisecond,
		Logger:      quietLogger(),
		Handler: func(ctx context.Context, job store.Job) error {
			close(started)
			<-ctx.Done()
			sawCancel.Store(true)
			return ctx.Err()
		},
	})

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() {
		_, err := w.Run(ctx)
		done <- err
	}()

	<-started
	cancel()

	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("Run did not return within 5s of cancellation: the handler never saw a cancelled context")
	}
	if !sawCancel.Load() {
		t.Fatal("handler context was never cancelled")
	}
	if state, _, _ := jobFor(t, st, path); state == "claimed" {
		t.Fatalf("job left %q after shutdown, want the attempt recorded", state)
	}
}
