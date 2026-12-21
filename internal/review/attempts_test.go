package review

import (
	"context"
	"path/filepath"
	"testing"
	"time"

	"darkroom/internal/store"
	"darkroom/internal/worker"
)

// ClaimJob never incremented attempts and only FailJob did, so a job whose
// worker panicked or outlived its lease came back with attempts=0 and could be
// reclaimed forever.
func TestCrashingJobIsDeadLettered(t *testing.T) {
	dir := t.TempDir()
	root := filepath.Join(dir, "photos")
	path := filepath.Join(root, "a.jpg")
	writeImage(t, path, "jpeg bytes")

	st := openStore(t)
	scanOnce(t, st, root)

	ctx := context.Background()
	claims := 0
	for i := 0; i < 20; i++ {
		// A worker that claims and then dies: the lease is already expired, and
		// FailJob is never reached.
		_, ok, err := st.ClaimJob(ctx, "crashy", -time.Second)
		if err != nil {
			t.Fatalf("claim: %v", err)
		}
		if !ok {
			break
		}
		claims++
	}

	state, attempts, _ := jobFor(t, st, path)
	if claims > 5 {
		t.Fatalf("claimed %d times, want at most 5 (max_attempts)", claims)
	}
	if state != "dead" {
		t.Fatalf("state = %q after %d crashed claims (attempts %d), want dead", state, claims, attempts)
	}
}

// There was no recover anywhere in execute, so one panicking handler took the
// whole worker process down and the job was never accounted for.
func TestHandlerPanicIsContained(t *testing.T) {
	dir := t.TempDir()
	root := filepath.Join(dir, "photos")
	path := filepath.Join(root, "a.jpg")
	writeImage(t, path, "jpeg bytes")

	st := openStore(t)
	scanOnce(t, st, root)

	w := worker.New(st, "review", worker.Options{
		Poll:        time.Millisecond,
		Lease:       time.Minute,
		BackoffBase: time.Millisecond,
		BackoffMax:  time.Millisecond,
		Logger:      quietLogger(),
		Handler: func(ctx context.Context, job store.Job) error {
			panic("corrupt HEIC")
		},
	})

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		_, _ = w.Run(ctx)
		close(done)
	}()

	state := waitForJob(t, st, path, "dead")
	if state != "dead" {
		t.Fatalf("state = %q, want dead", state)
	}
	if _, attempts, _ := jobFor(t, st, path); attempts != 5 {
		t.Fatalf("attempts = %d after five panics, want 5", attempts)
	}

	cancel()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("worker did not stop")
	}
}
