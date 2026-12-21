package worker

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"

	"darkroom/internal/store"
)

func newWorkerTest(t *testing.T) (*store.Store, *Worker) {
	t.Helper()
	st, err := store.Open(filepath.Join(t.TempDir(), "darkroom.db"))
	if err != nil {
		t.Fatalf("open store: %v", err)
	}
	t.Cleanup(func() { _ = st.Close() })

	w := New(st, "test-worker", Options{
		Poll:        time.Millisecond,
		Lease:       time.Minute,
		BackoffBase: time.Millisecond,
		BackoffMax:  time.Millisecond,
		Logger:      slog.New(slog.NewTextHandler(io.Discard, nil)),
	})
	return st, w
}

func enqueue(t *testing.T, st *store.Store, path string) int64 {
	t.Helper()
	id, _, err := st.RecordFileAndEnqueue(context.Background(), store.FileRecord{
		Path: path, SizeBytes: 1, MTimeNS: 1, SHA256: "sha",
	}, store.JobKindEmbed, false)
	if err != nil {
		t.Fatalf("enqueue: %v", err)
	}
	return id
}

func jobRow(t *testing.T, st *store.Store, fileID int64) (state string, attempts int) {
	t.Helper()
	if err := st.DB().QueryRow(`SELECT state, attempts FROM jobs WHERE file_id = ?`, fileID).
		Scan(&state, &attempts); err != nil {
		t.Fatalf("read job: %v", err)
	}
	return state, attempts
}

func TestWorkerFinishesInFlightJobOnCancel(t *testing.T) {
	st, w := newWorkerTest(t)
	fileID := enqueue(t, st, "/photos/a.jpg")

	started := make(chan struct{})
	w.opts.Handler = func(ctx context.Context, job store.Job) error {
		close(started)
		time.Sleep(80 * time.Millisecond)
		return nil
	}

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan Summary, 1)
	go func() {
		sum, err := w.Run(ctx)
		if err != nil {
			t.Errorf("run: %v", err)
		}
		done <- sum
	}()

	<-started
	cancel()

	select {
	case sum := <-done:
		if sum.Done != 1 {
			t.Fatalf("summary = %+v, want 1 done", sum)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Run did not return after cancellation")
	}

	if state, _ := jobRow(t, st, fileID); state != "done" {
		t.Fatalf("state = %q, want done", state)
	}
}

func TestWorkerStopsClaimingAfterCancel(t *testing.T) {
	st, w := newWorkerTest(t)
	for i := 0; i < 5; i++ {
		enqueue(t, st, filepath.Join("/photos", string(rune('a'+i))+".jpg"))
	}

	var calls atomic.Int32
	w.opts.Handler = func(ctx context.Context, job store.Job) error {
		calls.Add(1)
		return nil
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel() // already cancelled: the loop must not claim anything

	sum, err := w.Run(ctx)
	if err != nil {
		t.Fatalf("run: %v", err)
	}
	if calls.Load() != 0 || sum.Done != 0 {
		t.Fatalf("calls=%d done=%d, want 0", calls.Load(), sum.Done)
	}

	var queued int
	if err := st.DB().QueryRow(`SELECT COUNT(*) FROM jobs WHERE state = 'queued'`).Scan(&queued); err != nil {
		t.Fatalf("count: %v", err)
	}
	if queued != 5 {
		t.Fatalf("queued = %d, want 5 untouched", queued)
	}
}

func TestWorkerRetriesThenSucceeds(t *testing.T) {
	st, w := newWorkerTest(t)
	fileID := enqueue(t, st, "/photos/a.jpg")

	var calls atomic.Int32
	w.opts.Handler = func(ctx context.Context, job store.Job) error {
		if calls.Add(1) < 3 {
			return errors.New("transient")
		}
		return nil
	}

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan Summary, 1)
	go func() {
		sum, _ := w.Run(ctx)
		done <- sum
	}()

	deadline := time.After(5 * time.Second)
	for {
		state, attempts := jobRow(t, st, fileID)
		if state == "done" {
			if attempts != 3 {
				t.Fatalf("attempts = %d, want 3 (two failures and the success)", attempts)
			}
			break
		}
		select {
		case <-deadline:
			t.Fatalf("job never completed, state=%q attempts=%d", state, attempts)
		case <-time.After(5 * time.Millisecond):
		}
	}
	cancel()
	<-done
}

func TestWorkerDeadLettersAfterFiveFailures(t *testing.T) {
	st, w := newWorkerTest(t)
	fileID := enqueue(t, st, "/photos/a.jpg")
	w.opts.Handler = func(ctx context.Context, job store.Job) error {
		return errors.New("always")
	}

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan Summary, 1)
	go func() {
		sum, _ := w.Run(ctx)
		done <- sum
	}()

	deadline := time.After(5 * time.Second)
	for {
		state, attempts := jobRow(t, st, fileID)
		if state == "dead" {
			if attempts != 5 {
				t.Fatalf("attempts = %d, want 5", attempts)
			}
			break
		}
		select {
		case <-deadline:
			t.Fatalf("job never dead-lettered, state=%q attempts=%d", state, attempts)
		case <-time.After(5 * time.Millisecond):
		}
	}
	cancel()
	sum := <-done
	if sum.Dead != 1 {
		t.Fatalf("summary = %+v, want 1 dead", sum)
	}
}
