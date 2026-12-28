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

	"darkroom/artifacts"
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

type stub func(string) ([]int8, error)

func (stub) Ready(context.Context) error                                { return nil }
func (f stub) Embed(_ context.Context, op, path string) ([]int8, error) { return f(path) }

func TestEmbedding(t *testing.T) {
	st, w := newWorkerTest(t)
	ctx := t.Context()
	enqueue(t, st, "good")
	enqueue(t, st, "bad")
	w.opts.Lease = 90 * time.Millisecond
	w.opts.Embedder = stub(func(path string) ([]int8, error) {
		if path == "bad" {
			return nil, errors.New("truncated JPEG")
		}
		time.Sleep(160 * time.Millisecond)
		var expires int64
		if err := st.DB().QueryRow("SELECT lease_expires_at FROM jobs WHERE state='claimed'").Scan(&expires); err != nil || expires <= time.Now().UnixMilli() {
			t.Errorf("lease expired: %v", err)
		}
		v := make([]int8, artifacts.Dimension)
		v[0] = 42
		return v, nil
	})
	for _, want := range []result{resultDone, resultRetried} {
		job, ok, err := st.ClaimJob(ctx, w.owner, w.opts.Lease)
		if !ok || err != nil {
			t.Fatal(err)
		}
		if got := w.execute(ctx, job); got != want {
			t.Fatalf("got %v want %v", got, want)
		}
	}
	var n int
	for _, query := range []string{
		"SELECT count(*) FROM jobs JOIN vectors ON vectors.rowid=jobs.file_id WHERE state='done'",
		"SELECT count(*) FROM jobs WHERE state='queued' AND last_error='truncated JPEG'",
	} {
		if err := st.DB().QueryRow(query).Scan(&n); err != nil || n != 1 {
			t.Fatal(query, n, err)
		}
	}
}

func TestBlockedShutdown(t *testing.T) {
	st, w := newWorkerTest(t)
	enqueue(t, st, "locked")
	ctx, cancel := context.WithCancel(t.Context())
	w.opts.Embedder = stub(func(string) ([]int8, error) {
		tx, err := st.DB().Begin()
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { tx.Rollback() })
		cancel()
		return make([]int8, artifacts.Dimension), nil
	})
	start := time.Now()
	sum, err := w.Run(ctx)
	if err != nil || sum.WriteFailed != 1 || sum.Dropped != 0 || time.Since(start) > 6*time.Second {
		t.Fatal(sum, err, time.Since(start))
	}
}

func TestResultWriteWaitsForSQLiteLock(t *testing.T) {
	st, w := newWorkerTest(t)
	ctx := t.Context()
	id := enqueue(t, st, "photo")
	job, ok, err := st.ClaimJob(ctx, w.owner, w.opts.Lease)
	if err != nil || !ok {
		t.Fatalf("claim: ok=%v err=%v", ok, err)
	}
	w.opts.Embedder = stub(func(string) ([]int8, error) {
		v := [artifacts.Dimension]int8{1}
		return v[:], nil
	})
	// The store uses BEGIN IMMEDIATE, so this transaction holds the write lock.
	lock, err := st.DB().BeginTx(ctx, nil)
	if err != nil {
		t.Fatal(err)
	}
	released := make(chan error, 1)
	time.AfterFunc(1500*time.Millisecond, func() { released <- lock.Rollback() })
	got := w.execute(ctx, job)
	if err := <-released; err != nil {
		t.Fatal(err)
	}
	if got != resultDone {
		t.Fatalf("result = %v, want resultDone", got)
	}
	if state, _ := jobRow(t, st, id); state != "done" {
		t.Fatalf("state = %s", state)
	}
	if count, err := st.VectorCount(ctx); err != nil || count != 1 {
		t.Fatal(count, err)
	}
}
