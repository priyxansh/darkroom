package worker

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"log/slog"
	"os"
	"runtime/debug"
	"time"

	"darkroom/internal/store"
)

// Defaults for the loop and the retry schedule.
const (
	DefaultPoll        = 250 * time.Millisecond
	DefaultLease       = 60 * time.Second
	FakeJobDuration    = 100 * time.Millisecond
	DefaultBackoffBase = time.Second
	DefaultBackoffMax  = time.Minute
	// DefaultGrace bounds a single handler run. It is also the shutdown
	// grace: a job already in flight when the loop is cancelled gets at most
	// this long before its context is cancelled.
	DefaultGrace = 30 * time.Second
)

// Options configures a Worker. Zero values fall back to the defaults above.
type Options struct {
	Poll        time.Duration
	Lease       time.Duration
	BackoffBase time.Duration
	BackoffMax  time.Duration
	Grace       time.Duration
	Logger      *slog.Logger
	// Handler runs the job body. When nil the fake body is used: sleep
	// FakeJobDuration and report success.
	Handler func(context.Context, store.Job) error
}

// Summary counts what one Run did.
type Summary struct {
	Done    int
	Failed  int
	Dead    int
	Dropped int
}

// Worker claims jobs one at a time and finishes them.
type Worker struct {
	store *store.Store
	owner string
	opts  Options
	log   *slog.Logger
}

// New returns a Worker claiming under owner. An empty owner is generated.
func New(st *store.Store, owner string, opts Options) *Worker {
	if owner == "" {
		owner = NewOwner()
	}
	if opts.Poll <= 0 {
		opts.Poll = DefaultPoll
	}
	if opts.Lease <= 0 {
		opts.Lease = DefaultLease
	}
	if opts.BackoffBase <= 0 {
		opts.BackoffBase = DefaultBackoffBase
	}
	if opts.BackoffMax <= 0 {
		opts.BackoffMax = DefaultBackoffMax
	}
	if opts.Grace <= 0 {
		opts.Grace = DefaultGrace
	}
	if opts.Logger == nil {
		opts.Logger = slog.Default()
	}
	if opts.Handler == nil {
		opts.Handler = fakeHandler
	}
	return &Worker{store: st, owner: owner, opts: opts, log: opts.Logger.With("worker", owner)}
}

// Owner reports the identity this worker stamps on its leases.
func (w *Worker) Owner() string { return w.owner }

// Run claims and finishes jobs until ctx is cancelled. Cancellation stops new
// claims; the job in flight is finished and written before Run returns.
func (w *Worker) Run(ctx context.Context) (Summary, error) {
	var sum Summary

	w.log.Info("worker started",
		"poll", w.opts.Poll, "lease", w.opts.Lease,
		"backoff_base", w.opts.BackoffBase, "backoff_max", w.opts.BackoffMax)

	for {
		if ctx.Err() != nil {
			return sum, nil
		}

		job, ok, err := w.store.ClaimJob(ctx, w.owner, w.opts.Lease)
		if err != nil {
			if ctx.Err() != nil {
				return sum, nil
			}
			w.log.Error("claim failed", "error", err)
			if !sleep(ctx, w.opts.Poll) {
				return sum, nil
			}
			continue
		}
		if !ok {
			if !sleep(ctx, w.opts.Poll) {
				return sum, nil
			}
			continue
		}

		switch w.execute(ctx, job) {
		case resultDone:
			sum.Done++
		case resultRetried:
			sum.Failed++
		case resultDead:
			sum.Failed++
			sum.Dead++
		case resultDropped:
			sum.Dropped++
		}
		if n := sum.Done + sum.Failed + sum.Dropped; n > 0 && n%50 == 0 {
			w.log.Info("progress", "done", sum.Done, "failed", sum.Failed, "dead", sum.Dead, "dropped", sum.Dropped)
		}
	}
}

type result int

const (
	resultDone result = iota
	resultRetried
	resultDead
	resultDropped
)

// execute runs the job body and records the outcome. The handler runs on a
// context that survives cancellation of the run context, so an in-flight job is
// not cut off mid-write by Ctrl-C, but that context carries the grace deadline:
// shutdown waits at most Grace for the job to finish. The writes that record the
// outcome are not cancellable at all, so the attempt always leaves a trace.
func (w *Worker) execute(ctx context.Context, job store.Job) result {
	runCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), w.opts.Grace)
	defer cancel()

	writeCtx := context.WithoutCancel(ctx)
	started := time.Now()

	if err := w.invoke(runCtx, job); err != nil {
		delay := w.backoff(job.Attempts)
		state, ok, ferr := w.store.FailJob(writeCtx, job.ID, w.owner, time.Now().Add(delay).UnixMilli(), err.Error())
		if ferr != nil {
			w.log.Error("record failure", "job", job.ID, "error", ferr)
			return resultDropped
		}
		if !ok {
			w.log.Debug("dropped stale failure update", "job", job.ID)
			return resultDropped
		}
		if state == "dead" {
			w.log.Error("job dead-lettered", "job", job.ID, "kind", job.Kind, "file", job.FileID,
				"attempts", job.Attempts, "error", err)
			return resultDead
		}
		w.log.Warn("job failed, will retry", "job", job.ID, "kind", job.Kind, "file", job.FileID,
			"attempt", job.Attempts, "retry_in", delay, "error", err)
		return resultRetried
	}

	ok, err := w.store.CompleteJob(writeCtx, job.ID, w.owner)
	if err != nil {
		w.log.Error("record completion", "job", job.ID, "error", err)
		return resultDropped
	}
	if !ok {
		w.log.Debug("dropped stale completion", "job", job.ID)
		return resultDropped
	}
	w.log.Debug("job done", "job", job.ID, "kind", job.Kind, "file", job.FileID,
		"took", time.Since(started).Round(time.Millisecond))
	return resultDone
}

// invoke runs the handler, turning a panic into an ordinary error so one bad
// job fails and retries instead of taking the worker down with it.
func (w *Worker) invoke(ctx context.Context, job store.Job) (err error) {
	defer func() {
		if p := recover(); p != nil {
			w.log.Error("handler panicked", "job", job.ID, "kind", job.Kind, "file", job.FileID,
				"panic", p, "stack", string(debug.Stack()))
			err = fmt.Errorf("handler panic: %v", p)
		}
	}()
	return w.opts.Handler(ctx, job)
}

// backoff returns the wait before attempt n (1-based), doubling each time.
func (w *Worker) backoff(attempt int) time.Duration {
	if attempt < 1 {
		attempt = 1
	}
	d := w.opts.BackoffBase
	for i := 1; i < attempt && d < w.opts.BackoffMax; i++ {
		d *= 2
	}
	if d > w.opts.BackoffMax {
		d = w.opts.BackoffMax
	}
	return d
}

func fakeHandler(context.Context, store.Job) error {
	time.Sleep(FakeJobDuration)
	return nil
}

func sleep(ctx context.Context, d time.Duration) bool {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return false
	case <-t.C:
		return true
	}
}

// NewOwner returns a lease owner unique to this process and run.
func NewOwner() string {
	host, err := os.Hostname()
	if err != nil || host == "" {
		host = "host"
	}
	b := make([]byte, 4)
	if _, err := rand.Read(b); err != nil {
		return fmt.Sprintf("%s:%d", host, os.Getpid())
	}
	return fmt.Sprintf("%s:%d:%s", host, os.Getpid(), hex.EncodeToString(b))
}
