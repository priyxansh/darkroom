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

	"darkroom/embedder"
	"darkroom/internal/store"
)

// Defaults for the loop and the retry schedule.
const (
	DefaultPoll  = 250 * time.Millisecond
	DefaultLease = 60 * time.Second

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
	Embedder    interface {
		Ready(context.Context) error
		Embed(context.Context, string, string) ([]int8, error)
	}
	Handler func(context.Context, store.Job) error
}

// Summary counts what one Run did.
type Summary struct {
	Done        int
	Failed      int
	Dead        int
	Dropped     int
	WriteFailed int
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

		if w.opts.Handler == nil {
			if w.opts.Embedder == nil {
				return sum, fmt.Errorf("worker requires an embedder")
			}
			if err := w.opts.Embedder.Ready(ctx); err != nil {
				if ctx.Err() != nil {
					return sum, nil
				}
				return sum, err
			}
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
		case resultWriteFailed:
			sum.WriteFailed++
		case resultDropped:
			sum.Dropped++
		}
		if n := sum.Done + sum.Failed + sum.Dropped + sum.WriteFailed; n > 0 && n%50 == 0 {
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
	resultWriteFailed
)

// Let an in-flight request finish on shutdown, with a separate budget for persistence.
func (w *Worker) execute(ctx context.Context, job store.Job) result {
	runCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), w.opts.Grace)
	defer cancel()

	started := time.Now()

	renewed := make(chan struct{})
	go func() {
		defer close(renewed)
		ticker := time.NewTicker(max(time.Millisecond, w.opts.Lease/3))
		defer ticker.Stop()
		for {
			select {
			case <-runCtx.Done():
				return
			case <-ticker.C:
				if err := w.store.RenewLease(runCtx, job.ID, w.owner, w.opts.Lease); err != nil && runCtx.Err() == nil {
					w.log.Warn("renew lease", "error", err)
				}
			}
		}
	}()
	vector, err := w.invoke(runCtx, job)
	cancel()
	<-renewed
	// Match the five-second SQLite busy_timeout configured in store.Open.
	writeCtx, finish := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
	defer finish()
	if err != nil {
		delay := w.backoff(job.Attempts)
		state, ok, ferr := w.store.FailJob(writeCtx, job.ID, w.owner, time.Now().Add(delay).UnixMilli(), err.Error())
		if ferr != nil {
			w.log.Error("record failure", "job", job.ID, "error", ferr)
			return resultWriteFailed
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

	var ok bool
	if w.opts.Handler != nil {
		ok, err = w.store.CompleteJob(writeCtx, job.ID, w.owner)
	} else {
		ok, err = w.store.CompleteEmbedding(writeCtx, job.ID, w.owner, vector)
	}
	if err != nil {
		w.log.Error("record completion", "job", job.ID, "error", err)
		return resultWriteFailed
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
func (w *Worker) invoke(ctx context.Context, job store.Job) (vector []int8, err error) {
	defer func() {
		if p := recover(); p != nil {
			w.log.Error("handler panicked", "job", job.ID, "kind", job.Kind, "file", job.FileID,
				"panic", p, "stack", string(debug.Stack()))
			err = fmt.Errorf("handler panic: %v", p)
		}
	}()
	if w.opts.Handler != nil {
		return nil, w.opts.Handler(ctx, job)
	}
	if job.Kind != store.JobKindEmbed {
		return nil, fmt.Errorf("unsupported job kind %q", job.Kind)
	}
	path, err := w.store.FilePath(ctx, job.FileID)
	if err != nil {
		return nil, err
	}
	return w.opts.Embedder.Embed(ctx, embedder.Image, path)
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
