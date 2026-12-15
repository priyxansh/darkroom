package store

import (
	"context"
	"fmt"
	"path/filepath"
	"sync"
	"testing"
	"time"
)

func newTestStore(t *testing.T) *Store {
	t.Helper()
	st, err := Open(filepath.Join(t.TempDir(), "darkroom.db"))
	if err != nil {
		t.Fatalf("open store: %v", err)
	}
	t.Cleanup(func() { _ = st.Close() })
	return st
}

// enqueueOne records a file and returns its queued job.
func enqueueOne(t *testing.T, st *Store, path string) Job {
	t.Helper()
	ctx := context.Background()
	id, _, err := st.RecordFileAndEnqueue(ctx, FileRecord{
		Path: path, SizeBytes: 10, MTimeNS: 1, SHA256: "abc",
	}, JobKindEmbed, false)
	if err != nil {
		t.Fatalf("enqueue: %v", err)
	}

	var j Job
	err = st.DB().QueryRow(`
		SELECT id, kind, file_id, state, attempts, max_attempts, available_at
		FROM jobs WHERE file_id = ?`, id,
	).Scan(&j.ID, &j.Kind, &j.FileID, &j.State, &j.Attempts, &j.MaxAttempts, &j.AvailableAt)
	if err != nil {
		t.Fatalf("read job: %v", err)
	}
	return j
}

func jobState(t *testing.T, st *Store, id int64) (state string, attempts int) {
	t.Helper()
	if err := st.DB().QueryRow(`SELECT state, attempts FROM jobs WHERE id = ?`, id).
		Scan(&state, &attempts); err != nil {
		t.Fatalf("read job state: %v", err)
	}
	return state, attempts
}

func TestClaimMarksJobClaimed(t *testing.T) {
	st := newTestStore(t)
	ctx := context.Background()
	queued := enqueueOne(t, st, "/photos/a.jpg")

	job, ok, err := st.ClaimJob(ctx, "worker-a", time.Minute)
	if err != nil {
		t.Fatalf("claim: %v", err)
	}
	if !ok {
		t.Fatal("claim returned no job, want the queued one")
	}
	if job.ID != queued.ID {
		t.Fatalf("claimed job %d, want %d", job.ID, queued.ID)
	}
	if job.State != "claimed" {
		t.Fatalf("returned state = %q, want claimed", job.State)
	}
	if job.LeaseOwner == nil || *job.LeaseOwner != "worker-a" {
		t.Fatalf("lease owner = %v, want worker-a", job.LeaseOwner)
	}
	if job.LeaseExpiresAt == nil || *job.LeaseExpiresAt <= time.Now().UnixMilli() {
		t.Fatalf("lease expiry = %v, want a future timestamp", job.LeaseExpiresAt)
	}

	state, _ := jobState(t, st, queued.ID)
	if state != "claimed" {
		t.Fatalf("stored state = %q, want claimed", state)
	}
}

func TestSecondWorkerGetsNothing(t *testing.T) {
	st := newTestStore(t)
	ctx := context.Background()
	enqueueOne(t, st, "/photos/a.jpg")

	if _, ok, err := st.ClaimJob(ctx, "worker-a", time.Minute); err != nil || !ok {
		t.Fatalf("first claim: ok=%v err=%v", ok, err)
	}
	job, ok, err := st.ClaimJob(ctx, "worker-b", time.Minute)
	if err != nil {
		t.Fatalf("second claim: %v", err)
	}
	if ok {
		t.Fatalf("second worker claimed job %d, want nothing", job.ID)
	}
}

func TestExpiredLeaseIsClaimable(t *testing.T) {
	st := newTestStore(t)
	ctx := context.Background()
	queued := enqueueOne(t, st, "/photos/a.jpg")

	// A lease that is already in the past, as if the worker died.
	if _, ok, err := st.ClaimJob(ctx, "worker-a", -time.Second); err != nil || !ok {
		t.Fatalf("first claim: ok=%v err=%v", ok, err)
	}

	job, ok, err := st.ClaimJob(ctx, "worker-b", time.Minute)
	if err != nil {
		t.Fatalf("second claim: %v", err)
	}
	if !ok {
		t.Fatal("expired lease was not claimable")
	}
	if job.ID != queued.ID {
		t.Fatalf("claimed job %d, want %d", job.ID, queued.ID)
	}
	if job.LeaseOwner == nil || *job.LeaseOwner != "worker-b" {
		t.Fatalf("lease owner = %v, want worker-b", job.LeaseOwner)
	}
}

func TestClaimSkipsJobNotYetAvailable(t *testing.T) {
	st := newTestStore(t)
	ctx := context.Background()
	queued := enqueueOne(t, st, "/photos/a.jpg")
	if _, err := st.DB().Exec(`UPDATE jobs SET available_at = ? WHERE id = ?`,
		time.Now().Add(time.Hour).UnixMilli(), queued.ID); err != nil {
		t.Fatalf("delay job: %v", err)
	}

	if _, ok, err := st.ClaimJob(ctx, "worker-a", time.Minute); err != nil || ok {
		t.Fatalf("claim: ok=%v err=%v, want nothing before available_at", ok, err)
	}
}

func TestFailJobBumpsAttemptsAndBacksOff(t *testing.T) {
	st := newTestStore(t)
	ctx := context.Background()
	queued := enqueueOne(t, st, "/photos/a.jpg")
	if _, ok, err := st.ClaimJob(ctx, "worker-a", time.Minute); err != nil || !ok {
		t.Fatalf("claim: ok=%v err=%v", ok, err)
	}

	retryAt := time.Now().Add(4 * time.Second).UnixMilli()
	state, ok, err := st.FailJob(ctx, queued.ID, "worker-a", retryAt, "boom")
	if err != nil {
		t.Fatalf("fail: %v", err)
	}
	if !ok {
		t.Fatal("fail update did not apply")
	}
	if state != "queued" {
		t.Fatalf("state = %q, want queued", state)
	}

	var (
		storedState string
		attempts    int
		availableAt int64
		owner       *string
		expires     *int64
		lastError   *string
	)
	if err := st.DB().QueryRow(`
		SELECT state, attempts, available_at, lease_owner, lease_expires_at, last_error
		FROM jobs WHERE id = ?`, queued.ID,
	).Scan(&storedState, &attempts, &availableAt, &owner, &expires, &lastError); err != nil {
		t.Fatalf("read job: %v", err)
	}
	if storedState != "queued" || attempts != 1 {
		t.Fatalf("state=%q attempts=%d, want queued/1", storedState, attempts)
	}
	if availableAt != retryAt {
		t.Fatalf("available_at = %d, want %d", availableAt, retryAt)
	}
	if availableAt <= time.Now().UnixMilli() {
		t.Fatal("available_at was not pushed into the future")
	}
	if owner != nil || expires != nil {
		t.Fatalf("lease not cleared: owner=%v expires=%v", owner, expires)
	}
	if lastError == nil || *lastError != "boom" {
		t.Fatalf("last_error = %v, want boom", lastError)
	}
}

func TestFifthFailureLandsInDead(t *testing.T) {
	st := newTestStore(t)
	ctx := context.Background()
	queued := enqueueOne(t, st, "/photos/a.jpg")

	for attempt := 1; attempt <= 5; attempt++ {
		job, ok, err := st.ClaimJob(ctx, "worker-a", time.Minute)
		if err != nil {
			t.Fatalf("claim %d: %v", attempt, err)
		}
		if !ok {
			t.Fatalf("claim %d returned nothing", attempt)
		}
		state, ok, err := st.FailJob(ctx, job.ID, "worker-a", time.Now().UnixMilli(), "boom")
		if err != nil {
			t.Fatalf("fail %d: %v", attempt, err)
		}
		if !ok {
			t.Fatalf("fail %d did not apply", attempt)
		}

		stored, attempts := jobState(t, st, queued.ID)
		if attempts != attempt {
			t.Fatalf("after failure %d attempts = %d", attempt, attempts)
		}
		want := "queued"
		if attempt == 5 {
			want = "dead"
		}
		if stored != want || state != want {
			t.Fatalf("after failure %d state = %q (returned %q), want %q", attempt, stored, state, want)
		}
		if attempt < 5 {
			// Make it immediately runnable again.
			if _, err := st.DB().Exec(`UPDATE jobs SET available_at = 0 WHERE id = ?`, queued.ID); err != nil {
				t.Fatalf("release job: %v", err)
			}
		}
	}

	if _, ok, err := st.ClaimJob(ctx, "worker-a", time.Minute); err != nil || ok {
		t.Fatalf("dead job was claimed again: ok=%v err=%v", ok, err)
	}
}

func TestStaleWorkerCannotCompleteResetJob(t *testing.T) {
	st := newTestStore(t)
	ctx := context.Background()
	queued := enqueueOne(t, st, "/photos/a.jpg")
	if _, ok, err := st.ClaimJob(ctx, "worker-a", time.Minute); err != nil || !ok {
		t.Fatalf("claim: ok=%v err=%v", ok, err)
	}

	// A rescan resets the row underneath the worker.
	if _, err := st.DB().Exec(`
		UPDATE jobs SET state = 'queued', attempts = 0, lease_owner = NULL,
		                lease_expires_at = NULL WHERE id = ?`, queued.ID); err != nil {
		t.Fatalf("reset job: %v", err)
	}

	ok, err := st.CompleteJob(ctx, queued.ID, "worker-a")
	if err != nil {
		t.Fatalf("complete: %v", err)
	}
	if ok {
		t.Fatal("stale completion was applied, want it dropped")
	}
	if state, _ := jobState(t, st, queued.ID); state != "queued" {
		t.Fatalf("state = %q, want queued (untouched)", state)
	}

	if _, ok, err := st.FailJob(ctx, queued.ID, "worker-a", time.Now().UnixMilli(), "boom"); err != nil || ok {
		t.Fatalf("stale failure applied: ok=%v err=%v", ok, err)
	}
	if state, attempts := jobState(t, st, queued.ID); state != "queued" || attempts != 0 {
		t.Fatalf("state=%q attempts=%d, want queued/0 (untouched)", state, attempts)
	}
}

func TestConcurrentWorkersNeverShareAJob(t *testing.T) {
	dir := t.TempDir()
	dbPath := filepath.Join(dir, "darkroom.db")

	seed, err := Open(dbPath)
	if err != nil {
		t.Fatalf("open seed: %v", err)
	}
	const jobs = 40
	for i := 0; i < jobs; i++ {
		enqueueOne(t, seed, filepath.Join("/photos", fmt.Sprintf("%03d.jpg", i)))
	}
	if err := seed.Close(); err != nil {
		t.Fatalf("close seed: %v", err)
	}

	// Separate stores so the claims run on separate connection pools, the way
	// separate processes would.
	const workers = 6
	stores := make([]*Store, workers)
	for i := range stores {
		st, err := Open(dbPath)
		if err != nil {
			t.Fatalf("open worker %d: %v", i, err)
		}
		defer st.Close()
		stores[i] = st
	}

	type claim struct {
		jobID int64
		owner string
	}
	var (
		mu      sync.Mutex
		claimed []claim
		wg      sync.WaitGroup
	)
	for i, st := range stores {
		wg.Add(1)
		go func(i int, st *Store) {
			defer wg.Done()
			owner := fmt.Sprintf("worker-%d", i)
			for {
				job, ok, err := st.ClaimJob(context.Background(), owner, time.Minute)
				if err != nil {
					t.Errorf("%s claim: %v", owner, err)
					return
				}
				if !ok {
					return
				}
				mu.Lock()
				claimed = append(claimed, claim{job.ID, owner})
				mu.Unlock()
			}
		}(i, st)
	}
	wg.Wait()

	if len(claimed) != jobs {
		t.Fatalf("claimed %d jobs, want %d", len(claimed), jobs)
	}
	seen := make(map[int64]string, jobs)
	for _, c := range claimed {
		if prev, dup := seen[c.jobID]; dup {
			t.Fatalf("job %d claimed twice: %s and %s", c.jobID, prev, c.owner)
		}
		seen[c.jobID] = c.owner
	}
}

func TestStaleWorkerCannotCompleteReclaimedJob(t *testing.T) {
	st := newTestStore(t)
	ctx := context.Background()
	queued := enqueueOne(t, st, "/photos/a.jpg")

	// worker-a claims with a lease that expires immediately, worker-b takes it.
	if _, ok, err := st.ClaimJob(ctx, "worker-a", -time.Second); err != nil || !ok {
		t.Fatalf("first claim: ok=%v err=%v", ok, err)
	}
	if _, ok, err := st.ClaimJob(ctx, "worker-b", time.Minute); err != nil || !ok {
		t.Fatalf("second claim: ok=%v err=%v", ok, err)
	}

	ok, err := st.CompleteJob(ctx, queued.ID, "worker-a")
	if err != nil {
		t.Fatalf("complete: %v", err)
	}
	if ok {
		t.Fatal("worker-a completed a job owned by worker-b")
	}
	if state, _ := jobState(t, st, queued.ID); state != "claimed" {
		t.Fatalf("state = %q, want claimed by worker-b", state)
	}
}
