package status

import (
	"context"
	"fmt"
	"os"
	"time"

	"darkroom/internal/store"
)

// stateOrder fixes the order states are printed in, matching the schema's
// CHECK constraint.
var stateOrder = []string{"queued", "claimed", "done", "dead"}

// Print writes the status report to stdout. It returns an error only when a
// query fails; an empty database is a valid report of zeros.
func Print(ctx context.Context, st *store.Store) error {
	files, err := st.FileStats(ctx)
	if err != nil {
		return err
	}
	counts, err := st.JobStateCounts(ctx)
	if err != nil {
		return err
	}
	claimed, err := st.ClaimedJobs(ctx)
	if err != nil {
		return err
	}
	dead, err := st.DeadJobs(ctx)
	if err != nil {
		return err
	}

	fmt.Fprintf(os.Stdout, "Files: %d total, %d with sha256\n", files.Total, files.Hashed)
	fmt.Fprintf(os.Stdout, "Index: %d files, %d vectors, %d files without a vector\n", files.Total, files.Vectors, files.Missing)
	fmt.Fprintln(os.Stdout)

	fmt.Fprintln(os.Stdout, "Jobs by state:")
	for _, state := range stateOrder {
		fmt.Fprintf(os.Stdout, "  %-8s %d\n", state, counts[state])
	}
	fmt.Fprintln(os.Stdout)

	if len(claimed) == 0 {
		fmt.Fprintln(os.Stdout, "Claimed: none")
	} else {
		fmt.Fprintln(os.Stdout, "Claimed:")
		now := time.Now()
		for _, c := range claimed {
			fmt.Fprintf(os.Stdout, "  job %d  %s  %s  owner %s  %s\n",
				c.ID, c.Kind, c.FilePath, c.Owner, leaseRemaining(now, c.ExpiresAt))
		}
	}
	fmt.Fprintln(os.Stdout)

	if len(dead) == 0 {
		fmt.Fprintln(os.Stdout, "Dead: none")
		return nil
	}
	fmt.Fprintln(os.Stdout, "Dead:")
	for _, d := range dead {
		msg := "unknown error"
		if d.LastError.Valid && d.LastError.String != "" {
			msg = d.LastError.String
		}
		fmt.Fprintf(os.Stdout, "  job %d  %s  attempts %d/%d  error: %s\n",
			d.ID, d.FilePath, d.Attempts, d.MaxAttempts, msg)
	}
	return nil
}

// leaseRemaining renders how long a lease has left, or how long ago it expired.
func leaseRemaining(now time.Time, expiresAtMS int64) string {
	d := time.UnixMilli(expiresAtMS).Sub(now)
	if d <= 0 {
		return fmt.Sprintf("lease expired %s ago", (-d).Round(time.Second))
	}
	return fmt.Sprintf("lease %s left", d.Round(time.Second))
}
