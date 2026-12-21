package main

import (
	"bufio"
	"fmt"
	"os"
	"os/exec"
	"strings"
	"testing"
	"time"
)

// TestSecondSignalTerminatesProcess runs the signal handling in a child process
// because the property under test is that the process dies: a test in this
// process cannot observe its own termination.
//
// The first SIGINT must cancel the context. The handler is then uninstalled, so
// the second one takes the default action and kills the process instead of being
// swallowed by a context that is already cancelled.
func TestSecondSignalTerminatesProcess(t *testing.T) {
	if os.Getenv("DARKROOM_SIGNAL_CHILD") == "1" {
		ctx, stop := signalContext()
		defer stop()

		fmt.Println("ready")
		<-ctx.Done()
		fmt.Println("cancelled")

		// Nothing in this process can end the run now: only a signal can.
		select {}
	}

	cmd := exec.Command(os.Args[0], "-test.run=^TestSecondSignalTerminatesProcess$")
	cmd.Env = append(os.Environ(), "DARKROOM_SIGNAL_CHILD=1")
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatalf("pipe: %v", err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatalf("start child: %v", err)
	}
	defer func() { _ = cmd.Process.Kill() }()

	lines := make(chan string, 4)
	go func() {
		r := bufio.NewReader(stdout)
		for {
			line, err := r.ReadString('\n')
			if line != "" {
				lines <- strings.TrimSpace(line)
			}
			if err != nil {
				close(lines)
				return
			}
		}
	}()

	waitLine := func(want string) {
		t.Helper()
		select {
		case got, ok := <-lines:
			if !ok {
				t.Fatalf("child exited before printing %q", want)
			}
			if got != want {
				t.Fatalf("child printed %q, want %q", got, want)
			}
		case <-time.After(5 * time.Second):
			t.Fatalf("child never printed %q", want)
		}
	}

	waitLine("ready")
	if err := cmd.Process.Signal(os.Interrupt); err != nil {
		t.Fatalf("first signal: %v", err)
	}
	waitLine("cancelled")

	// The handler may still be being uninstalled, so keep signalling. A process
	// that survives repeated SIGINTs has the bug: the second one was swallowed.
	exited := make(chan error, 1)
	go func() { exited <- cmd.Wait() }()

	deadline := time.After(5 * time.Second)
	for {
		select {
		case err := <-exited:
			if err == nil {
				t.Fatal("child exited cleanly on SIGINT, want it terminated by the signal")
			}
			return
		case <-deadline:
			t.Fatal("second SIGINT was swallowed: the process was still running after 5s of signals")
		case <-time.After(100 * time.Millisecond):
			if err := cmd.Process.Signal(os.Interrupt); err != nil {
				// The process is gone; Wait reports how.
				continue
			}
		}
	}
}
