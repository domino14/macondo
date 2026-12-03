package siuengine

import (
	"bufio"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/domino14/macondo/config"
)

var soakSearches = flag.Int("siuengine.soak", 0,
	"searches in the memory soak test (0 skips it): sims, plain and best-arm, on several threads, through one engine")

// TestSoak runs many searches through one engine process and watches its
// resident anonymous memory (mapped files such as rack info tables page in
// as they are read, and don't count): after the first rounds (data loaded,
// caches filled), it must stop growing. Leaks of what the engine frees are
// caught by its allocator in the engine's tests; this catches memory it
// keeps and never reuses. Linux only (/proc):
//
//	go test ./siuengine/ -run TestSoak -siuengine.soak=2000
func TestSoak(t *testing.T) {
	if *soakSearches == 0 {
		t.Skip("no -siuengine.soak")
	}
	cfg := config.DefaultConfig()
	e, err := Start(enginePath(t), Options{DataPath: cfg.GetString(config.ConfigDataPath), Threads: 4})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	positions := goldenPositions(t, 16)
	var samples []int
	const rounds = 10
	per := max(*soakSearches/rounds, 1)
	for r := 0; r < rounds; r++ {
		for i := 0; i < per; i++ {
			p := positions[(r*per+i)%len(positions)]
			args := fmt.Sprintf("sim depth %d candidates 10 iterations 40 seed %d", 2+i%3, i+1)
			if i%2 == 1 {
				args = fmt.Sprintf("sim depth 2 candidates 10 stopcondition 99 cap 80 seed %d", i+1)
			}
			if _, _, err := e.Search(p, args, time.Minute); err != nil {
				t.Fatal(err)
			}
		}
		kb, err := rssAnon(e.Pid())
		if err != nil {
			t.Skip(err)
		}
		samples = append(samples, kb)
		t.Logf("after %d searches: %d MB resident (anonymous)", (r+1)*per, kb/1024)
	}
	// From the second round on, growth stays small: allow 5% over the
	// second round's.
	if last, base := samples[len(samples)-1], samples[1]; float64(last) > 1.05*float64(base) {
		t.Fatalf("resident memory grew from %d to %d kB", base, last)
	}
}

// goldenPositions are the first n positions of an NWL20 game from the
// engine's golden files (zigcore/src/golden/testdata): with tiles in the
// bag, for n up to 16 or so.
func goldenPositions(t *testing.T, n int) []string {
	t.Helper()
	f, err := os.Open(filepath.Join("..", "zigcore", "src", "golden", "testdata", "positions-nwl20-crosswordgame.txt"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var out []string
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	for sc.Scan() && len(out) < n {
		if p, ok := strings.CutPrefix(sc.Text(), "position "); ok {
			out = append(out, p)
		}
	}
	return out
}

// rssAnon is a process's resident anonymous memory, in kB.
func rssAnon(pid int) (int, error) {
	b, err := os.ReadFile(fmt.Sprintf("/proc/%d/status", pid))
	if err != nil {
		return 0, err
	}
	for _, line := range strings.Split(string(b), "\n") {
		if v, ok := strings.CutPrefix(line, "RssAnon:"); ok {
			var kb int
			if _, err := fmt.Sscanf(v, "%d", &kb); err != nil {
				return 0, err
			}
			return kb, nil
		}
	}
	return 0, fmt.Errorf("no RssAnon in /proc status")
}
