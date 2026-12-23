package main

import (
	"crypto/sha256"
	"encoding/hex"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/matryer/is"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/lexicon"
)

// A lexicon Woogles plays downloads with its progress, word graph and
// leave values, and is listed as on disk; one not on disk can't be the
// default.
func TestDownloadLexicon(t *testing.T) {
	is := is.New(t)
	files := map[string]string{"RD29.kwg": "a German word graph", "RD29.klv2": "German leaves"}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, ok := files[filepath.Base(r.URL.Path)]
		if !ok {
			w.Header().Set("Content-Type", "text/html")
			w.Write([]byte("<html>the site's page</html>"))
			return
		}
		h := sha256.Sum256([]byte(body))
		w.Header().Set("x-amz-meta-sha256", hex.EncodeToString(h[:]))
		w.Write([]byte(body))
	}))
	defer srv.Close()
	t.Setenv(lexicon.LexiconFileURLEnv, srv.URL+"/wasm")
	cfg := config.DefaultConfig()
	data := t.TempDir()
	cfg.Set(config.ConfigDataPath, data)
	s := &GameService{cfg: cfg}

	find := func(name string) LexiconInfo {
		for _, l := range s.LexiconList() {
			if l.Name == name {
				return l
			}
		}
		t.Fatalf("no %s listed", name)
		return LexiconInfo{}
	}
	is.True(find("RD29").Published)
	is.True(!find("RD29").OnDisk)
	is.Equal(find("RD29").About, "German")
	is.True(s.SetDefaultLexicon("RD29") != nil) // not on disk

	var seen []LexiconProgress
	end := s.downloadLexicon("RD29", func(p LexiconProgress) { seen = append(seen, p) })
	is.Equal(end.Stage, "done")
	is.True(len(seen) > 0)
	is.Equal(seen[0].Done, int64(len(files["RD29.kwg"])))
	is.Equal(seen[len(seen)-1].Done, int64(len(files["RD29.klv2"])))
	l := find("RD29")
	is.True(l.OnDisk)
	is.Equal(l.Leaves, "RD29")
	is.Equal(l.Bytes, int64(len(files["RD29.kwg"])+len(files["RD29.klv2"])))

	// Its leave values gone, the list says so, and downloading it again
	// gets them back.
	is.NoErr(os.Remove(filepath.Join(data, "lexica", "gaddag", "RD29.klv2")))
	is.True(find("RD29").OnDisk)
	is.Equal(find("RD29").Leaves, "")
	is.Equal(s.downloadLexicon("RD29", func(LexiconProgress) {}).Stage, "done")
	is.Equal(find("RD29").Leaves, "RD29")

	// A lexicon on disk that Woogles doesn't publish is listed too.
	is.NoErr(os.WriteFile(filepath.Join(data, "lexica", "gaddag", "MINE.kwg"), []byte("mine"), 0o644))
	is.True(find("MINE").OnDisk && !find("MINE").Published)
	is.True(s.DownloadLexicon("MINE") != nil)
}
