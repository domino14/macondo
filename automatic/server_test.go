package automatic

import (
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"testing"

	"github.com/matryer/is"
)

// The server reads only files under its directory: a relative path that
// stays there; not an absolute one, nor one that climbs out, nor a symlink
// that leads out.
func TestLogServerReadsOnlyUnderItsRoot(t *testing.T) {
	is := is.New(t)
	root := t.TempDir()
	outside := t.TempDir()
	secret := filepath.Join(outside, "secret.txt")
	is.NoErr(os.WriteFile(secret, []byte("not yours\n"), 0o600))
	is.NoErr(os.Mkdir(filepath.Join(root, "logs"), 0o755))
	is.NoErr(os.WriteFile(filepath.Join(root, "logs", "games.txt"), []byte("playerID,gameID\n"), 0o600))
	is.NoErr(os.Symlink(secret, filepath.Join(root, "link.txt")))

	mux, err := logServerMux(root)
	is.NoErr(err)
	get := func(file string) int {
		rec := httptest.NewRecorder()
		mux.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/analyze?file="+url.QueryEscape(file), nil))
		return rec.Code
	}
	for _, f := range []string{secret, "../" + filepath.Base(outside) + "/secret.txt", "link.txt", "logs/../../x", "/etc/passwd"} {
		is.Equal(get(f), http.StatusForbidden)
	}
	// A file under it is read (whatever it makes of its contents).
	is.True(get("logs/games.txt") != http.StatusForbidden)
}
