package installer

import (
	"archive/zip"
	"bufio"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"

	"github.com/domino14/macondo/internal/nowindow"
)

// Repo is the GitHub repository releases come from.
const Repo = "domino14/macondo"

// ErrDevBuild means the running Macondo isn't a release: update it by hand
// (git pull, make).
var ErrDevBuild = errors.New("this is a development build, not a release: update it by hand")

// Release is a published release: its tag and its files' download URLs.
type Release struct {
	Tag    string
	Assets map[string]string
}

// Client reaches GitHub (APIBase, for tests) with an HTTP client.
type Client struct {
	HTTP    *http.Client
	APIBase string
}

// DefaultClient is GitHub's API over the default HTTP client.
var DefaultClient = Client{HTTP: http.DefaultClient, APIBase: "https://api.github.com"}

// githubRelease is a release as GitHub's API lists it.
type githubRelease struct {
	TagName    string `json:"tag_name"`
	Draft      bool   `json:"draft"`
	Prerelease bool   `json:"prerelease"`
	Assets     []struct {
		Name string `json:"name"`
		URL  string `json:"browser_download_url"`
		// "uploaded" once the file is whole; "open" while it uploads.
		State string `json:"state"`
	} `json:"assets"`
}

// ready says whether the release's files for this system are all up: its
// zip (asset) and SHA256SUMS. The release workflow publishes a release
// first and uploads its files after, so for a minute or so a new release
// has none of them; it isn't offered until it has.
func (r githubRelease) ready(asset string) bool {
	need := map[string]bool{asset: true, "SHA256SUMS": true}
	for _, a := range r.Assets {
		if need[a.Name] && (a.State == "" || a.State == "uploaded") {
			delete(need, a.Name)
		}
	}
	return len(need) == 0
}

func (r githubRelease) release() *Release {
	rel := &Release{Tag: r.TagName, Assets: map[string]string{}}
	for _, a := range r.Assets {
		rel.Assets[a.Name] = a.URL
	}
	return rel
}

// get decodes the API's JSON at path into v.
func (c Client) get(ctx context.Context, path string, v any) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.APIBase+path, nil)
	if err != nil {
		return err
	}
	req.Header.Set("User-Agent", "macondo-updater")
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("%s: %s", path, resp.Status)
	}
	return json.NewDecoder(resp.Body).Decode(v)
}

// LatestFor is the release to offer someone running the version running:
// the newest release whose files for this system are up (see ready), or
// for someone on a preview the newest of the recent releases and previews
// whose files are up. Never a draft.
func (c Client) LatestFor(ctx context.Context, running string) (*Release, error) {
	cur, ok := version(running)
	previews := ok && cur.pre != nil
	var rs []githubRelease
	if err := c.get(ctx, "/repos/"+Repo+"/releases?per_page=30", &rs); err != nil {
		return nil, fmt.Errorf("releases: %w", err)
	}
	var best *githubRelease
	var bestV semver
	for i, r := range rs {
		v, ok := version(r.TagName)
		if r.Draft || !ok || (!previews && (v.pre != nil || r.Prerelease)) {
			continue
		}
		asset, err := AssetName(r.TagName)
		if err != nil {
			return nil, err
		}
		if !r.ready(asset) {
			continue
		}
		if best == nil || v.compare(bestV) > 0 {
			best, bestV = &rs[i], v
		}
	}
	if best == nil {
		return nil, errors.New("no releases with files for this system")
	}
	return best.release(), nil
}

// semver is a release tag's version: vX.Y.Z, or a preview of it,
// vX.Y.Z-<pre> (v0.15.0-rc.1), which comes before vX.Y.Z.
type semver struct {
	n   [3]int
	pre []string // nil for a release
}

var (
	// A development build's `git describe` ends in -<commits>-g<hash>.
	describeSuffix = regexp.MustCompile(`-[0-9]+-g[0-9a-f]+$`)
	preIdent       = regexp.MustCompile(`^[0-9A-Za-z-]+$`)
)

// version parses a release tag; ok is false for anything else (a
// development build's `git describe`, v0.14.0-248-gcb37fefb).
func version(tag string) (v semver, ok bool) {
	if !strings.HasPrefix(tag, "v") || describeSuffix.MatchString(tag) {
		return v, false
	}
	core, pre, hasPre := strings.Cut(tag[1:], "-")
	parts := strings.Split(core, ".")
	if len(parts) != 3 {
		return v, false
	}
	for i, p := range parts {
		n, err := strconv.Atoi(p)
		if err != nil || n < 0 {
			return v, false
		}
		v.n[i] = n
	}
	if hasPre {
		v.pre = strings.Split(pre, ".")
		for _, id := range v.pre {
			if !preIdent.MatchString(id) {
				return v, false
			}
		}
	}
	return v, true
}

// compare is -1, 0 or 1 as a comes before, with or after b, by semantic
// versioning's precedence: a preview before its release, a preview's
// numeric parts by number (rc.9 before rc.10).
func (a semver) compare(b semver) int {
	for i := range a.n {
		if a.n[i] != b.n[i] {
			return cmpInt(a.n[i], b.n[i])
		}
	}
	switch {
	case a.pre == nil && b.pre == nil:
		return 0
	case a.pre == nil:
		return 1
	case b.pre == nil:
		return -1
	}
	for i := 0; i < len(a.pre) && i < len(b.pre); i++ {
		x, y := a.pre[i], b.pre[i]
		xn, xerr := strconv.Atoi(x)
		yn, yerr := strconv.Atoi(y)
		switch {
		case xerr == nil && yerr == nil:
			if xn != yn {
				return cmpInt(xn, yn)
			}
		case xerr == nil:
			return -1 // numbers before words
		case yerr == nil:
			return 1
		case x != y:
			return strings.Compare(x, y)
		}
	}
	return cmpInt(len(a.pre), len(b.pre))
}

func cmpInt(a, b int) int {
	switch {
	case a < b:
		return -1
	case a > b:
		return 1
	}
	return 0
}

// Newer says whether the release tag is newer than the running version
// (never a downgrade); ErrDevBuild for a running version that isn't a
// release or a preview.
func Newer(tag, running string) (bool, error) {
	cur, ok := version(running)
	if !ok {
		return false, ErrDevBuild
	}
	v, ok := version(tag)
	if !ok {
		return false, fmt.Errorf("the latest release's tag %q isn't a version", tag)
	}
	return v.compare(cur) > 0, nil
}

// AssetName is the release zip for this system. Updates take the zip on
// every system, macOS too: a release's macOS disk image (.dmg) holds the
// same Macondo.app but is for people's first install, and opening it would
// need hdiutil to mount and detach it, where a zip unpacks in Go. Older
// releases' updates look for these names too.
func AssetName(tag string) (string, error) {
	var sys string
	switch {
	case runtime.GOOS == "darwin":
		sys = "osx-universal"
	case runtime.GOOS == "linux" && runtime.GOARCH == "amd64":
		sys = "linux-x86_64"
	case runtime.GOOS == "windows" && runtime.GOARCH == "amd64":
		sys = "win64"
	default:
		return "", fmt.Errorf("no release is built for %s/%s", runtime.GOOS, runtime.GOARCH)
	}
	return fmt.Sprintf("macondo-%s-%s.zip", tag, sys), nil
}

// Download writes url to dst, calling progress (bytes so far, total or -1)
// as it goes.
func (c Client) Download(ctx context.Context, url, dst string, progress func(done, total int64)) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return err
	}
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("downloading %s: %s", url, resp.Status)
	}
	out, err := os.Create(dst)
	if err != nil {
		return err
	}
	pw := &progressWriter{total: resp.ContentLength, report: progress}
	_, err = io.Copy(io.MultiWriter(out, pw), resp.Body)
	if cerr := out.Close(); err == nil {
		err = cerr
	}
	return err
}

type progressWriter struct {
	done, total int64
	report      func(done, total int64)
}

func (p *progressWriter) Write(b []byte) (int, error) {
	p.done += int64(len(b))
	if p.report != nil {
		p.report(p.done, p.total)
	}
	return len(b), nil
}

// Verify checks file against its line in a release's SHA256SUMS
// (`<hex>  <name>`).
func Verify(file, sums, name string) error {
	var want string
	sc := bufio.NewScanner(strings.NewReader(sums))
	for sc.Scan() {
		f := strings.Fields(sc.Text())
		if len(f) == 2 && strings.TrimPrefix(f[1], "*") == name {
			want = f[0]
		}
	}
	if want == "" {
		return fmt.Errorf("the release's checksums don't list %s", name)
	}
	in, err := os.Open(file)
	if err != nil {
		return err
	}
	defer in.Close()
	h := sha256.New()
	if _, err := io.Copy(h, in); err != nil {
		return err
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != want {
		return fmt.Errorf("%s: SHA-256 %s, the release says %s", name, got, want)
	}
	return nil
}

// Extract unpacks a zip into dir, refusing paths that leave it.
func Extract(zipPath, dir string) error {
	r, err := zip.OpenReader(zipPath)
	if err != nil {
		return err
	}
	defer r.Close()
	root, err := filepath.Abs(dir)
	if err != nil {
		return err
	}
	for _, f := range r.File {
		p := filepath.Join(root, f.Name)
		if p != root && !strings.HasPrefix(p, root+string(filepath.Separator)) {
			return fmt.Errorf("%s: %s leaves the folder", zipPath, f.Name)
		}
		if f.FileInfo().IsDir() {
			if err := os.MkdirAll(p, 0o755); err != nil {
				return err
			}
			continue
		}
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			return err
		}
		if err := extractFile(f, p); err != nil {
			return err
		}
	}
	return nil
}

func extractFile(f *zip.File, p string) error {
	in, err := f.Open()
	if err != nil {
		return err
	}
	defer in.Close()
	mode := f.Mode().Perm() | 0o644
	out, err := os.OpenFile(p, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, mode)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		out.Close()
		return err
	}
	return out.Close()
}

// Update is an update ready to install: the release, unpacked in Dir.
type Update struct {
	Release *Release
	Dir     string
}

// Fetch downloads the release's zip for this system and its checksums,
// verifies the zip and unpacks it into a temporary folder (Cleanup
// removes it).
func (c Client) Fetch(ctx context.Context, rel *Release, progress func(done, total int64)) (*Update, error) {
	name, err := AssetName(rel.Tag)
	if err != nil {
		return nil, err
	}
	zipURL, ok := rel.Assets[name]
	if !ok {
		return nil, fmt.Errorf("release %s has no %s", rel.Tag, name)
	}
	sumsURL, ok := rel.Assets["SHA256SUMS"]
	if !ok {
		return nil, fmt.Errorf("release %s has no SHA256SUMS: update by hand", rel.Tag)
	}
	dir, err := os.MkdirTemp("", "macondo-update-*")
	if err != nil {
		return nil, err
	}
	u := &Update{Release: rel, Dir: filepath.Join(dir, "release")}
	fail := func(err error) (*Update, error) {
		os.RemoveAll(dir)
		return nil, err
	}
	sumsPath := filepath.Join(dir, "SHA256SUMS")
	if err := c.Download(ctx, sumsURL, sumsPath, nil); err != nil {
		return fail(err)
	}
	sums, err := os.ReadFile(sumsPath)
	if err != nil {
		return fail(err)
	}
	zipPath := filepath.Join(dir, name)
	if err := c.Download(ctx, zipURL, zipPath, progress); err != nil {
		return fail(err)
	}
	if err := Verify(zipPath, string(sums), name); err != nil {
		return fail(err)
	}
	if err := Extract(zipPath, u.Dir); err != nil {
		return fail(err)
	}
	return u, nil
}

// Cleanup removes the update's files.
func (u *Update) Cleanup() {
	os.RemoveAll(filepath.Dir(u.Dir))
}

// Install runs the new version's own `install --replace`, so that the new
// version decides how it is installed: its shell, which on macOS is in its
// app bundle (where an older release's had it, the bundle has a script
// that starts it).
func (u *Update) Install(out io.Writer) error {
	shell := filepath.Join(u.Dir, "Macondo.app", "Contents", "MacOS", "macondo")
	if _, err := os.Stat(shell); err != nil || goos != "darwin" {
		shell = filepath.Join(u.Dir, Exe("macondo"))
	}
	cmd := exec.Command(shell, "install", "--replace")
	nowindow.Hide(cmd)
	cmd.Stdout, cmd.Stderr = out, out
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("installing %s: %w", u.Release.Tag, err)
	}
	return nil
}

// IsRelease says whether a version is a release's (vX.Y.Z) or a
// preview's (vX.Y.Z-rc.1), not a development build's.
func IsRelease(v string) bool {
	_, ok := version(v)
	return ok
}
