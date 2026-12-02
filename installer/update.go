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
	"runtime"
	"strconv"
	"strings"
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

// Latest is the repository's latest release.
func (c Client) Latest(ctx context.Context) (*Release, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.APIBase+"/repos/"+Repo+"/releases/latest", nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", "macondo-updater")
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("latest release: %s", resp.Status)
	}
	var r struct {
		TagName string `json:"tag_name"`
		Assets  []struct {
			Name string `json:"name"`
			URL  string `json:"browser_download_url"`
		} `json:"assets"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&r); err != nil {
		return nil, err
	}
	rel := &Release{Tag: r.TagName, Assets: map[string]string{}}
	for _, a := range r.Assets {
		rel.Assets[a.Name] = a.URL
	}
	return rel, nil
}

// version is a release tag's numbers, vX.Y.Z; ok is false for anything
// else (a development build's `git describe`, v0.14.0-248-gcb37fefb).
func version(tag string) (v [3]int, ok bool) {
	parts := strings.Split(strings.TrimPrefix(tag, "v"), ".")
	if !strings.HasPrefix(tag, "v") || len(parts) != 3 {
		return v, false
	}
	for i, p := range parts {
		n, err := strconv.Atoi(p)
		if err != nil || n < 0 {
			return v, false
		}
		v[i] = n
	}
	return v, true
}

// Newer says whether the release tag is newer than the running version
// (never a downgrade); ErrDevBuild for a running version that isn't a
// release.
func Newer(tag, running string) (bool, error) {
	cur, ok := version(running)
	if !ok {
		return false, ErrDevBuild
	}
	v, ok := version(tag)
	if !ok {
		return false, fmt.Errorf("the latest release's tag %q isn't a version", tag)
	}
	for i := range v {
		if v[i] != cur[i] {
			return v[i] > cur[i], nil
		}
	}
	return false, nil
}

// AssetName is the release zip for this system.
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
// version decides how it is installed.
func (u *Update) Install(out io.Writer) error {
	cmd := exec.Command(filepath.Join(u.Dir, Exe("macondo")), "install", "--replace")
	cmd.Stdout, cmd.Stderr = out, out
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("installing %s: %w", u.Release.Tag, err)
	}
	return nil
}

// IsRelease says whether a version is a release's (vX.Y.Z), not a
// development build's.
func IsRelease(v string) bool {
	_, ok := version(v)
	return ok
}
