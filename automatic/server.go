package automatic

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"path/filepath"

	"github.com/rs/zerolog/log"
)

// logServer answers /analyze for the autoplay logs under root.
type logServer struct {
	// root, its symlinks resolved.
	root string
}

// errOutsideRoot: a file the server doesn't read.
var errOutsideRoot = errors.New("only autoplay logs under the directory the server started in")

// resolve is the file name names under the root: a relative path that
// stays there, symlinks included.
func (s *logServer) resolve(name string) (string, error) {
	if !filepath.IsLocal(name) {
		return "", errOutsideRoot
	}
	real, err := filepath.EvalSymlinks(filepath.Join(s.root, name))
	if err != nil {
		return "", errOutsideRoot
	}
	rel, err := filepath.Rel(s.root, real)
	if err != nil || !filepath.IsLocal(rel) {
		return "", errOutsideRoot
	}
	return real, nil
}

func (s *logServer) analyzeHandler(w http.ResponseWriter, r *http.Request) {
	filename := r.URL.Query().Get("file")
	if filename == "" {
		http.Error(w, "missing 'file' query parameter", http.StatusBadRequest)
		return
	}
	path, err := s.resolve(filename)
	if err != nil {
		http.Error(w, err.Error(), http.StatusForbidden)
		return
	}

	result, err := AnalyzeLogFileData(path)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}

	format := r.URL.Query().Get("format")
	if format == "json" {
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(result)
		return
	}

	w.Header().Set("Content-Type", "text/plain; charset=utf-8")
	fmt.Fprint(w, FormatTable(result))
}

// logServerMux is the server's routes, for the autoplay logs under root.
func logServerMux(root string) (*http.ServeMux, error) {
	real, err := filepath.EvalSymlinks(root)
	if err != nil {
		return nil, err
	}
	abs, err := filepath.Abs(real)
	if err != nil {
		return nil, err
	}
	s := &logServer{root: abs}
	mux := http.NewServeMux()
	mux.HandleFunc("/analyze", s.analyzeHandler)
	return mux, nil
}

// StartServer serves, on addr, the autoanalyze summary of the autoplay logs
// under root (a log named by its path relative to root; nothing outside
// it). Call as:
//
//	curl 'http://host:8180/analyze?file=games.txt'
//	curl 'http://host:8180/analyze?file=games.txt&format=json'
func StartServer(addr, root string) error {
	mux, err := logServerMux(root)
	if err != nil {
		return err
	}
	log.Info().Str("addr", addr).Str("root", root).Msg("starting analyze server")
	return http.ListenAndServe(addr, mux)
}
