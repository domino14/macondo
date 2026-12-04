// Package gamesource fetches game records and makes games of them: from a
// GCG file, Woogles, cross-tables or any URL of a GCG. The shell and the
// GUI load games through it.
package gamesource

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os/user"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/gcgio"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/turnplayer"
)

// UserAgent names the client in requests to the sites games come from.
var UserAgent = "Macondo"

// History fetches a game's record from source: a GCG file's path (a
// leading ~ is the home directory), woog:<id> or a Woogles game's URL,
// xt:<id> (an annotated cross-tables game), or any other http(s) URL of a
// GCG.
func History(cfg *config.Config, source string) (*pb.GameHistory, error) {
	switch {
	case strings.HasPrefix(source, "woog:"):
		return Woogles(cfg, strings.TrimPrefix(source, "woog:"))
	case strings.HasPrefix(source, "xt:"):
		return CrossTables(cfg, strings.TrimPrefix(source, "xt:"))
	case WooglesID(source) != "":
		return Woogles(cfg, WooglesID(source))
	case strings.HasPrefix(source, "http://") || strings.HasPrefix(source, "https://"):
		return Web(cfg, source)
	default:
		return gcgio.ParseGCG(cfg, ExpandHome(source))
	}
}

// WooglesID is the game ID in a Woogles game URL
// (https://woogles.io/game/<id>), "" if source isn't one.
func WooglesID(source string) string {
	for _, prefix := range []string{"https://woogles.io/game/", "https://www.woogles.io/game/"} {
		if id, ok := strings.CutPrefix(source, prefix); ok {
			id, _, _ = strings.Cut(id, "?")
			id, _, _ = strings.Cut(id, "#")
			return strings.Trim(id, "/")
		}
	}
	return ""
}

// Woogles fetches a Woogles game's record by its ID.
func Woogles(cfg *config.Config, gameID string) (*pb.GameHistory, error) {
	req, err := http.NewRequest("POST", "https://woogles.io/api/game_service.GameMetadataService/GetGCG",
		strings.NewReader(`{"gameId": "`+gameID+`"}`))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	body, err := fetch(req)
	if err != nil {
		return nil, fmt.Errorf("woogles game %s: %w", gameID, err)
	}
	var gcg struct {
		Gcg string `json:"gcg"`
	}
	if err := json.Unmarshal(body, &gcg); err != nil {
		return nil, fmt.Errorf("woogles game %s: %w", gameID, err)
	}
	if gcg.Gcg == "" {
		return nil, fmt.Errorf("woogles game %s: no record", gameID)
	}
	return gcgio.ParseGCGFromReader(cfg, strings.NewReader(gcg.Gcg))
}

// CrossTables fetches an annotated cross-tables game's record by its ID.
func CrossTables(cfg *config.Config, gameID string) (*pb.GameHistory, error) {
	id, err := strconv.Atoi(gameID)
	if err != nil {
		return nil, errors.New("badly formatted game ID")
	}
	url := "https://www.cross-tables.com/annotated/selfgcg/" + strconv.Itoa(id/100) + "/anno" + gameID + ".gcg"
	req, err := http.NewRequest("GET", url, nil)
	if err != nil {
		return nil, err
	}
	body, err := fetch(req)
	if err != nil {
		return nil, fmt.Errorf("cross-tables game %s: %w", gameID, err)
	}
	return gcgio.ParseGCGFromReader(cfg, strings.NewReader(string(body)))
}

// Web fetches a GCG from a URL.
func Web(cfg *config.Config, url string) (*pb.GameHistory, error) {
	req, err := http.NewRequest("GET", url, nil)
	if err != nil {
		return nil, err
	}
	body, err := fetch(req)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", url, err)
	}
	return gcgio.ParseGCGFromReader(cfg, strings.NewReader(string(body)))
}

func fetch(req *http.Request) ([]byte, error) {
	req.Header.Set("User-Agent", UserAgent)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode >= 400 {
		if reason := failure(body); reason != "" {
			return nil, errors.New(reason)
		}
		return nil, errors.New(resp.Status)
	}
	return body, nil
}

// failure is the reason a site gave for refusing a request: the message of
// a JSON error (Woogles sends {"code": ..., "message": ...}), or a short
// plain-text body; "" if there's neither.
func failure(body []byte) string {
	var e struct {
		Message string `json:"message"`
	}
	if json.Unmarshal(body, &e) == nil {
		return e.Message
	}
	text := strings.TrimSpace(string(body))
	if text == "" || len(text) > 200 || strings.ContainsAny(text, "<>") {
		return ""
	}
	return text
}

// Game makes a game of a record, at its start: its lexicon (the default
// lexicon if it names none) fetched if it isn't on disk, its board, letter
// distribution and variant.
func Game(cfg *config.Config, history *pb.GameHistory) (*game.Game, error) {
	lexicon := history.Lexicon
	if lexicon == "" {
		lexicon = cfg.GetString(config.ConfigDefaultLexicon)
		history.Lexicon = lexicon
	}
	if err := turnplayer.EnsureKWG(lexicon, cfg.WGLConfig()); err != nil {
		return nil, fmt.Errorf("could not get lexicon %s: %w", lexicon, err)
	}
	boardLayout, ldName, variant := game.HistoryToVariant(history)
	rules, err := game.NewBasicGameRules(cfg, lexicon, boardLayout, ldName, variant)
	if err != nil {
		return nil, err
	}
	return game.NewFromHistory(history, rules, 0)
}

// ExpandHome expands a leading "~" or "~/" to the user's home directory.
// A path that can't be expanded comes back unchanged.
func ExpandHome(path string) string {
	if path != "~" && !strings.HasPrefix(path, "~/") {
		return path
	}
	usr, err := user.Current()
	if err != nil || usr.HomeDir == "" {
		return path
	}
	if path == "~" {
		return usr.HomeDir
	}
	return filepath.Join(usr.HomeDir, path[2:])
}
