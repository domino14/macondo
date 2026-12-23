// Package gamesource fetches game records and makes games of them: from a
// GCG file, Woogles, cross-tables or any URL of a GCG. The shell and the
// GUI load games through it.
package gamesource

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/user"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/domino14/macondo/board"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/dataloaders"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/gcgio"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/omgnums"
	"github.com/domino14/macondo/turnplayer"
	"github.com/rs/zerolog/log"
)

// UserAgent names the client in requests to the sites games come from.
var UserAgent = "Macondo"

// History fetches a game's record from source: a GCG file's path (a
// leading ~ is the home directory), woog:<id> or a Woogles game's or
// annotated game's URL, xt:<id> or an annotated cross-tables game's URL,
// or any other http(s) URL of a GCG.
func History(cfg *config.Config, source string) (*pb.GameHistory, error) {
	switch {
	case strings.HasPrefix(source, "woog:"):
		return Woogles(cfg, strings.TrimPrefix(source, "woog:"))
	case strings.HasPrefix(source, "xt:"):
		return CrossTables(cfg, strings.TrimPrefix(source, "xt:"))
	case WooglesID(source) != "":
		return Woogles(cfg, WooglesID(source))
	case CrossTablesID(source) != "":
		return CrossTables(cfg, CrossTablesID(source))
	case strings.HasPrefix(source, "http://") || strings.HasPrefix(source, "https://"):
		return Web(cfg, source)
	default:
		return gcgio.ParseGCG(cfg, ExpandHome(source))
	}
}

// HistoryAs is History, a GCG that doesn't name its lexicon (a file's,
// or one at a web address) read with lexicon. A record from Woogles or
// cross-tables is as History has it.
func HistoryAs(cfg *config.Config, source, lexicon string) (*pb.GameHistory, error) {
	text, ok, err := gcgText(source)
	if !ok || err != nil || lexicon == "" {
		return History(cfg, source)
	}
	return gcgio.ParseGCGAs(cfg, bytes.NewReader(text), lexicon)
}

// NamesLexicon is whether a source's record says its lexicon: a GCG's
// #lexicon line. A Woogles or cross-tables game always does (the game's,
// its page's), and a GCG that can't be read counts as naming one: there
// is nothing to read it as otherwise.
func NamesLexicon(source string) bool {
	text, ok, err := gcgText(source)
	if !ok || err != nil {
		return true
	}
	return lexiconLineRe.Match(text)
}

var lexiconLineRe = regexp.MustCompile(`(?m)^#lexicon[ \t]+\S`)

// LexiconsFor are those of lexica a GCG that doesn't name its lexicon can
// be read with (HistoryAs): those whose tiles its plays are made of. None
// for a record that names its lexicon, or one from Woogles or
// cross-tables.
func LexiconsFor(cfg *config.Config, source string, lexica []string) []string {
	text, ok, err := gcgText(source)
	if !ok || err != nil {
		return nil
	}
	// Lexica with the same tiles read it alike: once for each.
	fits := map[string]bool{}
	var out []string
	for _, lex := range lexica {
		_, dist, _ := game.HistoryToVariant(&pb.GameHistory{Lexicon: lex})
		fit, tried := fits[dist]
		if !tried {
			h, err := gcgio.ParseGCGAs(cfg, bytes.NewReader(text), lex)
			if err == nil && !strings.EqualFold(h.Lexicon, lex) {
				return nil // it names its own
			}
			fit = err == nil
			fits[dist] = fit
		}
		if fit {
			out = append(out, lex)
		}
	}
	return out
}

// gcgText is the GCG at source, if it's a file's path or a web address of
// a GCG (not a Woogles or cross-tables game's); false otherwise.
func gcgText(source string) ([]byte, bool, error) {
	switch {
	case strings.HasPrefix(source, "woog:"), strings.HasPrefix(source, "xt:"),
		WooglesID(source) != "", CrossTablesID(source) != "":
		return nil, false, nil
	case strings.HasPrefix(source, "http://") || strings.HasPrefix(source, "https://"):
		req, err := http.NewRequest("GET", source, nil)
		if err != nil {
			return nil, true, err
		}
		b, err := fetch(req)
		return b, true, err
	default:
		b, err := os.ReadFile(ExpandHome(source))
		return b, true, err
	}
}

// HasRule is whether the record History fetches from source has the
// game's challenge rule: a Woogles game's does, void included. Any other
// record's is VOID when it doesn't say, as a GCG doesn't.
func HasRule(source string) bool {
	return strings.HasPrefix(Name(source), "woog:")
}

// Name is the name a game loaded from source is kept under in the
// analysis store, as the shell names it: woog:<id> for a Woogles game,
// xt:<id> for a cross-tables one, a web address as it is, a GCG file's
// absolute path; "" for anything else (a CGP is a position, not a game).
func Name(source string) string {
	source = strings.TrimSpace(source)
	switch {
	case strings.HasPrefix(source, "woog:"), strings.HasPrefix(source, "xt:"):
		return source
	case WooglesID(source) != "":
		return "woog:" + WooglesID(source)
	case CrossTablesID(source) != "":
		return "xt:" + CrossTablesID(source)
	case strings.HasPrefix(source, "http://") || strings.HasPrefix(source, "https://"):
		return source
	case strings.EqualFold(filepath.Ext(source), ".gcg"):
		if p, err := filepath.Abs(ExpandHome(source)); err == nil {
			return p
		}
	}
	return ""
}

// WooglesID is the game ID in a Woogles game's URL
// (https://woogles.io/game/<id>) or an annotated game's
// (https://woogles.io/anno/<id>), "" if source isn't one. Woogles gives
// both kinds' records the same way.
func WooglesID(source string) string {
	if m := wooglesURLRe.FindStringSubmatch(strings.TrimSpace(source)); m != nil {
		return m[1]
	}
	return ""
}

var wooglesURLRe = regexp.MustCompile(`^(?:https?://)?(?:www\.)?woogles\.io/(?:game|anno)/([^/?#]+)/?(?:[?#].*)?$`)

// Woogles fetches a Woogles game's record by its ID: a game played there,
// once it is over, or an annotated one, as far as it goes. Its GCG doesn't
// keep the challenge rule, so that comes from the game's metadata (one
// row of Woogles' games table: no history read).
func Woogles(cfg *config.Config, gameID string) (*pb.GameHistory, error) {
	body, err := wooglesCall("GetGCG", gameID)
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
	h, err := gcgio.ParseGCGFromReader(cfg, strings.NewReader(gcg.Gcg))
	if err != nil {
		return nil, err
	}
	rule, err := WooglesRule(context.Background(), gameID)
	if err != nil {
		return nil, err
	}
	h.ChallengeRule = rule
	return h, nil
}

// WooglesRule is a Woogles game's challenge rule, from its metadata (one
// row of Woogles' games table: no history read).
func WooglesRule(ctx context.Context, gameID string) (pb.ChallengeRule, error) {
	body, err := wooglesCallCtx(ctx, "GetMetadata", gameID)
	if err != nil {
		return 0, fmt.Errorf("woogles game %s: %w", gameID, err)
	}
	var meta struct {
		Request struct {
			Rule string `json:"challenge_rule"`
		} `json:"game_request"`
	}
	if err := json.Unmarshal(body, &meta); err != nil {
		return 0, fmt.Errorf("woogles game %s: %w", gameID, err)
	}
	// A rule left out is the proto's zero value, VOID.
	if meta.Request.Rule == "" {
		return pb.ChallengeRule_VOID, nil
	}
	rule, ok := pb.ChallengeRule_value[meta.Request.Rule]
	if !ok {
		return 0, fmt.Errorf("woogles game %s: unknown challenge rule %s", gameID, meta.Request.Rule)
	}
	return pb.ChallengeRule(rule), nil
}

// wooglesAPI is where Woogles' API is (a test's server, in tests).
var wooglesAPI = "https://woogles.io/api/"

// WooglesAPI is where Woogles' API is (SetWooglesAPI).
func WooglesAPI() string { return wooglesAPI }

// SetWooglesAPI says where Woogles' API is: the analysis board, served by
// Woogles, asks its own site (same origin, so no CORS).
func SetWooglesAPI(url string) {
	if !strings.HasSuffix(url, "/") {
		url += "/"
	}
	wooglesAPI = url
}

// wooglesCall calls a method of Woogles' game metadata service for a game.
func wooglesCall(method, gameID string) ([]byte, error) {
	return wooglesCallCtx(context.Background(), method, gameID)
}

// wooglesCallCtx is wooglesCall, given up when ctx is done.
func wooglesCallCtx(ctx context.Context, method, gameID string) ([]byte, error) {
	b, err := json.Marshal(map[string]string{"gameId": gameID})
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, "POST", wooglesAPI+"game_service.GameMetadataService/"+method, strings.NewReader(string(b)))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	return fetch(req)
}

// CrossTablesID is the game ID in an annotated cross-tables game's URL
// (https://www.cross-tables.com/annotated/<id>, or the old site's
// annotated.php?u=<id>), "" if source isn't one.
func CrossTablesID(source string) string {
	for _, re := range crossTablesURLRes {
		if m := re.FindStringSubmatch(strings.TrimSpace(source)); m != nil {
			return m[1]
		}
	}
	return ""
}

var crossTablesURLRes = []*regexp.Regexp{
	regexp.MustCompile(`^(?:https?://)?(?:www\.)?cross-tables\.com/annotated/(\d+)/?(?:[?#].*)?$`),
	regexp.MustCompile(`^(?:https?://)?(?:www\.)?cross-tables\.com/annotated\.php\?(?:[^#]*&)?u=(\d+)`),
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
// lexicon if it names none) and its leave values fetched if they aren't on
// disk, its board, letter distribution and variant.
func Game(cfg *config.Config, history *pb.GameHistory) (*game.Game, error) {
	if game.Variant(history.Variant) == game.VarOMGNums {
		// Equations, not a word list: there is no word graph to fetch,
		// only the leaves, the engine's. Without them (none published,
		// no network) the engine plays by its heuristic leaves.
		history.Lexicon = omgnums.LexiconName
		EnsureLeaves(cfg, omgnums.LexiconName, false)
		boardLayout, ldName, variant := game.HistoryToVariant(history)
		rules, err := game.NewBasicGameRules(cfg, history.Lexicon, boardLayout, ldName, variant)
		if err != nil {
			return nil, err
		}
		return game.NewFromHistory(history, rules, 0)
	}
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
	EnsureLeaves(cfg, lexicon, boardLayout == board.SuperCrosswordGameLayout)
	return game.NewFromHistory(history, rules, 0)
}

// EnsureLeaves fetches the leave values the engine plays a lexicon's games
// with, if they aren't on disk (super: on the 21x21 board). The engine
// never downloads them, and without them values plays by score alone. A
// game loads without them all the same: there may be none published, or no
// network, which is logged.
func EnsureLeaves(cfg *config.Config, lexicon string, super bool) {
	if err := dataloaders.EnsureGameLeaves(cfg.WGLConfig(), lexicon, super); errors.Is(err, dataloaders.ErrNotPublished) {
		log.Info().Err(err).Msg("no leave values to get")
	} else if err != nil {
		log.Warn().Err(err).Str("lexicon", lexicon).Msg("could not get the leave values")
	}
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
