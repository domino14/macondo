package automatic

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"time"

	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/reflect/protoreflect"

	"github.com/domino14/macondo/ai/externalengine"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

// ParseAutoplayConfig reads an AutoplayConfig, in protojson, from `source`:
// the JSON itself if it starts with a brace, otherwise a file's path (an
// empty source is the empty config). Each of `sets`, `<path>=<value>`, then
// overrides one key: the path names it as the JSON does, dots between
// levels (`player1.botCode`; snake_case also reads), and the value is
// written as in the JSON, except that a string or a bot code needs no
// quotes. Every player's bot code must be a known one.
func ParseAutoplayConfig(source string, sets []string) (*pb.AutoplayConfig, error) {
	var data []byte
	switch trimmed := strings.TrimSpace(source); {
	case trimmed == "":
		data = []byte("{}")
	case strings.HasPrefix(trimmed, "{"):
		data = []byte(trimmed)
	default:
		var err error
		if data, err = os.ReadFile(source); err != nil {
			return nil, fmt.Errorf("reading autoplay config: %w", err)
		}
	}
	cfg := &pb.AutoplayConfig{}
	if err := protojson.Unmarshal(data, cfg); err != nil {
		return nil, fmt.Errorf("parsing autoplay config: %w", err)
	}
	if len(sets) > 0 {
		var err error
		if cfg, err = applySets(cfg, sets); err != nil {
			return nil, err
		}
	}
	if cfg.Player1 == nil {
		cfg.Player1 = &pb.AutoplayPlayerConfig{}
	}
	if cfg.Player2 == nil {
		cfg.Player2 = &pb.AutoplayPlayerConfig{}
	}
	for i, p := range []*pb.AutoplayPlayerConfig{cfg.Player1, cfg.Player2} {
		if _, ok := pb.BotRequest_BotCode_name[int32(p.BotCode)]; !ok {
			return nil, fmt.Errorf("player%d: unknown botCode %d", i+1, p.BotCode)
		}
	}
	return cfg, nil
}

// applySets overrides keys of cfg by path (ParseAutoplayConfig). The
// config goes through its JSON form, so a key is set exactly as the file
// would set it.
func applySets(cfg *pb.AutoplayConfig, sets []string) (*pb.AutoplayConfig, error) {
	data, err := protojson.Marshal(cfg)
	if err != nil {
		return nil, err
	}
	tree, err := readJSON(string(data))
	if err != nil {
		return nil, err
	}
	for _, set := range sets {
		path, text, ok := strings.Cut(set, "=")
		if !ok || path == "" {
			return nil, fmt.Errorf("-set %s: want <path>=<value>", set)
		}
		keys := strings.Split(path, ".")
		for i := range keys {
			keys[i] = jsonKey(keys[i])
		}
		fd, err := fieldAt(cfg.ProtoReflect().Descriptor(), keys)
		if err != nil {
			return nil, fmt.Errorf("-set %s: %w", set, err)
		}
		value, err := readJSON(text)
		if err != nil {
			value = text
		}
		if !fd.IsList() && (fd.Kind() == protoreflect.StringKind || fd.Kind() == protoreflect.EnumKind) {
			// Written bare, a string is the text as it stands.
			if _, quoted := value.(string); !quoted {
				value = text
			}
		}
		node := tree.(map[string]any)
		for _, key := range keys[:len(keys)-1] {
			next, ok := node[key].(map[string]any)
			if !ok {
				if _, there := node[key]; there {
					return nil, fmt.Errorf("-set %s: %s is not an object", set, key)
				}
				next = map[string]any{}
				node[key] = next
			}
			node = next
		}
		node[keys[len(keys)-1]] = value
	}
	data, err = json.Marshal(tree)
	if err != nil {
		return nil, err
	}
	out := &pb.AutoplayConfig{}
	if err := protojson.Unmarshal(data, out); err != nil {
		return nil, fmt.Errorf("-set: %w", err)
	}
	return out, nil
}

// readJSON reads one JSON value, numbers kept exact (a seed past 2^53).
func readJSON(text string) (any, error) {
	dec := json.NewDecoder(strings.NewReader(text))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return nil, err
	}
	if dec.More() {
		return nil, fmt.Errorf("more than one JSON value")
	}
	return v, nil
}

// fieldAt is the field a path of JSON names leads to from md.
func fieldAt(md protoreflect.MessageDescriptor, keys []string) (protoreflect.FieldDescriptor, error) {
	var fd protoreflect.FieldDescriptor
	for i, key := range keys {
		if i > 0 {
			if fd.Kind() != protoreflect.MessageKind || fd.IsList() || fd.IsMap() {
				return nil, fmt.Errorf("%s is not an object", strings.Join(keys[:i], "."))
			}
			md = fd.Message()
		}
		fd = md.Fields().ByJSONName(key)
		if fd == nil {
			return nil, fmt.Errorf("unknown key %s", strings.Join(keys[:i+1], "."))
		}
	}
	return fd, nil
}

// jsonKey is a key's JSON name: snake_case to lowerCamelCase, as protojson
// writes it.
func jsonKey(key string) string {
	parts := strings.Split(key, "_")
	for i := 1; i < len(parts); i++ {
		if parts[i] != "" {
			parts[i] = strings.ToUpper(parts[i][:1]) + parts[i][1:]
		}
	}
	return strings.Join(parts, "")
}

// ResolveExperimentID returns the experiment ID from the config, or generates
// one from the current timestamp and 6 random hex characters.
func ResolveExperimentID(cfg *pb.AutoplayConfig) string {
	if cfg.ExperimentId != "" {
		return cfg.ExperimentId
	}
	ts := time.Now().Format("20060102-150405")
	b := make([]byte, 3)
	rand.Read(b)
	return fmt.Sprintf("%s-%s", ts, hex.EncodeToString(b))
}

// PlayersFromConfig converts an AutoplayConfig's player configs to
// AutomaticRunnerPlayer structs.
func PlayersFromConfig(cfg *pb.AutoplayConfig) []AutomaticRunnerPlayer {
	return []AutomaticRunnerPlayer{
		playerFromProto(cfg.Player1),
		playerFromProto(cfg.Player2),
	}
}

func playerFromProto(p *pb.AutoplayPlayerConfig) AutomaticRunnerPlayer {
	if p == nil {
		return AutomaticRunnerPlayer{BotCode: pb.BotRequest_HASTY_BOT}
	}
	arp := AutomaticRunnerPlayer{
		BotCode:                      p.BotCode,
		LeaveFile:                    p.LeaveFile,
		PEGFile:                      p.PegFile,
		MinSimPlies:                  int(p.MinSimPlies),
		FixedSimPlies:                int(p.FixedSimPlies),
		SimPlays:                     int(p.SimPlays),
		SimStopRule:                  p.SimStopRule,
		SimStopCap:                   int(p.SimStopCap),
		SimPlayCap:                   int(p.SimPlayCap),
		TritonModel:                  p.TritonModel,
		SimThreads:                   int(p.SimThreads),
		StochasticStaticEval:         p.StochasticStaticEval,
		InferenceTau:                 p.InferenceTau,
		InferenceTimeSecs:            int(p.InferenceTimeSecs),
		InferenceSimIters:            int(p.InferenceSimIters),
		InferenceMaxEnumeratedLeaves: int(p.InferenceMaxEnumeratedLeaves),
		InferenceBudget:              int(p.InferenceBudget),
		InferenceTauCap:              p.InferenceTauCap,
		OracleInference:              p.OracleInference,
		QuickEndgamePlies:            int(p.QuickEndgamePlies),
		QuickEndgameMargin:           int(p.QuickEndgameMargin),
		QuickEndgameCapMs:            int(p.QuickEndgameCapMs),
		QuickEndgameNoPrune:          p.QuickEndgameNoPrune,
		NoSimEndgameLeaves:           p.NoSimEndgameLeaves,
		EndgameThreads:               int(p.EndgameThreads),
		PreendgameThreads:            int(p.PreendgameThreads),
	}
	if p.BotCode == pb.BotRequest_CUSTOM_BOT && p.ExternalEngineBinary != "" {
		arp.ExternalEngine = &externalengine.Config{
			BinaryPath: p.ExternalEngineBinary,
			ExtraArgs:  p.ExternalEngineArgs,
		}
	}
	return arp
}
