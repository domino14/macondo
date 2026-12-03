//! The value net, as the engine asks it: a batch of candidates' features
//! in, each candidate's value (and, when the model has one, its spread)
//! out. The core builds the features (features.zig); an adapter runs the
//! model (ONNX Runtime in the process, or a Triton server), so the core
//! does no I/O.

const std = @import("std");
const features = @import("features.zig");

pub const Error = error{
    /// No backend can run a net in this build (a static build has no
    /// ONNX Runtime), or none was given.
    Unavailable,
    /// The model isn't there.
    ModelNotFound,
    /// The model takes another layout than the position's (another
    /// alphabet), or has no value output.
    BadModel,
    /// Running the model failed.
    EvalFailed,
    OutOfMemory,
};

/// One batch: n candidates' board planes (bytes or floats, as the model
/// takes them) and scalars, end to end.
pub const Batch = struct {
    n: usize,
    planes_u8: []const u8 = &.{},
    planes_f32: []const f32 = &.{},
    scalars: []const f32,
};

/// The net's outputs ("heads"), as the models name them.
pub const Head = enum {
    /// P(win) - P(loss) after the play.
    value,
    /// The predicted change of the spread to the game's end, tanh-scaled
    /// by features.spread_scale.
    spread,
    /// The chance the opponent bingos on their next turn.
    opp_bingo_prob,
    /// The opponent's predicted next score, in points.
    opp_score,
};

/// The model's answers for a batch, n each where asked (an empty slice:
/// not wanted), each head the model has (Evaluator.has).
pub const Outputs = struct {
    value: []f32,
    spread: []f32 = &.{},
    opp_bingo_prob: []f32 = &.{},
    opp_score: []f32 = &.{},

    pub fn of(self: Outputs, h: Head) []f32 {
        return switch (h) {
            .value => self.value,
            .spread => self.spread,
            .opp_bingo_prob => self.opp_bingo_prob,
            .opp_score => self.opp_score,
        };
    }
};

/// A model ready to evaluate. Safe to call from several threads at once.
pub const Evaluator = struct {
    ctx: *anyopaque,
    /// The board planes as bytes (else floats).
    board_bytes: bool,
    /// The model's input sizes, 0 if it doesn't say.
    planes: usize,
    scalars: usize,
    /// The heads the model has (value always).
    heads: std.EnumSet(Head),
    evalFn: *const fn (ctx: *anyopaque, batch: *const Batch, out: Outputs) Error!void,

    pub fn eval(self: *const Evaluator, batch: *const Batch, out: Outputs) Error!void {
        return self.evalFn(self.ctx, batch, out);
    }

    pub fn has(self: *const Evaluator, h: Head) bool {
        return self.heads.contains(h);
    }

    /// Whether the model reads positions of this layout.
    pub fn fits(self: *const Evaluator, lay: *const features.Layout) bool {
        return (self.planes == 0 or self.planes == lay.num_planes) and
            (self.scalars == 0 or self.scalars == lay.num_scalars);
    }
};

/// Which model: its name and version (empty: a Triton server's latest),
/// and where it is: the files (for a backend that reads them:
/// strategy/<lexicon>/models/<name>/<version>/model.onnx under the data
/// path, else strategy/default/...) or the server.
pub const ModelRef = struct {
    data_path: []const u8,
    lexicon: []const u8,
    name: []const u8,
    version: []const u8,
    /// ONNX Runtime's library (its path or name; empty: the usual name),
    /// read when the backend first loads it, and each model's threads (0:
    /// its default).
    ort_library: []const u8 = "",
    ort_threads: u32 = 0,
    /// A Triton server's HTTP address ("host:port" or "http://host:port")
    /// and whether requests to it are gzipped.
    triton_url: []const u8 = "",
    triton_gzip: bool = false,
};

/// How the engine gets an evaluator for a model. The backend keeps the
/// evaluators it opens until it is closed.
pub const Backend = struct {
    ctx: *anyopaque,
    /// A name for messages ("ort", "triton").
    name: []const u8,
    openFn: *const fn (ctx: *anyopaque, model: ModelRef) Error!*const Evaluator,
    /// Why the last open failed, in words.
    lastErrorFn: *const fn (ctx: *anyopaque) []const u8,

    pub fn open(self: *const Backend, model: ModelRef) Error!*const Evaluator {
        return self.openFn(self.ctx, model);
    }

    pub fn lastError(self: *const Backend) []const u8 {
        return self.lastErrorFn(self.ctx);
    }
};
