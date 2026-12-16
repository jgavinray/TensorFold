//! The Qwen4-35B-A3B FP8 checkpoint check on the CPU (xpu-flashnext --check-checkpoint): geometry, experts and PLE.
const std = @import("std");
const core = @import("core");
const ld = @import("xpu_load.zig");
const ple = @import("xpu_ple.zig");

pub const Why = core.modelopt.Why;

/// What a passing check read: expert matrices, PLE shards and bytes, the rows gathered and their digest.
pub const Report = struct {
    model: ld.geometry.Shape,
    experts: usize = 0,
    /// EXL3: trellis groups admitted (per-part width in halves, codebook always mul1).
    exl3_groups: usize = 0,
    exl3_head_halves: u16 = 0,
    exl3_mtp_halves: u16 = 0,
    ple_shards: usize = 0,
    ple_bytes: usize = 0,
    rows: usize = 0,
    width: usize = 0,
    digest: u64 = 0,
    splits: usize = 0,
};

/// The tokens the PLE check gathers: an EOS in the middle, so a chunk may start right after one.
pub fn tokens(eos: i64) [6]u32 {
    return .{ 273, 810, @intCast(eos), 485, 247, 510 };
}

/// Geometry, every expert matrix (FP8 checkpoints) and the PLE rows of `tokens`, whole and in every chunking.
pub fn check(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, why: *Why) !Report {
    const model = try ld.geometry.read(gpa, io, dir);
    var out: Report = .{ .model = model };
    if (model.format == .tfq) try @import("xpu_tfq.zig").checkCheckpoint(gpa, io, dir, model.pack);
    if (model.format == .fp8) out.experts = try experts(gpa, io, dir, model, why);
    if (model.format == .exl3) {
        try exl3(gpa, io, dir, model, &out, why);
        // The EXL3 n-gram sidecar is a trellis row table, not the MLX shard layout the
        // Ngram reader owns; Phase 3 wires its gathers. Here: validate its header only.
        try exl3Sidecar(gpa, io, dir, why);
        return out;
    }
    var ngram = try ple.Ngram.initWithFormat(gpa, io, dir, model.format);
    defer ngram.deinit();
    if (ngram.width() != model.hidden or ngram.hash.n != 3) return error.UnexpectedCheckpointPle;
    const ids = tokens(ngram.hash.eos);
    const whole = try gpa.alloc(u16, ids.len * ngram.width());
    defer gpa.free(whole);
    var history = [_]i64{ ngram.hash.eos, ngram.hash.eos };
    try ngram.rows(&history, &ids, whole);
    if (std.mem.allEqual(u16, whole, 0)) return error.EmptyPleRows;
    out.splits = try seams(gpa, &ngram, &ids, whole, history);
    out.ple_shards = ngram.hash.shards;
    out.ple_bytes = ngram.total_bytes;
    out.rows = ids.len;
    out.width = ngram.width();
    out.digest = std.hash.XxHash64.hash(0, std.mem.sliceAsBytes(whole));
    return out;
}

/// Every split of `ids` into non-empty chunks, each chunk from the history the last left, against the whole call.
pub fn seams(gpa: std.mem.Allocator, ngram: *const ple.Ngram, ids: []const u32, whole: []const u16, after: [2]i64) !usize {
    const w = ngram.width();
    const split = try gpa.alloc(u16, whole.len);
    defer gpa.free(split);
    const cuts: u64 = @as(u64, 1) << @intCast(ids.len - 1); // bit i set: a chunk starts at token i + 1
    for (0..cuts) |mask| {
        var history = [_]i64{ ngram.hash.eos, ngram.hash.eos };
        var start: usize = 0;
        for (1..ids.len + 1) |end| {
            if (end < ids.len and mask & (@as(u64, 1) << @intCast(end - 1)) == 0) continue;
            try ngram.rows(&history, ids[start..end], split[start * w .. end * w]);
            start = end;
        }
        if (!std.mem.eql(u16, whole, split) or !std.mem.eql(i64, &after, &history)) return error.PleChunkMismatch;
    }
    return cuts;
}

/// EXL3 admission: every trellis group parses from the safetensors headers (halves 2..16,
/// mul1 marker, suh/svh scales present) before any allocation. Refusals name the stem.
pub fn exl3(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, model: ld.geometry.Shape, out: *Report, why: *Why) !void {
    const st = core.safetensors;
    // Map every shard's header once; tensor names resolve across files through the index.
    var index_path_buf: [512]u8 = undefined;
    const index_path = try std.fmt.bufPrint(&index_path_buf, "{s}/model.safetensors.index.json", .{dir});
    const index_text = try std.Io.Dir.cwd().readFileAlloc(io, index_path, gpa, .limited(1 << 28));
    defer gpa.free(index_text);
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const index_parsed = try std.json.parseFromSlice(std.json.Value, arena, index_text, .{});
    defer index_parsed.deinit();
    const weight_map = try @import("checkpoint_config").index.weightMap(index_parsed.value);
    // shard file -> parsed metadata header
    var files = std.StringArrayHashMapUnmanaged(*st.Metadata).empty;
    defer {
        var it = files.iterator();
        while (it.next()) |e| e.value_ptr.*.deinit();
        files.deinit(arena);
    }
    var buf: [320]u8 = undefined;
    var groups: usize = 0;
    var min_halves: u16 = 16;
    var max_halves: u16 = 0;
    for (0..model.layers) |layer| {
        for (0..model.experts) |e| {
            for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |proj| {
                const full = try std.fmt.bufPrint(&buf, "model.language_model.layers.{d}.mlp.experts.{d}.{s}", .{ layer, e, proj });
                const halves: u16 = @intCast(try admitGroup(io, arena, &files, weight_map, dir, full, &buf, why));
                min_halves = @min(min_halves, halves);
                max_halves = @max(max_halves, halves);
                groups += 1;
            }
        }
    }
    out.exl3_groups = groups;
    out.exl3_head_halves = 12; // head_bits 6 -> 12 halves
    out.exl3_mtp_halves = 8; // mtp_bits 4 -> 8 halves
}

/// The EXL3 n-gram sidecar: v1 metadata contract (format/version/K/codebook/row_dim) and
/// the five tensors. Rows are not decoded here; the reader lands with Phase 3.
fn exl3Sidecar(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, why: *Why) !void {
    const path = try std.fs.path.join(gpa, &.{ dir, "ngram_embedding.safetensors" });
    defer gpa.free(path);
    var meta = core.safetensors.Metadata.read(gpa, io, path) catch {
        why.set("ngram_embedding.safetensors: unreadable", .{});
        return error.UnsupportedQwen4XpuFormat;
    };
    defer meta.deinit();
    const md = meta.user_metadata orelse {
        why.set("ngram sidecar: no __metadata__", .{});
        return error.UnsupportedQwen4XpuFormat;
    };
    const mdObj = switch (md) {
        .object => |o| o,
        else => {
            why.set("ngram sidecar: metadata not an object", .{});
            return error.UnsupportedQwen4XpuFormat;
        },
    };
    const expect = struct {
        fn f(o: std.json.ObjectMap, key: []const u8, value: []const u8) bool {
            const v = o.get(key) orelse return false;
            return v == .string and std.mem.eql(u8, v.string, value);
        }
    }.f;
    if (!expect(mdObj, "format", "exl3_ngram_trellis") or !expect(mdObj, "version", "1") or
        !expect(mdObj, "codebook", "mul1") or !expect(mdObj, "row_dim", "128") or
        !expect(mdObj, "K", "4") and !expect(mdObj, "K", "8"))
    {
        why.set("ngram sidecar: metadata contract mismatch", .{});
        return error.UnsupportedQwen4XpuFormat;
    }
    const base = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
    const five = [_][]const u8{ "head_bias", "head_offsets", "head_vocab_sizes", "layer_multipliers" };
    var buf: [200]u8 = undefined;
    for (five) |part| {
        const name = std.fmt.bufPrint(&buf, "{s}{s}", .{ base, part }) catch continue;
        if (meta.names.get(name) == null) {
            why.set("ngram sidecar: missing {s}", .{name});
            return error.UnsupportedQwen4XpuFormat;
        }
    }
    // trellis shards: shard_0.trellis is enough to prove the table layout here
    const shard0 = std.fmt.bufPrint(&buf, "{s}shard_0.trellis", .{base}) catch return error.OutOfMemory;
    if (meta.names.get(shard0) == null) {
        why.set("ngram sidecar: missing {s}", .{shard0});
        return error.UnsupportedQwen4XpuFormat;
    }
}

/// One trellis group: its shard header must carry trellis [K/16, N/16, 16*halves] I16,
/// suh [K] F16, svh [N] F16 and the mul1 marker. Returns the width in halves.
fn admitGroup(io: std.Io, arena: std.mem.Allocator, files: *std.StringArrayHashMapUnmanaged(*core.safetensors.Metadata), weight_map: std.json.ObjectMap, dir: []const u8, full: []const u8, buf: []u8, why: *Why) !usize {
    const st = core.safetensors;
    const headerFor = struct {
        fn f(a: std.mem.Allocator, io2: std.Io, fs: *std.StringArrayHashMapUnmanaged(*st.Metadata), wm: std.json.ObjectMap, d: []const u8, name: []const u8) !*st.Metadata {
            const shard_v = wm.get(name) orelse return error.MissingTensor;
            if (shard_v != .string) return error.MissingTensor;
            const shard = shard_v.string;
            if (fs.get(shard)) |h| return h;
            const path = try std.fs.path.join(a, &.{ d, shard });
            defer a.free(path);
            const h = try a.create(st.Metadata);
            h.* = try st.Metadata.read(a, io2, path);
            try fs.put(a, try a.dupe(u8, shard), h);
            return h;
        }
    }.f;
    const trellis_name = try std.fmt.bufPrint(buf, "{s}.trellis", .{full});
    const h = headerFor(arena, io, files, weight_map, dir, trellis_name) catch {
        why.set("{s}: trellis tensor missing", .{full});
        return error.UnsupportedQwen4XpuFormat;
    };
    const t = h.names.get(trellis_name) orelse {
        why.set("{s}: trellis tensor missing", .{full});
        return error.UnsupportedQwen4XpuFormat;
    };
    if (t.dtype != .i16 or t.shape.len < 3) {
        why.set("{s}: trellis must be I16 rank-3", .{full});
        return error.UnsupportedQwen4XpuFormat;
    }
    const words = t.shape[2];
    if (words < 16 or words > 128 or words % 8 != 0) {
        why.set("{s}: trellis words {d} outside 16..128", .{ full, words });
        return error.UnsupportedQwen4XpuFormat;
    }
    const halves: usize = words / 8;
    const suh_name = try std.fmt.bufPrint(buf, "{s}.suh", .{full});
    const suh = h.names.get(suh_name) orelse {
        why.set("{s}: missing suh scales", .{full});
        return error.UnsupportedQwen4XpuFormat;
    };
    if (suh.dtype != .f16 or suh.shape[0] != t.shape[0] * 16) {
        why.set("{s}: suh shape mismatch", .{full});
        return error.UnsupportedQwen4XpuFormat;
    }
    const svh_name = try std.fmt.bufPrint(buf, "{s}.svh", .{full});
    const svh = h.names.get(svh_name) orelse {
        why.set("{s}: missing svh scales", .{full});
        return error.UnsupportedQwen4XpuFormat;
    };
    if (svh.dtype != .f16 or svh.shape[0] != t.shape[1] * 16) {
        why.set("{s}: svh shape mismatch", .{full});
        return error.UnsupportedQwen4XpuFormat;
    }
    const marker_name = try std.fmt.bufPrint(buf, "{s}.mul1", .{full});
    if (h.names.get(marker_name) == null) {
        why.set("{s}: XPU EXL3 serves mul1 only", .{full});
        return error.UnsupportedQwen4XpuFormat;
    }
    if (halves < 2 or halves > 16) {
        why.set("{s}: halves {d} outside 2..16", .{ full, halves });
        return error.UnsupportedQwen4XpuFormat;
    }
    return halves;
}

/// Every layer's expert gate, up and down matrices as FP8 with FP32 block scales; the matrices read.
pub fn experts(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, model: ld.geometry.Shape, why: *Why) !usize {
    var store = try ld.Store.open(gpa, io, dir);
    defer store.deinit();
    var buf: [256]u8 = undefined;
    for (0..model.layers) |layer| {
        for (0..model.experts) |expert| {
            for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }, 0..) |projection, i| {
                const down = i == 2;
                const n = if (down) model.hidden else model.expert_width;
                const k = if (down) model.expert_width else model.hidden;
                const stem = try std.fmt.bufPrint(&buf, "language_model.model.layers.{d}.mlp.experts.{d}.{s}", .{ layer, expert, projection });
                _ = core.quant.fp8.read(&store, stem, n, k, .f32, why) catch |err| {
                    if (why.len == 0) why.set("{s}: {s}", .{ stem, @errorName(err) });
                    return err;
                };
            }
        }
        store.release();
    }
    return model.layers * model.experts * 3;
}
