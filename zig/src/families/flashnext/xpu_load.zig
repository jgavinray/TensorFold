//! Qwen3.8 Flash Next device weight structures and TP={1,2,4} sharded safetensors loader (Xe2 16-col DPAS tile layout).
const std = @import("std");
const core = @import("core");
const ple = @import("xpu_ple.zig");
const host_pool = @import("host_pool.zig");
const proposal_table = @import("proposal_table.zig");
const st = @import("xpu_store.zig");
const weights = @import("xpu_weights.zig");
pub const geometry = st.geometry;

pub const layers_n = st.layers_n;
pub const linear_n = st.linear_n;
pub const attn_n = st.attn_n;
pub const dims = st.dims;
pub const streams = st.streams;
pub const wide = st.wide;
pub const low = st.low;
pub const eps = st.eps;
pub const vocab = st.vocab;
pub const experts_n = st.experts_n;
pub const topk = st.topk;
pub const slots = st.slots;
pub const moe_w = st.moe_w;
pub const q_heads = st.q_heads;
pub const kv_heads = st.kv_heads;
pub const head_dim = st.head_dim;
pub const index_heads = st.index_heads;
pub const index_dim = st.index_dim;
pub const half = st.half;
pub const index_ratio = st.index_ratio;
pub const index_top = st.index_top;
pub const index_idw = st.index_idw;
pub const max_attn_slices = st.max_attn_slices;
pub const ple_layer = st.ple_layer;
pub const ple_tail_n = st.ple_tail_n;
pub const gdn_taps = st.gdn_taps;
pub const max_tp = st.max_tp;
pub const max_verify_rows = st.max_verify_rows;
pub const chunk_rows = st.chunk_rows;
pub const default_solo_rows = st.default_solo_rows;
pub const max_chunk_rows = st.max_chunk_rows;
pub const attn_tile_rows = st.attn_tile_rows;
pub const linearLayer = st.linearLayer;
pub const linearIndex = st.linearIndex;
pub const attnIndex = st.attnIndex;
pub const promote = st.promote;
pub const TpShape = st.TpShape;
pub const Kernels = st.Kernels;
pub const Dev = st.Dev;
pub const off = st.off;
pub const detectDeviceId = st.detectDeviceId;
pub const Store = st.Store;
pub const asF32 = st.asF32;
const Tensor = st.Tensor;

pub const Projection = weights.Projection;

pub const HcW = struct {
    scale: *anyopaque,
    down: Projection,
    up: Projection,
    n_down: usize,
    has_inj: i32,
};

pub const EmbedW = struct {
    w: *anyopaque,
    s: ?*anyopaque = null,
    b: ?*anyopaque = null,
    dense: bool = false,
};

pub const ColumnProjection = struct {
    first: Projection = .{},
    second: ?Projection = null,
    /// exl3: the trellis slot carrying this column projection's weights (the
    /// dense fields stay empty; consumers route through the slot).
    exl3_slot: ?*const weights.Exl3Slot = null,
};

pub const LayerW = struct {
    tfq: ?@import("xpu_tfq.zig").Weights = null,
    exl3_proj: ?weights.Exl3Slot = null,
    exl3_out: ?weights.Exl3Slot = null,
    exl3_shared: ?weights.Exl3Slot = null,
    exl3_router: ?weights.Exl3Slot = null,
    exl3_head: ?weights.Exl3Slot = null,
    exl3_attn_hc: ?weights.Exl3Slot = null,
    exl3_mlp_hc: ?weights.Exl3Slot = null,
    linear: bool,
    with_ple: bool,
    attn_hc: HcW,
    mlp_hc: HcW,
    proj: Projection,
    out: ColumnProjection,
    router: *anyopaque, // [33, 160, 8, 16] i32 packed bf16 pairs for DPAS
    cw: ?*anyopaque = null, // [gdn_conv, 4] bf16
    a_log: ?*anyopaque = null, // [nv] f32
    dt: ?*anyopaque = null, // [nv] f32
    norm: ?*anyopaque = null, // [128] bf16
    q_scale: ?*anyopaque = null, // [256] f32
    k_scale: ?*anyopaque = null, // [256] f32
    i_scale: ?*anyopaque = null, // [128] f32
    ik_scale: ?*anyopaque = null, // [128] f32
    proj_a: Projection = .{}, // exl3: the dense in_proj_a [v_heads, hidden]
    proj_b: Projection = .{}, // exl3: the dense in_proj_b [v_heads, hidden]
    ple_key: Projection = .{},
    ple_val: Projection = .{},
    ple_nk: ?*anyopaque = null, // [10240] f32
    ple_nq: ?*anyopaque = null, // [10240] f32
    ple_nc: ?*anyopaque = null, // [10240] f32
    ple_cw: ?*anyopaque = null, // [10240, 4] bf16
    routed_gate: Projection,
    routed_up: Projection,
    routed_down: Projection,
    shared_gate: Projection,
    shared_up: Projection,
    shared_down: ColumnProjection,
};

pub const MtpW = struct {
    norm_e: *anyopaque,
    norm_h: *anyopaque,
    fc_e: Projection,
    fc_h: Projection,
    layer: LayerW,
    mixer: HcW,
    draft: Projection,
    draft_lo: usize,
    draft_len: usize,
};

pub const RankWeights = struct {
    embed: EmbedW,
    inv_freq: *anyopaque,
    layers: [layers_n]LayerW,
    mixer: HcW,
    head: Projection,
    mtp: ?MtpW = null,
};

const Span = struct { from: usize, len: usize };

fn holdTriple(store: *Store, buf: []u8, prefix: []const u8) !struct { w: Tensor, s: Tensor, b: Tensor } {
    const w = try store.hold(try std.fmt.bufPrint(buf, "{s}.weight", .{prefix}));
    const s = try store.hold(try std.fmt.bufPrint(buf, "{s}.scales", .{prefix}));
    const b = try store.hold(try std.fmt.bufPrint(buf, "{s}.biases", .{prefix}));
    return .{ .w = w, .s = s, .b = b };
}

pub const PackJob = weights.PackJob;

fn uploadFull(gpa: std.mem.Allocator, pool: ?*host_pool.Pool, d: *Dev, store: *Store, prefix: []const u8, n: usize, k: usize) !Projection {
    if (d.model.qwen4()) return weights.dense(gpa, d, try weights.rows(store, prefix, n, k), n, k);
    var buf: [256]u8 = undefined;
    const t = try holdTriple(store, &buf, prefix);
    if (!t.w.is(.u32, &.{ n, k / 8 }) or !t.s.is(.bf16, &.{ n, k / 32 }) or !t.b.is(.bf16, &.{ n, k / 32 })) return error.UnexpectedTensor;
    return weights.packAndUploadQ4(gpa, pool, d, t.w.bytes, t.s.bytes, t.b.bytes, n, k);
}

fn uploadRowSlice(gpa: std.mem.Allocator, pool: ?*host_pool.Pool, d: *Dev, store: *Store, prefix: []const u8, full_n: usize, k: usize, from: usize, len: usize) !Projection {
    if (from > full_n or len > full_n - from) return error.UnexpectedTensor;
    if (d.model.qwen4()) {
        const data = try weights.rows(store, prefix, full_n, k);
        return weights.dense(gpa, d, data[from * k * 2 ..][0 .. len * k * 2], len, k);
    }
    var buf: [256]u8 = undefined;
    const t = try holdTriple(store, &buf, prefix);
    if (!t.w.is(.u32, &.{ full_n, k / 8 }) or !t.s.is(.bf16, &.{ full_n, k / 32 }) or !t.b.is(.bf16, &.{ full_n, k / 32 }) or from + len > full_n) return error.UnexpectedTensor;
    const wb = (k / 8) * 4;
    const gb = (k / 32) * 2;
    return weights.packAndUploadQ4(gpa, pool, d, t.w.bytes[from * wb ..][0 .. len * wb], t.s.bytes[from * gb ..][0 .. len * gb], t.b.bytes[from * gb ..][0 .. len * gb], len, k);
}

fn uploadColSlice(gpa: std.mem.Allocator, pool: ?*host_pool.Pool, d: *Dev, store: *Store, prefix: []const u8, n: usize, full_k: usize, col_from: usize, col_len: usize) !Projection {
    if (col_from % 32 != 0 or col_len % 32 != 0 or col_from + col_len > full_k) return error.UnexpectedTensor;
    if (d.model.qwen4()) {
        const data = try weights.rows(store, prefix, n, full_k);
        const sliced = try gpa.alloc(u8, n * col_len * 2);
        defer gpa.free(sliced);
        for (0..n) |row| @memcpy(sliced[row * col_len * 2 ..][0 .. col_len * 2], data[(row * full_k + col_from) * 2 ..][0 .. col_len * 2]);
        return weights.dense(gpa, d, sliced, n, col_len);
    }
    var buf: [256]u8 = undefined;
    const t = try holdTriple(store, &buf, prefix);
    if (!t.w.is(.u32, &.{ n, full_k / 8 }) or !t.s.is(.bf16, &.{ n, full_k / 32 }) or !t.b.is(.bf16, &.{ n, full_k / 32 })) return error.UnexpectedTensor;
    const full_wb = (full_k / 8) * 4;
    const full_gb = (full_k / 32) * 2;
    const part_wb = (col_len / 8) * 4;
    const part_gb = (col_len / 32) * 2;
    const woff = (col_from / 8) * 4;
    const goff = (col_from / 32) * 2;

    const w_host = try gpa.alloc(u8, n * part_wb);
    defer gpa.free(w_host);
    const s_host = try gpa.alloc(u8, n * part_gb);
    defer gpa.free(s_host);
    const b_host = try gpa.alloc(u8, n * part_gb);
    defer gpa.free(b_host);
    for (0..n) |r| {
        @memcpy(w_host[r * part_wb ..][0..part_wb], t.w.bytes[r * full_wb + woff ..][0..part_wb]);
        @memcpy(s_host[r * part_gb ..][0..part_gb], t.s.bytes[r * full_gb + goff ..][0..part_gb]);
        @memcpy(b_host[r * part_gb ..][0..part_gb], t.b.bytes[r * full_gb + goff ..][0..part_gb]);
    }
    return weights.packAndUploadQ4(gpa, pool, d, w_host, s_host, b_host, n, col_len);
}

fn uploadPartitions(gpa: std.mem.Allocator, pool: ?*host_pool.Pool, d: *Dev, store: *Store, prefix: []const u8, full_k: usize, rk: usize, width: usize, split: bool) !ColumnProjection {
    const start = rk * width;
    const step = if (split) width / 2 else width;
    return .{
        .first = try uploadColSlice(gpa, pool, d, store, prefix, d.model.hidden, full_k, start, step),
        .second = if (split) try uploadColSlice(gpa, pool, d, store, prefix, d.model.hidden, full_k, start + step, step) else null,
    };
}

const PartSlice = struct { suffix: []const u8, full_n: usize, spans: []const Span };

fn uploadStitched(gpa: std.mem.Allocator, pool: ?*host_pool.Pool, d: *Dev, store: *Store, prefix: []const u8, k: usize, parts: []const PartSlice) !Projection {
    var total_n: usize = 0;
    for (parts) |p| for (p.spans) |sp| {
        total_n += sp.len;
    };
    if (d.model.qwen4()) {
        const stitched = try gpa.alloc(u8, total_n * k * 2);
        defer gpa.free(stitched);
        var row: usize = 0;
        var name: [256]u8 = undefined;
        for (parts) |part| {
            const stem = try std.fmt.bufPrint(&name, "{s}{s}", .{ prefix, part.suffix });
            const data = try weights.rows(store, stem, part.full_n, k);
            for (part.spans) |span| {
                if (span.from > part.full_n or span.len > part.full_n - span.from) return error.UnexpectedTensor;
                @memcpy(stitched[row * k * 2 ..][0 .. span.len * k * 2], data[span.from * k * 2 ..][0 .. span.len * k * 2]);
                row += span.len;
            }
        }
        return weights.dense(gpa, d, stitched, total_n, k);
    }
    const wb = (k / 8) * 4;
    const gb = (k / 32) * 2;
    const w_host = try gpa.alloc(u8, total_n * wb);
    defer gpa.free(w_host);
    const s_host = try gpa.alloc(u8, total_n * gb);
    defer gpa.free(s_host);
    const b_host = try gpa.alloc(u8, total_n * gb);
    defer gpa.free(b_host);

    var row_at: usize = 0;
    var buf: [256]u8 = undefined;
    var pbuf: [256]u8 = undefined;
    for (parts) |p| {
        const full_name = try std.fmt.bufPrint(&pbuf, "{s}{s}", .{ prefix, p.suffix });
        const t = try holdTriple(store, &buf, full_name);
        if (!t.w.is(.u32, &.{ p.full_n, k / 8 }) or !t.s.is(.bf16, &.{ p.full_n, k / 32 }) or !t.b.is(.bf16, &.{ p.full_n, k / 32 })) return error.UnexpectedTensor;
        for (p.spans) |sp| {
            if (sp.from + sp.len > p.full_n) return error.UnexpectedTensor;
            @memcpy(w_host[row_at * wb ..][0 .. sp.len * wb], t.w.bytes[sp.from * wb ..][0 .. sp.len * wb]);
            @memcpy(s_host[row_at * gb ..][0 .. sp.len * gb], t.s.bytes[sp.from * gb ..][0 .. sp.len * gb]);
            @memcpy(b_host[row_at * gb ..][0 .. sp.len * gb], t.b.bytes[sp.from * gb ..][0 .. sp.len * gb]);
            row_at += sp.len;
        }
    }
    if (row_at != total_n) return error.UnexpectedTensor;
    return weights.packAndUploadQ4(gpa, pool, d, w_host, s_host, b_host, total_n, k);
}

fn uploadRoutedSliceQ4(gpa: std.mem.Allocator, pool: ?*host_pool.Pool, d: *Dev, store: *Store, prefix: []const u8, n: usize, k: usize, first_e: usize, local_e: usize) !Projection {
    var buf: [256]u8 = undefined;
    const t = try holdTriple(store, &buf, prefix);
    if (!t.w.is(.u32, &.{ d.model.experts, n, k / 8 }) or !t.s.is(.bf16, &.{ d.model.experts, n, k / 32 }) or !t.b.is(.bf16, &.{ d.model.experts, n, k / 32 })) return error.UnexpectedTensor;
    const e_wb = n * (k / 8) * 4;
    const e_gb = n * (k / 32) * 2;
    return weights.packAndUploadQ4(gpa, pool, d, t.w.bytes[first_e * e_wb ..][0 .. local_e * e_wb], t.s.bytes[first_e * e_gb ..][0 .. local_e * e_gb], t.b.bytes[first_e * e_gb ..][0 .. local_e * e_gb], local_e * n, k);
}

fn loadHcW(gpa: std.mem.Allocator, pool: ?*host_pool.Pool, d: *Dev, store: *Store, prefix: []const u8, inject: bool) !HcW {
    var buf: [256]u8 = undefined;
    const gamma = try store.hold(try std.fmt.bufPrint(&buf, "{s}.hc_norm.weight", .{prefix}));
    const scale_host = try store.normScale(gpa, gamma);
    defer gpa.free(scale_host);
    if (scale_host.len != d.model.wide()) return error.UnexpectedTensor;
    const scale_dev = try d.upload(std.mem.sliceAsBytes(scale_host));

    const down_q = if (inject)
        try uploadStitched(gpa, pool, d, store, prefix, d.model.wide(), &.{
            .{ .suffix = ".input_mix_weight_down", .full_n = d.model.low, .spans = &.{.{ .from = 0, .len = d.model.low }} },
            .{ .suffix = ".block_inject_weight", .full_n = streams, .spans = &.{.{ .from = 0, .len = streams }} },
        })
    else
        try uploadFull(gpa, pool, d, store, try std.fmt.bufPrint(&buf, "{s}.input_mix_weight_down", .{prefix}), d.model.low, d.model.wide());

    const up_q = try uploadFull(gpa, pool, d, store, try std.fmt.bufPrint(&buf, "{s}.input_mix_weight_up", .{prefix}), d.model.wide(), d.model.low);
    return .{ .scale = scale_dev, .down = down_q, .up = up_q, .n_down = if (inject) d.model.low + streams else d.model.low, .has_inj = @intFromBool(inject) };
}

fn packRouterTiles(gpa: std.mem.Allocator, d: *Dev, router_host: []const u16) !*anyopaque {
    const tiles_n = d.model.experts / 16 + 1;
    const tiles_k = d.model.hidden / 16;
    const packed_r = try gpa.alloc(u32, @as(usize, tiles_n) * tiles_k * 8 * 16);
    defer gpa.free(packed_r);
    for (0..tiles_n) |nb| {
        for (0..tiles_k) |kb| {
            const base = (nb * tiles_k + kb) * 128;
            for (0..8) |p| {
                for (0..16) |lane| {
                    const col = nb * 16 + lane;
                    if (col < d.model.experts + 1) {
                        const r_off = col * d.model.hidden + kb * 16 + p * 2;
                        const lo: u32 = router_host[r_off];
                        const hi: u32 = router_host[r_off + 1];
                        packed_r[base + p * 16 + lane] = lo | (hi << 16);
                    } else {
                        packed_r[base + p * 16 + lane] = 0;
                    }
                }
            }
        }
    }
    return d.upload(std.mem.sliceAsBytes(packed_r));
}


/// The checkpoint's EXL3 tensor prefix for a layer (the checkpoint ships
/// model.language_model.layers.N; the flashnext loader's root is its mlx twin).
fn bf16BitsOf(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    const rounded: u32 = bits + 0x7FFF + ((bits >> 16) & 1);
    return @intCast(rounded >> 16);
}

fn exl3Root(buf: []u8, root: []const u8) ![]const u8 {
    // root: language_model.model.layers.N -> model.language_model.layers.N
    const rest = std.mem.lastIndexOf(u8, root, "layers.") orelse return error.UnexpectedTensor;
    return std.fmt.bufPrint(buf, "model.language_model.{s}", .{root[rest..]});
}

fn uploadExl3Part(gpa: std.mem.Allocator, d: *Dev, store: *Store, prefix: []const u8, n: usize, k: usize, n0: usize, rk: usize, tp: usize) !weights.Exl3Part {
    // TP>1: this rank owns rows [rk*n, (rk+1)*n) of the pack's full-width tensors
    // (the pack is a TP=1 packing; each rank slices its OUTPUT dim).
    var buf: [320]u8 = undefined;
    var tr = try store.hold(try std.fmt.bufPrint(&buf, "{s}.trellis", .{prefix}));
    if (tr.dtype != .i16 or tr.rank < 3) {
        std.debug.print("EXL3 part {s}: trellis dtype={s} rank={d}\n", .{ prefix, @tagName(tr.dtype), tr.rank });
        return error.UnexpectedTensor;
    }
    const words = tr.shape[tr.rank - 1];
    if (words < 16 or words > 128 or words % 8 != 0) {
        std.debug.print("EXL3 part {s}: trellis words={d}\n", .{ prefix, words });
        return error.UnexpectedTensor;
    }
    const halves: u16 = @intCast(words / 8);
    var suh = try store.hold(try std.fmt.bufPrint(&buf, "{s}.suh", .{prefix}));
    if (suh.dtype != .f16 or (suh.shape[0] != k and suh.shape[0] != k * tp)) {
        std.debug.print("EXL3 part {s}: suh shape0={d} want k={d} (or k*tp={d})\n", .{ prefix, suh.shape[0], k, k * tp });
        return error.UnexpectedTensor;
    }
    if (tp > 1 and suh.shape[0] == k * tp) {
        // The pack keeps the FULL input width; this rank slices its input rows.
        const suh_owned = try gpa.dupe(u8, suh.bytes[rk * k * 2 ..][0 .. k * 2]);
        defer gpa.free(suh_owned);
        suh.bytes = suh_owned;
        suh.shape[0] = k;
    }
    var svh = try store.hold(try std.fmt.bufPrint(&buf, "{s}.svh", .{prefix}));
    if (svh.dtype != .f16) return error.UnexpectedTensor;
    if (tp > 1 and svh.shape[0] == n * tp) {
        // A TP=1 packing: slice this rank's OUTPUT rows. svh is [full_n] f16 and
        // tr is [full_n][words] i16; take rows [rk*n, (rk+1)*n) of each.
        const full_n = n * tp;
        const tw = tr.shape[tr.rank - 1];
        const row_bytes = tw * 2;
        if (tr.shape[0] == full_n) {
            // trellis is [k/16][n/16][words]: slice the N-TILE axis (shape[1])
            const k_tiles = tr.shape[0] / 16;
            _ = k_tiles;
        }
        var tr_local = tr;
        if (tr.rank >= 3 and tr.shape[1] == full_n / 16) {
            // [k/16][n/16][words]: compact this rank's n-tile range. The gather
            // runs DEVICE-side (upload the full tensor, then per-k-tile D2D
            // copies) - a 190MB host-side gather segfaulted in the DMA path.
            const k_tiles = tr.shape[0];
            const tiles = n / 16;
            const tile_lo = rk * tiles;
            const full_dev = try d.upload(tr.bytes);
            const slice_dev = try d.allocBuf(k_tiles * tiles * row_bytes);
            const src_stride = tr.shape[1] * row_bytes;
            for (0..k_tiles) |kt| {
                const src: *anyopaque = @ptrFromInt(@intFromPtr(full_dev) + kt * src_stride + tile_lo * row_bytes);
                const dst: *anyopaque = @ptrFromInt(@intFromPtr(slice_dev) + kt * tiles * row_bytes);
                try d.copy(dst, src, tiles * row_bytes);
            }
            try d.sync();
            if (@import("sys").environment.read(bool, "XPU_LOAD_TRACE", false) catch false) {
                if (d.staging.len == 0) {
                    const cap: usize = 8 << 20;
                    d.staging = @as([*]u8, @ptrCast(try d.g.hostAlloc(cap)))[0..cap];
                }
                try d.copy(d.staging.ptr, slice_dev, @min(d.staging.len, 4096));
                try d.sync();
                std.debug.print("EXL3 gatherchk {s}: head={x:0>16}\n", .{ prefix, std.hash.XxHash64.hash(0, d.staging[0..4096]) });
            }
            d.freeBuf(full_dev, tr.bytes.len);
            tr_local.bytes = @as([*]u8, @ptrCast(slice_dev))[0 .. k_tiles * tiles * row_bytes];
            tr_local.shape[1] = tiles;
            tr = tr_local;
            // The device slice is already resident: skip the host upload below.
            _ = try store.hold(try std.fmt.bufPrint(&buf, "{s}.mul1", .{prefix}));
            const zeros_k = try gpa.alloc(u8, 16 * k * 2);
            defer gpa.free(zeros_k);
            @memset(zeros_k, 0);
            const zeros_n = try gpa.alloc(u8, 16 * n * 4);
            defer gpa.free(zeros_n);
            @memset(zeros_n, 0);
            return .{
                .tr = slice_dev,
                .suh = try d.upload(suh.bytes),
                .svh = try d.upload(svh.bytes),
                .xt = try d.upload(zeros_k),
                .yf = try d.upload(zeros_n),
                .n = n,
                .k = k,
                .n0 = n0,
                .halves = halves,
            };
        } else if (tr.shape[0] == full_n) {
            const tr_owned = try gpa.dupe(u8, tr.bytes[rk * n * row_bytes ..][0 .. n * row_bytes]);
            defer gpa.free(tr_owned);
            tr.bytes = tr_owned;
        } else if (tr.rank >= 3 and tr.shape[0] == k * tp / 16 and tr.shape[1] == n / 16 and tp > 1) {
            if (@import("sys").environment.read(bool, "XPU_LOAD_TRACE", false) catch false) {
                std.debug.print("EXL3 ktile {s}: shape={d}x{d}x{d} k={d} n={d}\n", .{ prefix, tr.shape[0], tr.shape[1], tr.shape[2], k, n });
                var snan: usize = 0;
                for (0..@min(suh.bytes.len / 2, 4096)) |i| {
                    const b: u16 = std.mem.readInt(u16, suh.bytes[i * 2 ..][0..2], .little);
                    if ((b >> 10) & 0x1F == 0x1F and b & 0x3FF != 0) snan += 1;
                }
                std.debug.print("EXL3 suhnan {s} rk={d}: nan={d} of {d}\n", .{ prefix, rk, snan, @min(suh.bytes.len / 2, 4096) });
            }
            if (rk == 0 and std.mem.indexOf(u8, prefix, "layers.0.linear_attn.out_proj") != null and @import("sys").environment.read(bool, "XPU_OUTPROJ_AB", false) catch false) {
                const words_ab = tr.shape[2];
                const halves_ab: u16 = @intCast(words_ab / 8);
                const k_full = k * tp;
                const tr_i16: []const i16 = @alignCast(std.mem.bytesAsSlice(i16, tr.bytes));
                const suh_f16 = try gpa.alloc(f16, k_full);
                defer gpa.free(suh_f16);
                for (suh_f16, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u16, suh.bytes[i * 2 ..][0..2], .little));
                const svh_f16 = try gpa.alloc(f16, n);
                defer gpa.free(svh_f16);
                for (svh_f16, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u16, svh.bytes[i * 2 ..][0..2], .little));
                const w_ab: core.exl3_format.Width = .{ .halves = halves_ab };
                const out_full = try gpa.alloc(f64, k_full * n);
                defer gpa.free(out_full);
                const scratch_full = try gpa.alloc(f64, 2 * k_full * n);
                defer gpa.free(scratch_full);
                core.exl3_format.dequantize(w_ab, .mul1, tr_i16, k_full / 16, n / 16, suh_f16, svh_f16, out_full, scratch_full);
                const k_tiles_ab = k / 16;
                const row_bytes_ab = words_ab * 2;
                const tr_slice_bytes = try gpa.alloc(u8, k_tiles_ab * (n / 16) * row_bytes_ab);
                defer gpa.free(tr_slice_bytes);
                const src_stride_ab = (n / 16) * row_bytes_ab;
                for (0..k_tiles_ab) |kt| {
                    const src = tr.bytes[kt * src_stride_ab ..][0 .. (n / 16) * row_bytes_ab];
                    @memcpy(tr_slice_bytes[kt * (n / 16) * row_bytes_ab ..][0 .. (n / 16) * row_bytes_ab], src);
                }
                const suh_slice = try gpa.alloc(f16, k);
                defer gpa.free(suh_slice);
                for (0..k) |i| suh_slice[i] = suh_f16[i];
                const tr_slice_i16: []const i16 = @alignCast(std.mem.bytesAsSlice(i16, tr_slice_bytes));
                const out_slice = try gpa.alloc(f64, k * n);
                defer gpa.free(out_slice);
                const scratch_slice = try gpa.alloc(f64, 2 * k * n);
                defer gpa.free(scratch_slice);
                core.exl3_format.dequantize(w_ab, .mul1, tr_slice_i16, k_tiles_ab, n / 16, suh_slice, svh_f16, out_slice, scratch_slice);
                var worst: f64 = 0;
                var mismatches: usize = 0;
                var checked: usize = 0;
                for (0..k) |r| {
                    if (r % 7 != 0) continue;
                    for (0..n) |c| {
                        if (c % 13 != 0) continue;
                        checked += 1;
                        const va = out_slice[@as(usize, r) * n + c];
                        const vb = out_full[@as(usize, r) * n + c];
                        const dv = @abs(va - vb);
                        if (dv > worst) worst = dv;
                        if (dv > 1e-9) mismatches += 1;
                    }
                }
                std.debug.print("AB {s} rk={d}: checked={d} mismatches={d} worst={d:.6}\n", .{ prefix, rk, checked, mismatches, worst });
            }
            // [full k/16 tiles][rank-local n/16 tiles][words]: this rank's K-TILE
            // range (the input dim is full in the pack, rank-sliced in the part).
            const k_tiles = tr.shape[0] / tp;
            const kt_lo = rk * k_tiles;
            const kt_bytes = k_tiles * tr.shape[1] * row_bytes;
            const tr_rows = try gpa.alloc(u8, kt_bytes);
            defer gpa.free(tr_rows);
            @memcpy(tr_rows, tr.bytes[kt_lo * tr.shape[1] * row_bytes ..][0 .. kt_bytes]);
            tr_local.bytes = tr_rows;
            tr_local.shape[0] = k_tiles;
            tr = tr_local;
        }
        const svh_owned = try gpa.dupe(u8, svh.bytes[rk * n * 2 ..][0 .. n * 2]);
        defer gpa.free(svh_owned);
        // Retarget the held handles to the slices; the store's originals stay held.
        svh.bytes = svh_owned;
        svh.shape[0] = n;
    } else if (tp > 1 and svh.shape[0] == n) {
        if (@import("sys").environment.read(bool, "XPU_LOAD_TRACE", false) catch false) {
            std.debug.print("EXL3 ranklocal {s}: svh={d} n={d} k={d}\n", .{ prefix, svh.shape[0], n, k });
        }
        // The pack ships this tensor's svh rank-local (out_proj/o_proj family):
        // the k axis is still full-width, so slice suh and the k-tile range.
        if (rk == 0 and std.mem.indexOf(u8, prefix, "layers.0.linear_attn.out_proj") != null and @import("sys").environment.read(bool, "XPU_OUTPROJ_AB", false) catch false) {
            std.debug.print("AB ENTER {s}\n", .{prefix});
            const words_ab = tr.shape[2];
            const halves_ab: u16 = @intCast(words_ab / 8);
            const k_full = k * tp;
            const tr_i16: []const i16 = @alignCast(std.mem.bytesAsSlice(i16, tr.bytes));
            const suh_f16 = try gpa.alloc(f16, k_full);
            defer gpa.free(suh_f16);
            for (suh_f16, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u16, suh.bytes[i * 2 ..][0..2], .little));
            const svh_f16 = try gpa.alloc(f16, n);
            defer gpa.free(svh_f16);
            for (svh_f16, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u16, svh.bytes[i * 2 ..][0..2], .little));
            const w_ab: core.exl3_format.Width = .{ .halves = halves_ab };
            const out_full = try gpa.alloc(f64, k_full * n);
            defer gpa.free(out_full);
            const scratch_full = try gpa.alloc(f64, 2 * k_full * n);
            defer gpa.free(scratch_full);
            core.exl3_format.dequantize(w_ab, .mul1, tr_i16, k_full / 16, n / 16, suh_f16, svh_f16, out_full, scratch_full);
            const k_tiles_ab = k / 16;
            const row_bytes_ab = words_ab * 2;
            const tr_slice_bytes = try gpa.alloc(u8, k_tiles_ab * (n / 16) * row_bytes_ab);
            defer gpa.free(tr_slice_bytes);
            const src_stride_ab = (n / 16) * row_bytes_ab;
            for (0..k_tiles_ab) |kt| {
                const src = tr.bytes[kt * src_stride_ab ..][0 .. (n / 16) * row_bytes_ab];
                @memcpy(tr_slice_bytes[kt * (n / 16) * row_bytes_ab ..][0 .. (n / 16) * row_bytes_ab], src);
            }
            const suh_slice = try gpa.alloc(f16, k);
            defer gpa.free(suh_slice);
            for (0..k) |i| suh_slice[i] = suh_f16[i];
            const tr_slice_i16: []const i16 = @alignCast(std.mem.bytesAsSlice(i16, tr_slice_bytes));
            const out_slice = try gpa.alloc(f64, k * n);
            defer gpa.free(out_slice);
            const scratch_slice = try gpa.alloc(f64, 2 * k * n);
            defer gpa.free(scratch_slice);
            core.exl3_format.dequantize(w_ab, .mul1, tr_slice_i16, k_tiles_ab, n / 16, suh_slice, svh_f16, out_slice, scratch_slice);
            var worst: f64 = 0;
            var mismatches: usize = 0;
            var checked: usize = 0;
            for (0..k) |r| {
                if (r % 7 != 0) continue;
                for (0..n) |c| {
                    if (c % 13 != 0) continue;
                    checked += 1;
                    const va = out_slice[@as(usize, r) * n + c];
                    const vb = out_full[@as(usize, r) * n + c];
                    const dv = @abs(va - vb);
                    if (dv > worst) worst = dv;
                    if (dv > 1e-9) mismatches += 1;
                }
            }
            std.debug.print("AB {s} rk={d}: checked={d} mismatches={d} worst={d:.6}\n", .{ prefix, rk, checked, mismatches, worst });
        }
        if (suh.shape[0] == k * tp) {
            if (@import("sys").environment.read(bool, "XPU_LOAD_TRACE", false) catch false) {
                std.debug.print("EXL3 suhsrc {s} rk={d}: b0..7={x:0>16}\n", .{ prefix, rk, std.mem.readInt(u64, suh.bytes[0..8], .little) });
            }
            const suh_owned = try gpa.dupe(u8, suh.bytes[rk * k * 2 ..][0 .. k * 2]);
            defer gpa.free(suh_owned);
            suh.bytes = suh_owned;
            suh.shape[0] = k;
        }
        if (@import("sys").environment.read(bool, "XPU_LOAD_TRACE", false) catch false) {
            var snan: usize = 0;
            for (0..@min(suh.bytes.len / 2, 4096)) |i| {
                const b: u16 = std.mem.readInt(u16, suh.bytes[i * 2 ..][0..2], .little);
                if ((b >> 10) & 0x1F == 0x1F and b & 0x3FF != 0) snan += 1;
            }
            std.debug.print("EXL3 suhnan {s} rk={d}: nan={d} of {d}\n", .{ prefix, rk, snan, @min(suh.bytes.len / 2, 4096) });
        }
        if (tr.rank >= 3 and tr.shape[0] == k * tp / 16 and tr.shape[1] == n / 16) {

            const row_bytes2 = tr.shape[2] * 2;
            if (@import("sys").environment.read(bool, "XPU_LOAD_TRACE", false) catch false) {
                std.debug.print("EXL3 src {s} rk={d}: shape={d}x{d}x{d} b0..15={x:0>32}\n", .{ prefix, rk, tr.shape[0], tr.shape[1], tr.shape[2], std.mem.readInt(u128, tr.bytes[0..16], .little) });
            }
            const k_tiles = tr.shape[0] / tp;
            const kt_lo = rk * k_tiles;
            const kt_bytes = k_tiles * tr.shape[1] * row_bytes2;
            const tr_rows = try gpa.alloc(u8, kt_bytes);
            defer gpa.free(tr_rows);
            @memcpy(tr_rows, tr.bytes[kt_lo * tr.shape[1] * row_bytes2 ..][0 .. kt_bytes]);
            if (@import("sys").environment.read(bool, "XPU_LOAD_TRACE", false) catch false) {
                std.debug.print("EXL3 ktilechk {s} rk={d}: b0..15={x:0>32} len={d}\n", .{ prefix, rk, std.mem.readInt(u128, tr_rows[0..16], .little), kt_bytes });
            }
            var tr_local2 = tr;
            tr_local2.bytes = tr_rows;
            tr_local2.shape[0] = k_tiles;
            tr = tr_local2;
        }
    } else if (svh.shape[0] != n) {
        std.debug.print("EXL3 part {s}: svh shape0={d} want n={d}\n", .{ prefix, svh.shape[0], n });
        return error.UnexpectedTensor;
    }
    _ = try store.hold(try std.fmt.bufPrint(&buf, "{s}.mul1", .{prefix}));
    const zeros_k = try gpa.alloc(u8, 16 * k * 2);
    defer gpa.free(zeros_k);
    @memset(zeros_k, 0);
    const zeros_n = try gpa.alloc(u8, 16 * n * 4);
    defer gpa.free(zeros_n);
    @memset(zeros_n, 0);
    if (@import("sys").environment.read(bool, "XPU_LOAD_TRACE", false) catch false) {
        std.debug.print("EXL3 up {s}: tr={d} suh={d} svh={d} trptr={*}\n", .{ prefix, tr.bytes.len, suh.bytes.len, svh.bytes.len, tr.bytes.ptr });
    }
    return .{
        .tr = try d.upload(tr.bytes),
        .suh = try d.upload(suh.bytes),
        .svh = try d.upload(svh.bytes),
        .xt = try d.upload(zeros_k),
        .yf = try d.upload(zeros_n),
        .n = n,
        .k = k,
        .n0 = n0,
        .halves = halves,
    };
}

/// One fused EXL3 slot from a list of (name, n, k) parts; parts stack on N.
/// `full_base`/`full_len` describe the part's rows in the PACK's full-width
/// tensor when the pack stores it unsplit: this rank takes
/// [full_base + rk*full_len/tp, full_base + (rk+1)*full_len/tp). When null the
/// part's rows are the pack's own rank-local rows (n at TP=1 packing).
fn uploadExl3Slot(gpa: std.mem.Allocator, d: *Dev, store: *Store, root_exl3: []const u8, rk: usize, tp: usize, parts: []const struct { name: []const u8, n: usize, k: usize, full_base: ?usize = null, full_len: ?usize = null }) !weights.Exl3Slot {
    var out: std.ArrayList(weights.Exl3Part) = .empty;
    errdefer out.deinit(gpa);
    var buf: [320]u8 = undefined;
    var n0: usize = 0;
    var nt: usize = 0;
    for (parts) |p| {
        const prefix = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ root_exl3, p.name });
        const part = if (p.full_base) |fb|
            try uploadExl3PartFull(gpa, d, store, prefix, p.n, p.k, n0, rk, tp, fb, p.full_len orelse p.n * tp)
        else
            try uploadExl3Part(gpa, d, store, prefix, p.n, p.k, n0, rk, tp);
        try out.append(gpa, part);
        n0 += p.n;
        nt += p.n;
    }
    nt = std.mem.alignForward(usize, nt, 128);
    return .{ .parts = try out.toOwnedSlice(gpa), .nt = nt };
}

/// uploadExl3Part for a pack-stored FULL-width tensor: this rank's rows are
/// [full_base + rk*(full_len/tp), full_base + (rk+1)*(full_len/tp)).
fn uploadExl3PartFull(gpa: std.mem.Allocator, d: *Dev, store: *Store, prefix: []const u8, n: usize, k: usize, n0: usize, rk: usize, tp: usize, full_base: usize, full_len: usize) !weights.Exl3Part {
    var buf: [320]u8 = undefined;
    var tr = try store.hold(try std.fmt.bufPrint(&buf, "{s}.trellis", .{prefix}));
    if (tr.dtype != .i16 or tr.rank < 3) return error.UnexpectedTensor;
    const words = tr.shape[tr.rank - 1];
    if (words < 16 or words > 128 or words % 8 != 0) return error.UnexpectedTensor;
    const halves: u16 = @intCast(words / 8);
    var suh = try store.hold(try std.fmt.bufPrint(&buf, "{s}.suh", .{prefix}));
    if (suh.dtype != .f16 or (suh.shape[0] != k and suh.shape[0] != k * tp)) return error.UnexpectedTensor;
    var svh = try store.hold(try std.fmt.bufPrint(&buf, "{s}.svh", .{prefix}));
    if (svh.dtype != .f16) return error.UnexpectedTensor;
    if (@import("sys").environment.read(bool, "XPU_LOAD_TRACE", false) catch false) {
        std.debug.print("EXL3 part {s}: tr={d}x{d}x{d} suh={d} svh={d} n={d} k={d}\n", .{ prefix, tr.shape[0], tr.shape[1], tr.shape[2], suh.shape[0], svh.shape[0], n, k });
    }
        if (rk == 0 and std.mem.indexOf(u8, prefix, "layers.0.") != null and @import("sys").environment.read(bool, "XPU_OUTPROJ_AB", false) catch false) {
            // Host A/B: dequantize the full pack (TP=1 view) and this rank's
            // slice; the slice's rows must equal the full's matching block.
            const words_ab = tr.shape[2];
            const halves_ab: u16 = @intCast(words_ab / 8);
            const k_full = k * tp;
            const tr_i16: []const i16 = @alignCast(std.mem.bytesAsSlice(i16, tr.bytes));
            const suh_f16 = try gpa.alloc(f16, k_full);
            defer gpa.free(suh_f16);
            for (suh_f16, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u16, suh.bytes[i * 2 ..][0..2], .little));
            const svh_f16 = try gpa.alloc(f16, n);
            defer gpa.free(svh_f16);
            for (svh_f16, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u16, svh.bytes[i * 2 ..][0..2], .little));
            const out_full = try gpa.alloc(f64, k_full * n);
            defer gpa.free(out_full);
            const scratch_full = try gpa.alloc(f64, 2 * k_full * n);
            defer gpa.free(scratch_full);
            const w_ab: core.exl3_format.Width = .{ .halves = halves_ab };
            core.exl3_format.dequantize(w_ab, .mul1, tr_i16, k_full / 16, n / 16, suh_f16, svh_f16, out_full, scratch_full);
            // The rank slice: k rows [rk*k, (rk+1)*k) -> k-tiles [rk*k/16, ...)
            const k_tiles_ab = k / 16;
            const kt_lo_ab = rk * k_tiles_ab;
            const row_bytes_ab = words_ab * 2;
            const tr_slice_bytes = try gpa.alloc(u8, k_tiles_ab * (n / 16) * row_bytes_ab);
            defer gpa.free(tr_slice_bytes);
            const src_stride_ab = (n / 16) * row_bytes_ab;
            for (0..k_tiles_ab) |kt| {
                const src = tr.bytes[(kt_lo_ab + kt) * src_stride_ab ..][0 .. (n / 16) * row_bytes_ab];
                @memcpy(tr_slice_bytes[kt * (n / 16) * row_bytes_ab ..][0 .. (n / 16) * row_bytes_ab], src);
            }
            const suh_slice = try gpa.alloc(f16, k);
            defer gpa.free(suh_slice);
            for (0..k) |i| suh_slice[i] = suh_f16[rk * k + i];
            const tr_slice_i16: []const i16 = @alignCast(std.mem.bytesAsSlice(i16, tr_slice_bytes));
            const out_slice = try gpa.alloc(f64, k * n);
            defer gpa.free(out_slice);
            const scratch_slice = try gpa.alloc(f64, 2 * k * n);
            defer gpa.free(scratch_slice);
            core.exl3_format.dequantize(w_ab, .mul1, tr_slice_i16, k_tiles_ab, n / 16, suh_slice, svh_f16, out_slice, scratch_slice);
            // Compare (sampled): slice row r, col c must equal full row (rk*k + r), col c.
            var worst: f64 = 0;
            var mismatches: usize = 0;
            var checked: usize = 0;
            for (0..k) |r| {
                if (r % 7 != 0) continue;
                for (0..n) |c| {
                    if (c % 13 != 0) continue;
                    checked += 1;
                    const va = out_slice[@as(usize, r) * n + c];
                    const vb = out_full[@as(usize, (rk * k + r)) * n + c];
                    const dv = @abs(va - vb);
                    if (dv > worst) worst = dv;
                    if (dv > 1e-9) mismatches += 1;
                }
            }
            std.debug.print("AB {s} rk={d}: checked={d} mismatches={d} worst={d:.6}\n", .{ prefix, rk, checked, mismatches, worst });
        }
    const per = full_len / tp;
    const row_lo = full_base + rk * per;
    // trellis: [k/16 tiles][n/16 tiles][words] — slice the N-TILE axis (shape[1])
    const tiles = per / 16;
    const tile_lo = row_lo / 16;
    const k_tiles = tr.shape[0];
    const row_bytes = tr.shape[2] * 2;
    const src_row_stride = tr.shape[1] * row_bytes;
    if (tr.shape[1] >= tile_lo + tiles) {
        if (@import("sys").environment.read(bool, "XPU_LOAD_TRACE", false) catch false) {
            std.debug.print("EXL3 gather {s}: k_tiles={d} tiles={d} tile_lo={d}\n", .{ prefix, k_tiles, tiles, tile_lo });
        }
        const tr_rows = try gpa.alloc(u8, k_tiles * tiles * row_bytes);
        defer gpa.free(tr_rows);
        for (0..k_tiles) |kt| {
            const src = tr.bytes[kt * src_row_stride + tile_lo * row_bytes ..][0 .. tiles * row_bytes];
            @memcpy(tr_rows[kt * tiles * row_bytes ..][0 .. tiles * row_bytes], src);
        }
        tr.bytes = tr_rows;
        tr.shape[1] = tiles;
    }
    // svh: the pack tensor covers [0, svh.shape[0]); slice absolute rows
    if (svh.shape[0] >= row_lo + per) {
        const svh_rows = try gpa.dupe(u8, svh.bytes[row_lo * 2 ..][0 .. per * 2]);
        defer gpa.free(svh_rows);
        svh.bytes = svh_rows;
        svh.shape[0] = per;
    } else if (svh.shape[0] == n) {
        // already rank-local
    } else {
        std.debug.print("EXL3 full part {s}: svh shape0={d} covers {d}+{d}?\n", .{ prefix, svh.shape[0], row_lo, per });
        return error.UnexpectedTensor;
    }
    // suh: full input width sliced per rank
    if (suh.shape[0] == k * tp) {
        const suh_rows = try gpa.dupe(u8, suh.bytes[rk * k * 2 ..][0 .. k * 2]);
        defer gpa.free(suh_rows);
        suh.bytes = suh_rows;
        suh.shape[0] = k;
    }
    _ = try store.hold(try std.fmt.bufPrint(&buf, "{s}.mul1", .{prefix}));
    const zeros_k = try gpa.alloc(u8, 16 * k * 2);
    defer gpa.free(zeros_k);
    @memset(zeros_k, 0);
    const zeros_n = try gpa.alloc(u8, 16 * n * 4);
    defer gpa.free(zeros_n);
    @memset(zeros_n, 0);
    return .{
        .tr = try d.upload(tr.bytes),
        .suh = try d.upload(suh.bytes),
        .svh = try d.upload(svh.bytes),
        .xt = try d.upload(zeros_k),
        .yf = try d.upload(zeros_n),
        .n = n,
        .k = k,
        .n0 = n0,
        .halves = halves,
    };
}

fn loadLayerRank(gpa: std.mem.Allocator, pool: ?*host_pool.Pool, d: *Dev, store: *Store, root: []const u8, linear: bool, with_ple: bool, shp: TpShape, rk: usize) !LayerW {
    var buf: [256]u8 = undefined;
    var pbuf: [256]u8 = undefined;

    const attn_hc = try loadHcW(gpa, pool, d, store, try std.fmt.bufPrint(&pbuf, "{s}.attn_hyper_connection", .{root}), true);
    const mlp_hc = try loadHcW(gpa, pool, d, store, try std.fmt.bufPrint(&pbuf, "{s}.mlp_hyper_connection", .{root}), true);

    var mlp_buf: [160]u8 = undefined;
    const mlp_root = try std.fmt.bufPrint(&mlp_buf, "{s}.mlp", .{root});

    const router_host = try gpa.alloc(u16, (d.model.experts + 1) * d.model.hidden);
    defer gpa.free(router_host);
    const gate_t = try store.hold(try std.fmt.bufPrint(&buf, "{s}.gate.weight", .{mlp_root}));
    // EXL3 packs keep the fp32-accumulation glue at fp16; the mlx packs use bf16.
    if (!gate_t.is(.bf16, &.{ d.model.experts, d.model.hidden }) and !(d.model.format == .exl3 and gate_t.is(.f16, &.{ d.model.experts, d.model.hidden }))) return error.UnexpectedTensor;
    if (gate_t.dtype == .f16) {
        for (0..d.model.experts * d.model.hidden) |i| {
            const h: u16 = std.mem.readInt(u16, gate_t.bytes[i * 2 ..][0..2], .little);
            router_host[i] = bf16BitsOf(@floatCast(@as(f16, @bitCast(h))));
        }
    } else {
        @memcpy(std.mem.sliceAsBytes(router_host[0 .. d.model.experts * d.model.hidden]), gate_t.bytes);
    }

    const sg_w_name = try std.fmt.bufPrint(&buf, "{s}.shared_expert_gate.weight", .{mlp_root});
    const sg_w_t = try store.hold(sg_w_name);
    if (sg_w_t.dtype == .bf16 or (d.model.format == .exl3 and sg_w_t.dtype == .f16)) {
        if (!sg_w_t.is(sg_w_t.dtype, &.{ 1, d.model.hidden })) return error.UnexpectedTensor;
        if (sg_w_t.dtype == .f16) {
            for (0..d.model.hidden) |i| {
                const h: u16 = std.mem.readInt(u16, sg_w_t.bytes[i * 2 ..][0..2], .little);
                router_host[d.model.experts * d.model.hidden + i] = bf16BitsOf(@floatCast(@as(f16, @bitCast(h))));
            }
        } else {
            @memcpy(std.mem.sliceAsBytes(router_host[d.model.experts * d.model.hidden ..]), sg_w_t.bytes);
        }
    } else {
        const sg_prefix = try std.fmt.bufPrint(&pbuf, "{s}.shared_expert_gate", .{mlp_root});
        const sg = try holdTriple(store, &buf, sg_prefix);
        try ple.dequantRow(sg.w.bytes, sg.s.bytes, sg.b.bytes, d.model.hidden, 0, 1.0, router_host[d.model.experts * d.model.hidden ..][0..d.model.hidden]);
    }
    const router_dev = try packRouterTiles(gpa, d, router_host);

    var lw: LayerW = .{
        .linear = linear,
        .with_ple = with_ple,
        .attn_hc = attn_hc,
        .mlp_hc = mlp_hc,
        .proj = .{},
        .out = .{},
        .router = router_dev,
        .routed_gate = .{},
        .routed_up = .{},
        .routed_down = .{},
        .shared_gate = .{},
        .shared_up = .{},
        .shared_down = .{},
    };

    const attention_rank = if (shp.reducesAttention()) rk else 0;
    if (d.model.format == .exl3) {
        var ebuf: [256]u8 = undefined;
        const eroot = try exl3Root(&ebuf, root);
        // fused attention input (qkv + z) as one slot; out projection; HC down/upmix;
        // shared expert gate/up; routed down. Part n/k from the shape, same as fp8's.
        if (linear) {
            // The pack fuses q and k with v in in_proj_qkv (2*qk + v rows) and keeps z
            // separate. The pack stores FULL widths: q|k rows [0, 2*full_nk*128),
            // v rows [2*full_nk*128, 2*full_nk*128 + full_nv*128). This rank's q and k
            // are contiguous halves of the q|k span; v is a separate full-width span.
            const full_nk = d.model.v_heads / 2; // linear_num_key_heads = value_heads/2
            const full_nv = d.model.v_heads;
            // The pack's qkv row order is q[0,qk) | k[qk,2qk) | v[2qk,2qk+v). The
            // engine's rank split is contiguous WITHIN each component, so the fused
            // qkv part is uploaded as three sub-parts with their own full bases.
            lw.exl3_proj = try uploadExl3Slot(gpa, d, store, eroot, rk, shp.tp, &.{
                .{ .name = "linear_attn.in_proj_qkv", .n = full_nk * 128 / shp.tp, .k = d.model.hidden, .full_base = 0, .full_len = full_nk * 128 },
                .{ .name = "linear_attn.in_proj_qkv", .n = full_nk * 128 / shp.tp, .k = d.model.hidden, .full_base = full_nk * 128, .full_len = full_nk * 128 },
                .{ .name = "linear_attn.in_proj_qkv", .n = full_nv * 128 / shp.tp, .k = d.model.hidden, .full_base = 2 * full_nk * 128, .full_len = full_nv * 128 },
                .{ .name = "linear_attn.in_proj_z", .n = full_nv * 128 / shp.tp, .k = d.model.hidden, .full_base = 0, .full_len = full_nv * 128 },
            });
            // The pack keeps the GDN gate/decay projections at source precision;
            // each rank takes its v-head rows (the mlx path's ba_spans).
            var abuf: [256]u8 = undefined;
            lw.proj_a = try uploadRowSlice(gpa, pool, d, store, try std.fmt.bufPrint(&abuf, "{s}.linear_attn.in_proj_a", .{eroot}), d.model.v_heads, d.model.hidden, attention_rank * shp.nv, shp.nv);
            lw.proj_b = try uploadRowSlice(gpa, pool, d, store, try std.fmt.bufPrint(&abuf, "{s}.linear_attn.in_proj_b", .{eroot}), d.model.v_heads, d.model.hidden, attention_rank * shp.nv, shp.nv);
            lw.exl3_out = try uploadExl3Slot(gpa, d, store, eroot, rk, shp.tp, &.{
                .{ .name = "linear_attn.out_proj", .n = d.model.hidden, .k = full_v_attn(shp) },
            });
        } else {
            // Full-attention layers: q/k/v + the indexer's qk projection fused as the
            // input slot; o_proj as the output slot. Widths are the pack's own svh.
            // Full-attention pack widths are full-width per component; the engine
            // slices q and v by attention_tp but keeps k at full heads... no: the
            // pack stores q[heads*512] | k[512] | v[512] | indexer[640] rows, each
            // full-width. This rank takes its contiguous share of q; k/v/indexer
            // stay full (attention reduces only q and v heads).
            // Each self-attn component is its own pack tensor at full width; the
            // original path slices [rk*n, (rk+1)*n) per rank.
            lw.exl3_proj = try uploadExl3Slot(gpa, d, store, eroot, rk, shp.tp, &.{
                .{ .name = "self_attn.q_proj", .n = shp.nq * 512, .k = d.model.hidden },
                .{ .name = "self_attn.k_proj", .n = shp.nkv * 256, .k = d.model.hidden },
                .{ .name = "self_attn.v_proj", .n = shp.nkv * 256, .k = d.model.hidden },
                .{ .name = "self_attn.indexer.index_qk_proj", .n = 640, .k = d.model.hidden },
            });
            lw.exl3_out = try uploadExl3Slot(gpa, d, store, eroot, rk, shp.tp, &.{
                .{ .name = "self_attn.o_proj", .n = d.model.hidden, .k = shp.nq * 256 },
            });
        }
        lw.exl3_shared = try uploadExl3Slot(gpa, d, store, eroot, rk, shp.tp, &.{
            .{ .name = "mlp.shared_expert.gate_proj", .n = d.model.expert_width, .k = d.model.hidden },
            .{ .name = "mlp.shared_expert.up_proj", .n = d.model.expert_width, .k = d.model.hidden },
            .{ .name = "mlp.shared_expert.down_proj", .n = d.model.hidden, .k = d.model.expert_width },
        });
        // The router ships as plain fp16 dense [experts, hidden], not trellis: the
        // dense router path above already packs it, so no slot here.
        // The shared expert in the routed format: one always-active expert for the
        // grouped kernels.
        {
            var sb: [288]u8 = undefined;
            var pb2: [288]u8 = undefined;
            const sp = try std.fmt.bufPrint(&sb, "{s}.mlp.shared_expert", .{eroot});
            const names = [_][]const u8{ "gate_proj", "up_proj", "down_proj" };
            var sh_tr: usize = 0;
            var sh_suh: usize = 0;
            var sh_svh: usize = 0;
            const HeldS = struct { tr: []const u8, suh: []const u8, svh: []const u8, words: u16 };
            var sheld: [3]HeldS = undefined;
            for (names, 0..) |nm, hi| {
                const prefix = try std.fmt.bufPrint(&pb2, "{s}.{s}", .{ sp, nm });
                var tb: [288]u8 = undefined;
                const tr = try store.hold(try std.fmt.bufPrint(&tb, "{s}.trellis", .{prefix}));
                const suh = try store.hold(try std.fmt.bufPrint(&tb, "{s}.suh", .{prefix}));
                const svh = try store.hold(try std.fmt.bufPrint(&tb, "{s}.svh", .{prefix}));
                if (tr.dtype != .i16 or tr.rank < 3) return error.UnexpectedTensor;
                const words: u16 = @intCast(tr.shape[tr.rank - 1]);
                sheld[hi] = .{ .tr = tr.bytes, .suh = suh.bytes, .svh = svh.bytes, .words = words };
                sh_tr += tr.bytes.len;
                sh_suh += suh.bytes.len;
                sh_svh += svh.bytes.len;
            }
            const sh_tr_h = try gpa.alloc(u8, sh_tr);
            defer gpa.free(sh_tr_h);
            const sh_suh_h = try gpa.alloc(u8, sh_suh);
            defer gpa.free(sh_suh_h);
            const sh_svh_h = try gpa.alloc(u8, sh_svh);
            defer gpa.free(sh_svh_h);
            var to: usize = 0;
            var so: usize = 0;
            var vo: usize = 0;
            var offs: [12]i32 = undefined;
            for (sheld, 0..) |hh, hi| {
                offs[hi * 4 + 0] = @intCast(to);
                offs[hi * 4 + 1] = @intCast(so);
                offs[hi * 4 + 2] = @intCast(vo);
                offs[hi * 4 + 3] = @intCast(hh.words / 8);
                @memcpy(sh_tr_h[to..][0..hh.tr.len], hh.tr);
                to += hh.tr.len;
                @memcpy(sh_suh_h[so..][0..hh.suh.len], hh.suh);
                so += hh.suh.len;
                @memcpy(sh_svh_h[vo..][0..hh.svh.len], hh.svh);
                vo += hh.svh.len;
            }
            d.exl3_shared = .{
                .expert = .{
                    .gate_tr = @intCast(offs[0]), .gate_suh = @intCast(offs[1]), .gate_svh = @intCast(offs[2]), .gate_words = sheld[0].words,
                    .up_tr = @intCast(offs[4]), .up_suh = @intCast(offs[5]), .up_svh = @intCast(offs[6]), .up_words = sheld[1].words,
                    .down_tr = @intCast(offs[8]), .down_suh = @intCast(offs[9]), .down_svh = @intCast(offs[10]), .down_words = sheld[2].words,
                },
                .tr = try d.upload(sh_tr_h),
                .suh = try d.upload(sh_suh_h),
                .svh = try d.upload(sh_svh_h),
                .off = try d.upload(std.mem.sliceAsBytes(&offs)),
            };
        }
    }
    if (linear) {
        var lp_buf: [160]u8 = undefined;
        const lp = try std.fmt.bufPrint(&lp_buf, "{s}.linear_attn", .{root});
        const qk = shp.nk * 128;
        const v = shp.nv * 128;
        const full_qk = 16 * 128;
        const full_v = d.model.v_heads * 128;
        const full_conv = 2 * full_qk + full_v;
        const qkv_spans = [_]Span{
            .{ .from = attention_rank * qk, .len = qk },
            .{ .from = full_qk + attention_rank * qk, .len = qk },
            .{ .from = 2 * full_qk + attention_rank * v, .len = v },
        };
        const z_spans = [_]Span{.{ .from = attention_rank * v, .len = v }};
        const ba_spans = [_]Span{.{ .from = attention_rank * shp.nv, .len = shp.nv }};
        if (d.model.format != .exl3) {
            // The exl3 pack's proj/out live in the trellis slots above; the stitched
            // load here reads MLX-Q4 shard tensors that don't exist there.
            lw.proj = try uploadStitched(gpa, pool, d, store, lp, d.model.hidden, &.{
                .{ .suffix = ".in_proj_qkv", .full_n = full_conv, .spans = &qkv_spans },
                .{ .suffix = ".in_proj_z", .full_n = full_v, .spans = &z_spans },
                .{ .suffix = ".in_proj_b", .full_n = d.model.v_heads, .spans = &ba_spans },
                .{ .suffix = ".in_proj_a", .full_n = d.model.v_heads, .spans = &ba_spans },
            });
            const out_key = try std.fmt.bufPrint(&pbuf, "{s}.out_proj", .{lp});
            lw.out = try uploadPartitions(gpa, pool, d, store, out_key, full_v, attention_rank, shp.gdn_vdim, shp.pairedPartials());
        }

        const conv_t = try store.hold(try std.fmt.bufPrint(&buf, "{s}.conv1d.weight", .{lp}));
        if (conv_t.dtype != .bf16 or conv_t.dim(0) != full_conv or conv_t.bytes.len != full_conv * gdn_taps * 2) return error.UnexpectedTensor;
        const row_b = gdn_taps * 2;
        const cw_host = try gpa.alloc(u8, shp.gdn_conv * row_b);
        defer gpa.free(cw_host);
        var cat_at: usize = 0;
        for (qkv_spans) |sp| {
            @memcpy(cw_host[cat_at..][0 .. sp.len * row_b], conv_t.bytes[sp.from * row_b ..][0 .. sp.len * row_b]);
            cat_at += sp.len * row_b;
        }
        lw.cw = try d.upload(cw_host);

        const a_all = try asF32(gpa, try store.hold(try std.fmt.bufPrint(&buf, "{s}.A_log", .{lp})));
        defer gpa.free(a_all);
        const dt_all = try asF32(gpa, try store.hold(try std.fmt.bufPrint(&buf, "{s}.dt_bias", .{lp})));
        defer gpa.free(dt_all);
        if (a_all.len != d.model.v_heads or dt_all.len != d.model.v_heads) return error.UnexpectedTensor;
        lw.a_log = try d.upload(std.mem.sliceAsBytes(a_all[attention_rank * shp.nv ..][0..shp.nv]));
        lw.dt = try d.upload(std.mem.sliceAsBytes(dt_all[attention_rank * shp.nv ..][0..shp.nv]));

        const nw_t = try store.hold(try std.fmt.bufPrint(&buf, "{s}.norm.weight", .{lp}));
        if (!nw_t.is(.bf16, &.{128})) return error.UnexpectedTensor;
        lw.norm = try d.upload(nw_t.bytes);
    } else {
        var ap_buf: [160]u8 = undefined;
        const ap = try std.fmt.bufPrint(&ap_buf, "{s}.self_attn", .{root});
        const q_rows = shp.nq * 512;
        const kv_rows = shp.nkv * 256;
        const kv_idx = if (shp.tp == 1) 0 else (attention_rank * 2) / shp.tp;
        const q_spans = [_]Span{.{ .from = attention_rank * q_rows, .len = q_rows }};
        const kv_spans = [_]Span{.{ .from = kv_idx * 256, .len = kv_rows }};
        const idx_spans = [_]Span{.{ .from = 0, .len = 640 }};
        if (d.model.format != .exl3) {
            lw.proj = try uploadStitched(gpa, pool, d, store, ap, d.model.hidden, &.{
                .{ .suffix = ".q_proj", .full_n = d.model.q_heads * 512, .spans = &q_spans },
                .{ .suffix = ".k_proj", .full_n = 512, .spans = &kv_spans },
                .{ .suffix = ".v_proj", .full_n = 512, .spans = &kv_spans },
                .{ .suffix = ".indexer.index_qk_proj", .full_n = 640, .spans = &idx_spans },
            });
            const out_key = try std.fmt.bufPrint(&pbuf, "{s}.o_proj", .{ap});
            lw.out = try uploadPartitions(gpa, pool, d, store, out_key, d.model.q_heads * 256, attention_rank, shp.attn_odim, shp.pairedPartials());
        }

        const qn = try store.normScale(gpa, try store.hold(try std.fmt.bufPrint(&buf, "{s}.q_norm.weight", .{ap})));
        defer gpa.free(qn);
        const kn = try store.normScale(gpa, try store.hold(try std.fmt.bufPrint(&buf, "{s}.k_norm.weight", .{ap})));
        defer gpa.free(kn);
        const iqn = try store.normScale(gpa, try store.hold(try std.fmt.bufPrint(&buf, "{s}.indexer.q_layernorm.weight", .{ap})));
        defer gpa.free(iqn);
        const ikn = try store.normScale(gpa, try store.hold(try std.fmt.bufPrint(&buf, "{s}.indexer.k_layernorm.weight", .{ap})));
        defer gpa.free(ikn);
        if (qn.len != head_dim or kn.len != head_dim or iqn.len != index_dim or ikn.len != index_dim) return error.UnexpectedTensor;
        lw.q_scale = try d.upload(std.mem.sliceAsBytes(qn));
        lw.k_scale = try d.upload(std.mem.sliceAsBytes(kn));
        lw.i_scale = try d.upload(std.mem.sliceAsBytes(iqn));
        lw.ik_scale = try d.upload(std.mem.sliceAsBytes(ikn));
    }

    if (with_ple) {
        var pp_buf: [160]u8 = undefined;
        const pp = try std.fmt.bufPrint(&pp_buf, "{s}.ple", .{root});
        lw.ple_key = try uploadFull(gpa, pool, d, store, try std.fmt.bufPrint(&pbuf, "{s}.key_proj", .{pp}), d.model.wide(), d.model.hidden);
        lw.ple_val = try uploadFull(gpa, pool, d, store, try std.fmt.bufPrint(&pbuf, "{s}.value_proj", .{pp}), d.model.hidden, d.model.hidden);
        const nk = try store.normScale(gpa, try store.hold(try std.fmt.bufPrint(&buf, "{s}.norm_key.weight", .{pp})));
        defer gpa.free(nk);
        const nq = try store.normScale(gpa, try store.hold(try std.fmt.bufPrint(&buf, "{s}.norm_query.weight", .{pp})));
        defer gpa.free(nq);
        const nc = try store.normScale(gpa, try store.hold(try std.fmt.bufPrint(&buf, "{s}.norm_conv.weight", .{pp})));
        defer gpa.free(nc);
        if (nk.len != d.model.wide() or nq.len != d.model.wide() or nc.len != d.model.wide()) return error.UnexpectedTensor;
        lw.ple_nk = try d.upload(std.mem.sliceAsBytes(nk));
        lw.ple_nq = try d.upload(std.mem.sliceAsBytes(nq));
        lw.ple_nc = try d.upload(std.mem.sliceAsBytes(nc));
        const pconv = try store.hold(try std.fmt.bufPrint(&buf, "{s}.conv1d.weight", .{pp}));
        if (pconv.dtype == .f16 and pconv.dim(0) == d.model.wide() and pconv.bytes.len == d.model.wide() * 4 * 2) {
            // EXL3 packs keep this glue at fp16; convert to bf16 bits for the kernel.
            const out = try gpa.alloc(u8, pconv.bytes.len);
            defer gpa.free(out);
            for (0..pconv.bytes.len / 2) |i| {
                const h: u16 = std.mem.readInt(u16, pconv.bytes[2 * i ..][0..2], .little);
                const bits: u32 = @bitCast(@as(f32, @floatCast(@as(f16, @bitCast(h)))));
                std.mem.writeInt(u16, out[2 * i ..][0..2], @intCast((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16), .little);
            }
            lw.ple_cw = try d.upload(out);
        } else {
            if (pconv.dtype != .bf16 or pconv.dim(0) != d.model.wide() or pconv.bytes.len != d.model.wide() * 4 * 2) return error.UnexpectedTensor;
            lw.ple_cw = try d.upload(pconv.bytes);
        }
    }

    if (d.model.format == .tfq) return lw;
    const first_e = rk * shp.local_e;
    if (d.model.qwen4()) {
        if (d.model.format == .exl3) {
            // Concatenate every local expert's trellis groups into three device
            // buffers; the grouped kernel indexes by per-expert byte offsets.
            const experts_list = try gpa.alloc(weights.Exl3RoutedExpert, shp.local_e);
            var tr_len: usize = 0;
            var suh_len: usize = 0;
            var svh_len: usize = 0;
            var rbuf: [288]u8 = undefined;
            var pbuf2: [288]u8 = undefined;
            const Held3 = struct { tr: []const u8, suh: []const u8, svh: []const u8, words: u16 };
            var held = try gpa.alloc(Held3, shp.local_e * 3);
            defer gpa.free(held);
            for (0..shp.local_e) |ei| {
                const e = first_e + ei;
                const ep = try std.fmt.bufPrint(&rbuf, "{s}.experts.{d}", .{ mlp_root, e });
                const eex = try exl3Root(&pbuf2, ep); // separate buffer: exl3Root reads ep
                const projections = [_]struct { name: []const u8, hidx: usize }{
                    .{ .name = "gate_proj", .hidx = ei * 3 + 0 },
                    .{ .name = "up_proj", .hidx = ei * 3 + 1 },
                    .{ .name = "down_proj", .hidx = ei * 3 + 2 },
                };
                for (projections) |pj| {
                    const prefix = try std.fmt.bufPrint(&rbuf, "{s}.{s}", .{ eex, pj.name });
                    const tr = try store.hold(try std.fmt.bufPrint(&pbuf2, "{s}.trellis", .{prefix}));
                    const suh = try store.hold(try std.fmt.bufPrint(&pbuf2, "{s}.suh", .{prefix}));
                    const svh = try store.hold(try std.fmt.bufPrint(&pbuf2, "{s}.svh", .{prefix}));
                    if (tr.dtype != .i16 or tr.rank < 3) return error.UnexpectedTensor;
                    const words: u16 = @intCast(tr.shape[tr.rank - 1]);
                    held[pj.hidx] = .{ .tr = tr.bytes, .suh = suh.bytes, .svh = svh.bytes, .words = words };
                    tr_len += tr.bytes.len;
                    suh_len += suh.bytes.len;
                    svh_len += svh.bytes.len;
                }
            }
            const tr_host = try gpa.alloc(u8, tr_len);
            defer gpa.free(tr_host);
            const suh_host = try gpa.alloc(u8, suh_len);
            defer gpa.free(suh_host);
            const svh_host = try gpa.alloc(u8, svh_len);
            defer gpa.free(svh_host);
            var to: usize = 0;
            var so: usize = 0;
            var vo: usize = 0;
            for (0..shp.local_e) |ei| {
                const gate = held[ei * 3 + 0];
                const up = held[ei * 3 + 1];
                const down = held[ei * 3 + 2];
                experts_list[ei] = .{
                    .gate_tr = to, .gate_suh = so, .gate_svh = vo,
                    .gate_words = gate.words,
                    .up_tr = to + gate.tr.len, .up_suh = so + gate.suh.len, .up_svh = vo + gate.svh.len,
                    .up_words = up.words,
                    .down_tr = to + gate.tr.len + up.tr.len,
                    .down_suh = so + gate.suh.len + up.suh.len,
                    .down_svh = vo + gate.svh.len + up.svh.len,
                    .down_words = down.words,
                };
                @memcpy(tr_host[to..][0..gate.tr.len], gate.tr);
                to += gate.tr.len;
                @memcpy(tr_host[to..][0..up.tr.len], up.tr);
                to += up.tr.len;
                @memcpy(tr_host[to..][0..down.tr.len], down.tr);
                to += down.tr.len;
                @memcpy(suh_host[so..][0..gate.suh.len], gate.suh);
                so += gate.suh.len;
                @memcpy(suh_host[so..][0..up.suh.len], up.suh);
                so += up.suh.len;
                @memcpy(suh_host[so..][0..down.suh.len], down.suh);
                so += down.suh.len;
                @memcpy(svh_host[vo..][0..gate.svh.len], gate.svh);
                vo += gate.svh.len;
                @memcpy(svh_host[vo..][0..up.svh.len], up.svh);
                vo += up.svh.len;
                @memcpy(svh_host[vo..][0..down.svh.len], down.svh);
                vo += down.svh.len;
            }
            const off_host = try gpa.alloc(i32, shp.local_e * 12);
            defer gpa.free(off_host);
            for (0..shp.local_e) |ei| {
                const x = experts_list[ei];
                off_host[ei * 12 + 0] = @intCast(x.gate_tr);
                off_host[ei * 12 + 1] = @intCast(x.gate_suh);
                off_host[ei * 12 + 2] = @intCast(x.gate_svh);
                off_host[ei * 12 + 3] = @intCast(x.gate_words / 8);
                off_host[ei * 12 + 4] = @intCast(x.up_tr);
                off_host[ei * 12 + 5] = @intCast(x.up_suh);
                off_host[ei * 12 + 6] = @intCast(x.up_svh);
                off_host[ei * 12 + 7] = @intCast(x.up_words / 8);
                off_host[ei * 12 + 8] = @intCast(x.down_tr);
                off_host[ei * 12 + 9] = @intCast(x.down_suh);
                off_host[ei * 12 + 10] = @intCast(x.down_svh);
                off_host[ei * 12 + 11] = @intCast(x.down_words / 8);
            }
            d.exl3_routed = .{
                .experts = experts_list,
                .tr = try d.upload(tr_host),
                .suh = try d.upload(suh_host),
                .svh = try d.upload(svh_host),
                .off = try d.upload(std.mem.sliceAsBytes(off_host)),
                .off_len = shp.local_e * 12,
                .first = first_e,
                .count = shp.local_e,
            };
        } else {
            lw.routed_gate = try weights.experts(gpa, d, store, mlp_root, "gate_proj", d.model.expert_width, d.model.hidden, first_e, shp.local_e);
            lw.routed_up = try weights.experts(gpa, d, store, mlp_root, "up_proj", d.model.expert_width, d.model.hidden, first_e, shp.local_e);
            lw.routed_down = try weights.experts(gpa, d, store, mlp_root, "down_proj", d.model.hidden, d.model.expert_width, first_e, shp.local_e);
        }
    } else {
        lw.routed_gate = try uploadRoutedSliceQ4(gpa, pool, d, store, try std.fmt.bufPrint(&pbuf, "{s}.switch_mlp.gate_proj", .{mlp_root}), d.model.expert_width, d.model.hidden, first_e, shp.local_e);
        lw.routed_up = try uploadRoutedSliceQ4(gpa, pool, d, store, try std.fmt.bufPrint(&pbuf, "{s}.switch_mlp.up_proj", .{mlp_root}), d.model.expert_width, d.model.hidden, first_e, shp.local_e);
        lw.routed_down = try uploadRoutedSliceQ4(gpa, pool, d, store, try std.fmt.bufPrint(&pbuf, "{s}.switch_mlp.down_proj", .{mlp_root}), d.model.hidden, d.model.expert_width, first_e, shp.local_e);
    }

    if (d.model.format != .exl3) {
        // The exl3 shared expert lives in the trellis slot; the dense rows load
        // reads MLX .weight tensors that don't exist there.
        lw.shared_gate = try uploadRowSlice(gpa, pool, d, store, try std.fmt.bufPrint(&pbuf, "{s}.shared_expert.gate_proj", .{mlp_root}), d.model.expert_width, d.model.hidden, rk * shp.sh_w, shp.sh_w);
        lw.shared_up = try uploadRowSlice(gpa, pool, d, store, try std.fmt.bufPrint(&pbuf, "{s}.shared_expert.up_proj", .{mlp_root}), d.model.expert_width, d.model.hidden, rk * shp.sh_w, shp.sh_w);
        const shared_key = try std.fmt.bufPrint(&pbuf, "{s}.shared_expert.down_proj", .{mlp_root});
        lw.shared_down = try uploadPartitions(gpa, pool, d, store, shared_key, d.model.expert_width, rk, shp.sh_w, shp.pairedPartials());
    }
    return lw;
}

pub fn draftIds(gpa: std.mem.Allocator) ![]u32 {
    return core.proposal_vocab.legacy.ids(gpa, proposal_table.text, .{ .vocab = vocab, .skip_past_vocab = true, .delimiters = " \t\r\n," });
}

fn uploadDraftSliceQ4(gpa: std.mem.Allocator, pool: ?*host_pool.Pool, d: *Dev, store: *Store, ids: []const u32) !Projection {
    var buf: [256]u8 = undefined;
    const t = try holdTriple(store, &buf, "language_model.lm_head");
    if (!t.w.is(.u32, &.{ vocab, d.model.hidden / 8 }) or !t.s.is(.bf16, &.{ vocab, d.model.hidden / 32 }) or !t.b.is(.bf16, &.{ vocab, d.model.hidden / 32 })) return error.UnexpectedTensor;
    const wb = (d.model.hidden / 8) * 4;
    const gb = (d.model.hidden / 32) * 2;
    const w_host = try gpa.alloc(u8, ids.len * wb);
    defer gpa.free(w_host);
    const s_host = try gpa.alloc(u8, ids.len * gb);
    defer gpa.free(s_host);
    const b_host = try gpa.alloc(u8, ids.len * gb);
    defer gpa.free(b_host);
    for (ids, 0..) |tok, i| {
        const row: usize = @intCast(tok);
        @memcpy(w_host[i * wb ..][0..wb], t.w.bytes[row * wb ..][0..wb]);
        @memcpy(s_host[i * gb ..][0..gb], t.s.bytes[row * gb ..][0..gb]);
        @memcpy(b_host[i * gb ..][0..gb], t.b.bytes[row * gb ..][0..gb]);
    }
    return weights.packAndUploadQ4(gpa, pool, d, w_host, s_host, b_host, ids.len, d.model.hidden);
}

/// Load all weights across `devs[0..tp]` in layer order into coalesced 16-column Xe2 DPAS tile layout.
pub fn loadAllRanks(gpa: std.mem.Allocator, io: std.Io, pool: ?*host_pool.Pool, dir: []const u8, devs: []Dev, shp: TpShape, want_mtp: bool, draft_ids: []const u32, out: []RankWeights) !void {
    var store = try Store.open(gpa, io, dir);
    defer store.deinit();
    const model = shp.model;
    try store.detectNorms(model);

    var inv: [half]f32 = undefined;
    if (model.format == .tfq) {
        @import("core").rope_freq.inverseFrequencies(10_000_000.0, 2 * half, &inv);
    } else {
        for (0..half) |i| inv[i] = @floatCast(1.0 / std.math.pow(f64, 10_000_000.0, @as(f64, @floatFromInt(2 * i)) / 64.0));
    }

    {
        var buf: [256]u8 = undefined;
        const ew = try store.hold("language_model.model.embed_tokens.weight");
        if (ew.dtype == .bf16) {
            if (!ew.is(.bf16, &.{ vocab, model.hidden })) return error.UnexpectedTensor;
            for (devs, 0..) |*d, rk| {
                out[rk].embed = .{ .w = try d.upload(ew.bytes), .dense = true };
                out[rk].inv_freq = try d.upload(std.mem.sliceAsBytes(&inv));
            }
        } else {
            const et = try holdTriple(&store, &buf, "language_model.model.embed_tokens");
            if (!et.w.is(.u32, &.{ vocab, model.hidden / 8 }) or !et.s.is(.bf16, &.{ vocab, model.hidden / 32 }) or !et.b.is(.bf16, &.{ vocab, model.hidden / 32 })) return error.UnexpectedTensor;
            for (devs, 0..) |*d, rk| {
                out[rk].embed = .{ .w = try d.upload(et.w.bytes), .s = try d.upload(et.s.bytes), .b = try d.upload(et.b.bytes), .dense = false };
                out[rk].inv_freq = try d.upload(std.mem.sliceAsBytes(&inv));
            }
        }
        store.release();
    }

    for (0..model.layers) |l| {
        var root_buf: [96]u8 = undefined;
        const root = try std.fmt.bufPrint(&root_buf, "language_model.model.layers.{d}", .{l});
        var packed_weights: [max_tp]@import("xpu_tfq.zig").Weights = undefined;
        if (model.format == .tfq) try @import("xpu_tfq.zig").load(gpa, io, dir, model.pack, l, devs, packed_weights[0..devs.len]);
        for (devs, 0..) |*d, rk| {
            out[rk].layers[l] = loadLayerRank(gpa, pool, d, &store, root, linearLayer(l), l == ple_layer, shp, rk) catch |err| {
                if (model.qwen4()) std.log.err("Qwen4 rank {d}, layer {d}: {s}", .{ rk, l, @errorName(err) });
                return err;
            };
            if (model.format == .tfq) out[rk].layers[l].tfq = packed_weights[rk];
            if (model.format == .exl3 and l == 0 and rk == 0) {
                // The slot table is per-dev; layer 0 carries the full geometry and every
                // layer repeats it (same shapes), so one fill serves the dispatch.
                const lw0 = out[rk].layers[l];
                if (d.exl3 == null) d.exl3 = .{};
                if (lw0.exl3_proj) |v| d.exl3.?.proj = v;
                if (lw0.exl3_out) |v| d.exl3.?.out = v;
                if (lw0.exl3_shared) |v| d.exl3.?.shared = v;
                if (lw0.exl3_router) |v| d.exl3.?.router = v;
            }
        }
        store.release();
    }

    for (devs, 0..) |*d, rk| {
        out[rk].mixer = try loadHcW(gpa, pool, d, &store, "language_model.model.hyper_connection_mixer", false);
        // The exl3 pack's lm_head is a trellis group; the dense rows load reads a
        // .weight tensor that doesn't exist. The head slot below replaces it: the
        // projection keeps only the geometry so dispatchLinear resolves the slot
        // (the dense fallback sees an empty w and the exl3 branch handles it).
        if (model.format != .exl3) {
            out[rk].head = try uploadRowSlice(gpa, pool, d, &store, "language_model.lm_head", vocab, model.hidden, rk * shp.vocab_per, shp.vocab_per);
        } else {
            out[rk].head = .{ .k = model.hidden, .n = shp.vocab_per };
        }
        out[rk].mtp = null;
        if (model.format == .exl3) {
            var ebuf: [320]u8 = undefined;
            // lm_head ships as a trellis group at head_bits (12 halves for 6-bit heads)
            // the pack names the head at the top level, not under model.language_model.
            // Every rank gets its own head part (its vocab rows).
            const head_prefix = try std.fmt.bufPrint(&ebuf, "lm_head", .{});
            const head_part = uploadExl3Part(gpa, d, &store, head_prefix, shp.vocab_per, model.hidden, 0, rk, shp.tp) catch |err| switch (err) {
                error.MissingTensor => null, // some packs keep the head at source precision
                else => return err,
            };
            if (head_part) |hp| {
                if (d.exl3 == null) d.exl3 = .{};
                d.exl3.?.head = .{ .parts = try gpa.dupe(weights.Exl3Part, &.{hp}), .nt = shp.vocab_per };
            }
        }
    }
    store.release();

    if (want_mtp and store.has("language_model.mtp.pre_fc_norm_embedding.weight")) {
        const ne = try store.normScale(gpa, try store.hold("language_model.mtp.pre_fc_norm_embedding.weight"));
        defer gpa.free(ne);
        const nh = try store.normScale(gpa, try store.hold("language_model.mtp.pre_fc_norm_hidden.weight"));
        defer gpa.free(nh);
        if (ne.len != model.hidden or nh.len != model.wide()) return error.UnexpectedTensor;

        for (devs, 0..) |*d, rk| {
            const sl = shp.draftSlice(rk, draft_ids.len);
            var mb: [128]u8 = undefined;
            out[rk].mtp = .{
                .norm_e = try d.upload(std.mem.sliceAsBytes(ne)),
                .norm_h = try d.upload(std.mem.sliceAsBytes(nh)),
                .fc_e = if (model.format == .exl3)
                    try uploadFullExl3HostDequant(gpa, d, &store, try std.fmt.bufPrint(&mb, "language_model.mtp.fc_embedding", .{}), model.hidden, model.hidden)
                else
                    try uploadFull(gpa, pool, d, &store, "language_model.mtp.fc_embedding", model.hidden, model.hidden),
                .fc_h = if (model.format == .exl3)
                    try uploadFullExl3HostDequant(gpa, d, &store, try std.fmt.bufPrint(&mb, "language_model.mtp.fc_hidden", .{}), model.hidden, model.hidden)
                else
                    try uploadFull(gpa, pool, d, &store, "language_model.mtp.fc_hidden", model.hidden, model.hidden),
                .layer = try loadLayerRank(gpa, pool, d, &store, "language_model.mtp.layers.0", false, false, shp, rk),
                .mixer = try loadHcW(gpa, pool, d, &store, "language_model.mtp.hyper_connection_mixer", false),
                .draft = try uploadDraftSliceQ4(gpa, pool, d, &store, draft_ids[sl.lo .. sl.lo + sl.len]),
                .draft_lo = sl.lo,
                .draft_len = sl.len,
            };
        }
        store.release();
    }

    for (devs) |*d| d.dropStaging();
}

/// EXL3 trellis group -> dense Projection: host-dequantize the group once at load
/// (fc/draft sizes are small), transpose to [n][k] rows, pack tiles, upload dense.
pub fn uploadFullExl3HostDequant(gpa: std.mem.Allocator, d: *Dev, store: *Store, prefix: []const u8, n: usize, k: usize) !Projection {
    var tb: [288]u8 = undefined;
    const tr = try store.hold(try std.fmt.bufPrint(&tb, "{s}.trellis", .{prefix}));
    const suh = try store.hold(try std.fmt.bufPrint(&tb, "{s}.suh", .{prefix}));
    const svh = try store.hold(try std.fmt.bufPrint(&tb, "{s}.svh", .{prefix}));
    if (tr.dtype != .i16 or tr.rank < 3) return error.UnexpectedTensor;
    const words: u16 = @intCast(tr.shape[tr.rank - 1]);
    const halves: u16 = @intCast(words / 8);
    const tiles_k = k / 16;
    const tiles_n = n / 16;
    if (tr.shape[0] != tiles_k or tr.shape[1] != tiles_n) return error.UnexpectedTensor;
    const tr_i16: []const i16 = @alignCast(std.mem.bytesAsSlice(i16, tr.bytes));
    const suh_f16 = try gpa.alloc(f16, k);
    defer gpa.free(suh_f16);
    const svh_f16 = try gpa.alloc(f16, n);
    defer gpa.free(svh_f16);
    for (suh_f16, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u16, suh.bytes[i * 2 ..][0..2], .little));
    for (svh_f16, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u16, svh.bytes[i * 2 ..][0..2], .little));
    const out_f64 = try gpa.alloc(f64, k * n);
    defer gpa.free(out_f64);
    const scratch = try gpa.alloc(f64, 2 * k * n);
    defer gpa.free(scratch);
    const w: core.exl3_format.Width = .{ .halves = halves };
    core.exl3_format.dequantize(w, .mul1, tr_i16, tiles_k, tiles_n, suh_f16, svh_f16, out_f64, scratch);
    // out is [k][n] (W transposed); the engine wants [n][k] rows of bf16.
    const rows = try gpa.alloc(u8, n * k * 2);
    defer gpa.free(rows);
    for (0..n) |col| {
        for (0..k) |row| {
            const v: f32 = @floatCast(out_f64[@as(usize, row) * n + col]);
            const bits: u32 = @bitCast(v);
            std.mem.writeInt(u16, rows[(col * k + row) * 2 ..][0..2], @intCast((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16), .little);
        }
    }
    return weights.dense(gpa, d, rows, n, k);
}

fn full_qk_attn(shp: TpShape) usize {
    return shp.nk * 128;
}

fn full_v_attn(shp: TpShape) usize {
    return shp.nv * 128;
}
