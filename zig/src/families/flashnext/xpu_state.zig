//! Qwen3.8 Flash Next per-rank sequence state, snapshots, and scratch allocation on Intel Xe2.
const std = @import("std");
const ze = @import("ze");
const ld = @import("xpu_load.zig");
const host_cache = @import("xpu_host_cache.zig");
const fwd = @import("xpu_forward.zig");
const dflash2 = @import("xpu_dflash2.zig");
const arena_mod = @import("xpu_arena.zig");
pub const maxChunkRows = arena_mod.maxChunkRows;
const df2_async = @import("xpu_df2_async.zig");
const Runner = fwd.Runner;
const linear_n = ld.linear_n;
const attn_n = ld.attn_n;
const streams = ld.streams;
const vocab = ld.vocab;
const head_dim = ld.head_dim;
const index_heads = ld.index_heads;
const index_dim = ld.index_dim;
const index_ratio = ld.index_ratio;
const index_idw = ld.index_idw;
const max_attn_slices = ld.max_attn_slices;
const ple_tail_n = ld.ple_tail_n;
const gdn_taps = ld.gdn_taps;
const max_tp = ld.max_tp;
const max_verify_rows = ld.max_verify_rows;
const attn_tile_rows = ld.attn_tile_rows;
const Dev = ld.Dev;
const TpShape = ld.TpShape;
pub const RankSeq = struct {
    conv: [linear_n]*anyopaque = undefined, // [3, gdn_conv] bf16
    state: [linear_n]*anyopaque = undefined, // [nv, 128, 128] f32
    saved_proj: [linear_n]*anyopaque = undefined, // [max_verify_rows, gdn_pw] bf16 (per-stream rollback)
    tmp_state: [linear_n]*anyopaque = undefined, // [nv, 128, 128] f32 (per-stream rollback)
    kc: [attn_n]*anyopaque = undefined, // [cap, nkv, 256] bf16
    vc: [attn_n]*anyopaque = undefined, // [cap, nkv, 256] bf16
    ikc: [attn_n]*anyopaque = undefined, // [cap, 128] bf16
    pooled: [attn_n]*anyopaque = undefined, // [(cap + 3) / 4, 128] bf16
    ple_tail: *anyopaque = undefined, // [9, 10240] bf16
    saved_ple_nrow: *anyopaque = undefined, // [max_verify_rows, 10240] bf16 (per-stream rollback)
    // MTP caches & saved hidden stream buffers
    mtp_kc: ?*anyopaque = null,
    mtp_vc: ?*anyopaque = null,
    mtp_ikc: ?*anyopaque = null,
    mtp_pooled: ?*anyopaque = null,
    last_streams: *anyopaque = undefined, // [10240] bf16 (prompt's final row)
    verify_streams: *anyopaque = undefined, // [max_verify_rows, 10240] bf16 (kept rows for MTP)
    mtp_out: *anyopaque = undefined, // [10240] bf16 (MTP chain step output)
};

pub const Seq = struct {
    slot: u32 = 0,
    cap: usize,
    pos: u32 = 0,
    history: [2]i64,
    ranks: [max_tp]RankSeq = undefined,
    // Pending verify-window rollback bookkeeping
    win_open: bool = false,
    win_pos0: u32 = 0,
    win_rows: u32 = 0,
    win_history: [2]i64 = .{ 0, 0 },
    win_ids: [max_verify_rows]u32 = @splat(0),
    df: dflash2.SeqState = .{}, // --drafter: DFlash2 context ring, open window taps, cursors
};

/// Prompt-cache snapshot at prompt position `at`.
pub const Snap = struct {
    at: u32,
    history: [2]i64,
    conv: [max_tp][linear_n]*anyopaque = undefined,
    state: [max_tp][linear_n]*anyopaque = undefined,
    kc: [max_tp][attn_n]*anyopaque = undefined,
    vc: [max_tp][attn_n]*anyopaque = undefined,
    ikc: [max_tp][attn_n]*anyopaque = undefined,
    pooled: [max_tp][attn_n]*anyopaque = undefined,
    ple_tail: [max_tp]*anyopaque = undefined,
    mtp_kc: [max_tp]?*anyopaque = @splat(null),
    mtp_vc: [max_tp]?*anyopaque = @splat(null),
    mtp_ikc: [max_tp]?*anyopaque = @splat(null),
    mtp_pooled: [max_tp]?*anyopaque = @splat(null),
    last_streams: [max_tp]*anyopaque = undefined,
    host_slab: ?[]align(4096) u8 = null,
    df_ring: ?*anyopaque = null, // --drafter: saved DFlash2 ring on rank 0
    df_cur: dflash2.Cursor = .{},
};

/// Per-rank activation scratch sized for up to `chunk_rows` (64) rows.
pub const RankActs = struct {
    tfq: ?@import("xpu_tfq.zig").Scratch = null,
    ids: *anyopaque, // [chunk_rows] i32
    dummy: *anyopaque, // 4096 zero bytes
    h: *anyopaque, // [chunk_rows, 10240] bf16
    prompt_streams: *anyopaque, // [chunk_rows, 10240] bf16 (saved post-L47 streams for MTP prefill absorb)
    norm: *anyopaque, // [chunk_rows, 10240] bf16
    act: *anyopaque, // [chunk_rows, 320] bf16
    inj: *anyopaque, // [chunk_rows, 4] bf16
    mixed: *anyopaque, // [chunk_rows, 2560] bf16
    branch: *anyopaque, // [chunk_rows, 2560] f32
    mtp_branch: *anyopaque, // [chunk_rows, 2560] bf16
    proj: *anyopaque, // [chunk_rows, max(gdn_pw, attn_pw)] bf16
    ba_scratch_b: *anyopaque = undefined, // exl3: [chunk_rows, v_heads] bf16 (GDN in_proj_b GEMV)
    ba_scratch_a: *anyopaque = undefined, // exl3: [chunk_rows, v_heads] bf16 (GDN in_proj_a GEMV)
    // PLE scratch (arena-bound)
    ple_emb: *anyopaque = undefined, // [chunk_rows, 2560] bf16
    ple_keys: *anyopaque = undefined, // [chunk_rows, 10240] bf16
    ple_vals: *anyopaque = undefined, // [chunk_rows, 2560] bf16
    ple_gated: *anyopaque = undefined, // [chunk_rows, 10240] bf16
    ple_pss: *anyopaque = undefined, // [chunk_rows, 4] f32
    ple_nrow: *anyopaque = undefined, // [chunk_rows, 10240] bf16
    // GDN scratch (arena-bound)
    gq: *anyopaque = undefined, // [chunk_rows, nk, 128] f32
    gk: *anyopaque = undefined, // [chunk_rows, nk, 128] f32
    gv: *anyopaque = undefined, // [chunk_rows, nv, 128] f32
    ggb: *anyopaque = undefined, // [chunk_rows, nv, 2] f32
    ys: *anyopaque = undefined, // [chunk_rows, nv, 128] f32
    gout: *anyopaque = undefined, // [chunk_rows, nv * 128] bf16
    // QSA Attention scratch (arena-bound except qsa_shard)
    q: *anyopaque = undefined, // [chunk_rows, nq, 256] bf16
    iq: *anyopaque = undefined, // [chunk_rows, 4, 128] bf16
    qsa_shard: ?*anyopaque,
    qsa_sc: *anyopaque = undefined, // [chunk_rows, nb_max] f32
    qsa_ids: *anyopaque = undefined, // [chunk_rows, 2052] i32
    qsa_nkr: *anyopaque = undefined, // [chunk_rows] i32
    qsa_spr: *anyopaque = undefined, // [chunk_rows] i32
    pm: *anyopaque = undefined, // [chunk_rows, nq, 65] f32
    pl: *anyopaque = undefined, // [chunk_rows, nq, 65] f32
    po: *anyopaque = undefined, // [chunk_rows, nq, 65, 256] f32
    ao: *anyopaque = undefined, // [chunk_rows, nq, 256] bf16
    agated: *anyopaque = undefined, // [chunk_rows, nq * 256] bf16
    // MoE scratch (arena-bound except n_act, moe_down, paired partials)
    router_l: *anyopaque = undefined, // [chunk_rows, 513] f32
    picks: *anyopaque = undefined, // [chunk_rows, 11] i32
    wts: *anyopaque = undefined, // [chunk_rows, 11] f32
    active: *anyopaque = undefined, // [chunk_rows * 10] i32
    exp_grp: *anyopaque = undefined, // [chunk_rows * 10] i32
    n_act: *anyopaque, // [4] i32
    /// EXL3 shared-expert synthetic compaction: rows of (row << 14) and [1, cap-1]
    shared_active: *anyopaque = undefined, // [16] i32
    shared_n_act: *anyopaque = undefined, // [4] i32
    row_list: *anyopaque = undefined, // [chunk_cap * 11] i32
    moe_act: *anyopaque = undefined, // [chunk_cap * 10, 640] bf16
    moe_down: *anyopaque, // [chunk_cap * 10, 2560] f32
    sh_act: *anyopaque = undefined, // [chunk_cap, sh_w] bf16
    sh_out: *anyopaque = undefined, // [chunk_cap, 2560] f32
    sh_out_second: ?*anyopaque,
    split_columns: ?*anyopaque,
    // Logits & Draft Head scratch
    shard_logits: *anyopaque, // [max_verify_rows, vocab_per] bf16
    shard_dlogits: ?*anyopaque = null, // [1, draft_len] bf16
    // Rank 0 full-vocab / draft-vocab buffers
    logits_bf16: ?*anyopaque = null, // [max_verify_rows, vocab] bf16
    dlogits_bf16: ?*anyopaque = null, // [1, draft_ids.len] bf16
    part_v: ?*anyopaque = null, // [max_verify_rows, 256] f32
    part_i: ?*anyopaque = null, // [max_verify_rows, 256] i32
    part_s: ?*anyopaque = null, // [max_verify_rows, 256] f32
    out_tok: ?*anyopaque = null, // [max_verify_rows] i32
    out_best: ?*anyopaque = null, // [max_verify_rows, 4] f32
    top64_v: ?*anyopaque = null, // [256 * 64] f32
    top64_i: ?*anyopaque = null, // [256 * 64] i32
    row_f32: ?*anyopaque = null, // [vocab] f32
    phase_arena: arena_mod.Region = undefined,
    gdn_chunk: ?@import("xpu_gdn_chunk.zig").Scratch = null,
};

pub fn allocHostSlice(comptime T: type, d0: *Dev, gpus: []ze.Gpu, count: usize) ![]T {
    const bytes = @max(count * @sizeOf(T), 64);
    const ptr = try d0.g.hostAlloc(bytes);
    for (gpus) |*g| try g.makeResident(ptr, bytes);
    const slice = @as([*]T, @ptrCast(@alignCast(ptr)))[0..count];
    @memset(slice, 0);
    return slice;
}

fn allocZeroPeer(d: *Dev, bytes: usize) !*anyopaque {
    const sz = @max(bytes, 64);
    d.allocated += sz;
    const p = try d.g.deviceAllocUncompressed(sz);
    try d.zeroBuf(p, bytes);
    return p;
}

pub fn allocRankActs(d: *Dev, shp: TpShape, rk: usize, chunk_cap: usize, nb_max: usize, draft_total: usize, has_mtp: bool, peer_mixed: bool) !RankActs {
    const model = shp.model;
    const max_pw = @max(shp.gdn_pw, shp.attn_pw);
    const v_heads = shp.model.v_heads;
    const mtp_fc_rows = streams * chunk_cap;
    const lay = arena_mod.Layout.compute(shp, chunk_cap, nb_max, mtp_fc_rows);
    const arena = try d.allocZero(lay.total_bytes);
    var a: RankActs = .{
        .tfq = if (model.format == .tfq) try @import("xpu_tfq.zig").Scratch.init(d, chunk_cap) else null,
        .ids = try d.allocZero(chunk_cap * 4),
        .dummy = try d.allocZero(4096),
        .h = try d.allocZero(chunk_cap * model.wide() * 2),
        .prompt_streams = try d.allocZero(chunk_cap * model.wide() * 2),
        .norm = try d.allocZero(chunk_cap * model.wide() * 2),
        .act = try d.allocZero(chunk_cap * model.low * 2),
        .inj = try d.allocZero(chunk_cap * streams * 2),
        .mixed = if (peer_mixed) try allocZeroPeer(d, chunk_cap * model.hidden * 2) else try d.allocZero(chunk_cap * model.hidden * 2),
        .branch = try d.allocZero(chunk_cap * model.hidden * 4),
        .mtp_branch = try d.allocZero(chunk_cap * model.hidden * 2),
        .proj = try d.allocZero(chunk_cap * max_pw * 2),
        .ba_scratch_b = try d.allocZero(chunk_cap * v_heads * 2),
        .ba_scratch_a = try d.allocZero(chunk_cap * v_heads * 2),
        .qsa_shard = try @import("xpu_qsa.zig").allocShard(d, shp, chunk_cap),
        .n_act = try d.allocZero(16),
        .shared_active = blk: {
            const cap = 2048;
            const sa = try d.allocZero(cap * 4);
            var host: [cap]i32 = undefined;
            for (0..cap) |i| host[i] = @intCast(i << 14);
            try d.copyIn(sa, std.mem.sliceAsBytes(&host));
            break :blk sa;
        },
        .shared_n_act = blk: {
            const sn = try d.allocZero(16);
            const host = [4]i32{ 1, 15, 0, 0 };
            try d.copyIn(sn, std.mem.sliceAsBytes(&host));
            break :blk sn;
        },
        .moe_down = try d.allocZero(chunk_cap * model.topk * model.hidden * 4),
        .sh_out_second = if (shp.pairedPartials()) try d.allocZero(chunk_cap * model.hidden * 4) else null,
        .split_columns = if (shp.pairedPartials())
            try d.allocZero(chunk_cap * @max(shp.gdn_vdim, shp.attn_odim, shp.sh_w) * 2)
        else
            null,
        .shard_logits = try d.allocZero(max_verify_rows * shp.vocab_per * 2),
    };
    arena_mod.bind(&a, arena, lay);
    if (has_mtp) {
        const sl = shp.draftSlice(rk, draft_total);
        a.shard_dlogits = try d.allocZero(@max(sl.len * 2, 64));
    }
    if (rk == 0) {
        a.logits_bf16 = if (shp.tp == 1) a.shard_logits else try d.allocZero(max_verify_rows * vocab * 2);
        if (has_mtp) {
            a.dlogits_bf16 = if (shp.tp == 1) a.shard_dlogits else try d.allocZero(draft_total * 2);
        }
        a.part_v = try d.allocZero(max_verify_rows * 256 * 4);
        a.part_i = try d.allocZero(max_verify_rows * 256 * 4);
        a.part_s = try d.allocZero(max_verify_rows * 256 * 4);
        a.out_tok = try d.allocZero(max_verify_rows * 4);
        a.out_best = try d.allocZero(max_verify_rows * 4 * 4);
        a.top64_v = try d.allocZero(256 * 64 * 4);
        a.top64_i = try d.allocZero(256 * 64 * 4);
        a.row_f32 = try d.allocZero(vocab * 4);
    }
    return a;
}

pub fn seqBytesPerRank(r: *const Runner, cap: usize) usize {
    const conv_b = (gdn_taps - 1) * r.shp.gdn_conv * 2;
    const st_b = r.shp.nv * 128 * 128 * 4;
    const sproj_b = max_verify_rows * r.shp.gdn_pw * 2;
    const kv_b: usize = if (r.kv8) cap * r.shp.nkv * head_dim + cap * r.shp.nkv * 4 else cap * r.shp.nkv * head_dim * 2;
    const ik_b = cap * index_dim * 2;
    const pl_b = ((cap + index_ratio - 1) / index_ratio) * index_dim * 2;
    const attn_total = r.shp.model.attention() + @as(usize, @intFromBool(r.has_mtp));
    const base = r.shp.model.linear() * (conv_b + 2 * st_b + sproj_b) + attn_total * (2 * kv_b + ik_b + pl_b) + (ple_tail_n + 2 * max_verify_rows + 2) * r.shp.model.wide() * 2;
    return base + if (r.df) |df| df.seqBytes() else 0;
}

pub fn initSeqValue(r: *Runner, cap: usize) !Seq {
    var s: Seq = .{
        .cap = cap,
        .pos = 0,
        .history = .{ r.eos, r.eos },
    };
    const conv_b = (gdn_taps - 1) * r.shp.gdn_conv * 2;
    const st_b = r.shp.nv * 128 * 128 * 4;
    const sproj_b = max_verify_rows * r.shp.gdn_pw * 2;
    // INT8 KV: [cap, nkv, 256] int8 bytes + a [cap, nkv] f32 scale table per layer
    // (the reader kernels find the side table right after the cache bytes).
    const kv_bytes: usize = if (r.kv8) cap * r.shp.nkv * head_dim else cap * r.shp.nkv * head_dim * 2;
    const kv_side: usize = if (r.kv8) cap * r.shp.nkv * 4 else 0;
    const kv_alloc = kv_bytes + kv_side;
    const ik_b = cap * index_dim * 2;
    const pl_b = @max(((cap + index_ratio - 1) / index_ratio) * index_dim * 2, 64);
    for (0..r.tp) |rk| {
        const d = &r.devs[rk];
        var rs: RankSeq = .{};
        for (0..r.shp.model.linear()) |li| {
            rs.conv[li] = try d.allocZero(conv_b);
            rs.state[li] = try d.allocZero(st_b);
            rs.saved_proj[li] = try d.allocZero(sproj_b);
            rs.tmp_state[li] = try d.allocZero(st_b);
        }
        for (0..r.shp.model.attention()) |ai| {
            rs.kc[ai] = try d.allocZero(kv_alloc);
            rs.vc[ai] = try d.allocZero(kv_alloc);
            rs.ikc[ai] = try d.allocZero(ik_b);
            rs.pooled[ai] = try d.allocZero(pl_b);
        }
        rs.ple_tail = try d.allocZero(ple_tail_n * r.shp.model.wide() * 2);
        rs.saved_ple_nrow = try d.allocZero(max_verify_rows * r.shp.model.wide() * 2);
        if (r.has_mtp) {
            rs.mtp_kc = try d.allocZero(kv_alloc);
            rs.mtp_vc = try d.allocZero(kv_alloc);
            rs.mtp_ikc = try d.allocZero(ik_b);
            rs.mtp_pooled = try d.allocZero(pl_b);
        }
        rs.last_streams = try d.allocZero(r.shp.model.wide() * 2);
        rs.verify_streams = try d.allocZero(max_verify_rows * r.shp.model.wide() * 2);
        rs.mtp_out = try d.allocZero(r.shp.model.wide() * 2);
        s.ranks[rk] = rs;
        r.gpus[rk] = d.g;
    }
    if (r.df) |df| {
        try df.initSeq(&r.devs[0], &s.df);
        r.gpus[0] = r.devs[0].g;
    }
    return s;
}

pub fn newSeq(r: *Runner) !*Seq {
    const s = try r.gpa.create(Seq);
    errdefer r.gpa.destroy(s);
    s.* = try r.initSeqValue(r.max_len);
    return s;
}

pub fn freeSeq(r: *Runner, s: *Seq) void {
    if (s == &r.own) return;
    if (r.cur == s) r.cur = &r.own;
    r.syncAll() catch {};
    const conv_b = (gdn_taps - 1) * r.shp.gdn_conv * 2;
    const st_b = r.shp.nv * 128 * 128 * 4;
    const sproj_b = max_verify_rows * r.shp.gdn_pw * 2;
    const kv_b = s.cap * r.shp.nkv * head_dim * 2;
    const ik_b = s.cap * index_dim * 2;
    const pl_b = @max(((s.cap + index_ratio - 1) / index_ratio) * index_dim * 2, 64);
    for (0..r.tp) |rk| {
        const d = &r.devs[rk];
        const rs = &s.ranks[rk];
        for (0..r.shp.model.linear()) |li| {
            d.freeBuf(rs.conv[li], conv_b);
            d.freeBuf(rs.state[li], st_b);
            d.freeBuf(rs.saved_proj[li], sproj_b);
            d.freeBuf(rs.tmp_state[li], st_b);
        }
        for (0..r.shp.model.attention()) |ai| {
            d.freeBuf(rs.kc[ai], kv_b);
            d.freeBuf(rs.vc[ai], kv_b);
            d.freeBuf(rs.ikc[ai], ik_b);
            d.freeBuf(rs.pooled[ai], pl_b);
        }
        d.freeBuf(rs.ple_tail, ple_tail_n * r.shp.model.wide() * 2);
        d.freeBuf(rs.saved_ple_nrow, max_verify_rows * r.shp.model.wide() * 2);
        if (rs.mtp_kc) |p| d.freeBuf(p, kv_b);
        if (rs.mtp_vc) |p| d.freeBuf(p, kv_b);
        if (rs.mtp_ikc) |p| d.freeBuf(p, ik_b);
        if (rs.mtp_pooled) |p| d.freeBuf(p, pl_b);
        d.freeBuf(rs.last_streams, r.shp.model.wide() * 2);
        d.freeBuf(rs.verify_streams, max_verify_rows * r.shp.model.wide() * 2);
        d.freeBuf(rs.mtp_out, r.shp.model.wide() * 2);
        r.gpus[rk] = d.g;
    }
    if (r.df) |df| {
        df.freeSeq(&r.devs[0], &s.df);
        r.gpus[0] = r.devs[0].g;
    }
    r.gpa.destroy(s);
}

pub fn bind(r: *Runner, s: *Seq) void {
    r.cur = s;
}

/// Checksum every per-rank sequence-state buffer through the d2h staging path.
/// XPU_STATE_DIFF=1 prints one line per buffer so a cross-cycle diff names the
/// unrestored buffer.
pub fn stateDigest(r: *Runner, s: *Seq, tag: []const u8) !void {
    const on = @import("sys").environment.read(bool, "XPU_STATE_DIFF", false) catch false;
    if (!on) return;
    const conv_b = (gdn_taps - 1) * r.shp.gdn_conv * 2;
    const st_b = r.shp.nv * 128 * 128 * 4;
    const wide = r.shp.model.wide();
    const d0 = &r.devs[0];
    if (d0.staging.len == 0) {
        const cap: usize = 8 << 20;
        d0.staging = @as([*]u8, @ptrCast(try d0.g.hostAlloc(cap)))[0..cap];
    }
    const H = struct {
        fn buf(d: *Dev, ptr: *anyopaque, bytes: usize, out: *std.hash.XxHash64) !void {
            const n = @min(d.staging.len, bytes);
            try d.sync();
            try d.copy(d.staging.ptr, ptr, n);
            try d.sync();
            out.*.update(d.staging[0..n]);
        }
    };
    for (0..r.tp) |rk| {
        const d = &r.devs[rk];
        const rs = &s.ranks[rk];
        for (0..r.shp.model.linear()) |li| {
            var h1 = std.hash.XxHash64.init(0);
            try H.buf(d, rs.conv[li], conv_b, &h1);
            std.debug.print("STATE {s} rk{d} conv[{d}] {x:0>16}\n", .{ tag, rk, li, h1.final() });
            var h2 = std.hash.XxHash64.init(0);
            try H.buf(d, rs.state[li], st_b, &h2);
            std.debug.print("STATE {s} rk{d} state[{d}] {x:0>16}\n", .{ tag, rk, li, h2.final() });
        }
        for (0..r.shp.model.attention()) |ai| {
            const kv_bytes: usize = @min(s.cap, 4096) * r.shp.nkv * head_dim * (if (r.kv8) @as(usize, 1) else 2) + @min(s.cap, 4096) * r.shp.nkv * 4;
            var hk = std.hash.XxHash64.init(0);
            try H.buf(d, rs.kc[ai], kv_bytes, &hk);
            std.debug.print("STATE {s} rk{d} kc[{d}] {x:0>16}\n", .{ tag, rk, ai, hk.final() });
            var hv = std.hash.XxHash64.init(0);
            try H.buf(d, rs.vc[ai], kv_bytes, &hv);
            std.debug.print("STATE {s} rk{d} vc[{d}] {x:0>16}\n", .{ tag, rk, ai, hv.final() });
        }
        var hp = std.hash.XxHash64.init(0);
        try H.buf(d, rs.ple_tail, ple_tail_n * wide * 2, &hp);
        std.debug.print("STATE {s} rk{d} ple_tail {x:0>16}\n", .{ tag, rk, hp.final() });
        var hl = std.hash.XxHash64.init(0);
        try H.buf(d, rs.last_streams, wide * 2, &hl);
        std.debug.print("STATE {s} rk{d} last_streams {x:0>16}\n", .{ tag, rk, hl.final() });
    }
}

pub fn resetSeq(r: *Runner, s: *Seq) !void {
    try r.syncAll();
    const conv_b = (gdn_taps - 1) * r.shp.gdn_conv * 2;
    const st_b = r.shp.nv * 128 * 128 * 4;
    for (0..r.tp) |rk| {
        const d = &r.devs[rk];
        const rs = &s.ranks[rk];
        for (0..r.shp.model.linear()) |li| {
            try d.zeroBuf(rs.conv[li], conv_b);
            try d.zeroBuf(rs.state[li], st_b);
        }
        try d.zeroBuf(rs.ple_tail, ple_tail_n * r.shp.model.wide() * 2);
        try d.zeroBuf(rs.saved_ple_nrow, max_verify_rows * r.shp.model.wide() * 2);
        try d.zeroBuf(rs.last_streams, r.shp.model.wide() * 2);
        try d.zeroBuf(rs.verify_streams, max_verify_rows * r.shp.model.wide() * 2);
        for (0..r.shp.model.linear()) |li| {
            try d.zeroBuf(rs.saved_proj[li], max_verify_rows * r.shp.gdn_pw * 2);
            try d.zeroBuf(rs.tmp_state[li], st_b);
        }
        // The attention KV, indexer cache and pooled scratch hold the previous
        // cycle's decode rows; a fresh cycle must not read them. Windowed to the
        // rows a decode cycle can touch (the full-cap zero trips the driver).
        const zc: usize = @min(s.cap, 4096);
        const kv_bytes: usize = zc * r.shp.nkv * head_dim * (if (r.kv8) @as(usize, 1) else 2) + zc * r.shp.nkv * 4;
        for (0..r.shp.model.attention()) |ai| {
            try d.zeroBuf(rs.kc[ai], kv_bytes);
            try d.zeroBuf(rs.vc[ai], kv_bytes);
        }
    }
    if (r.df) |df| try df.resetSeq(&r.devs[0], &s.df);
    s.pos = 0;
    s.history = .{ r.eos, r.eos };
    s.win_open = false;
    s.win_rows = 0;
    // The sparse-attention partials (pm/pl/po) are read before fully written in
    // some merge paths; a fresh cycle must start them clean. XPU_ZERO_QSAP=0 to
    // skip (debug only).
    if (@import("sys").environment.read(bool, "XPU_ZERO_QSAP", true) catch true) {
        const d = &r.devs[0];
        try d.zeroBuf(r.acts[0].pm, r.chunk_cap * 8 * 65 * 4 * 2);
    }
    // The rank-0 phase arena holds prefill scratch; a fresh cycle must not read
    // anything left from the previous one. Per-group gates bisect the reader:
    // XPU_ZERO_PLE / XPU_ZERO_GDN / XPU_ZERO_QSA / XPU_ZERO_MOE (0..3).
    {
        const d = &r.devs[0];
        const arena = r.acts[0].phase_arena;
        const nb_max = @max((r.max_len + index_ratio - 1) / index_ratio, 64);
        const lay = arena_mod.Layout.compute(r.shp, r.chunk_cap, nb_max, ld.streams * r.chunk_cap);
        var off: usize = 0;
        const gates = [4]struct { env: [:0]const u8, bytes: usize }{
            .{ .env = "XPU_ZERO_PLE", .bytes = lay.ple_bytes },
            .{ .env = "XPU_ZERO_GDN", .bytes = lay.gdn_bytes },
            .{ .env = "XPU_ZERO_QSA", .bytes = lay.qsa_bytes },
            .{ .env = "XPU_ZERO_MOE", .bytes = lay.moe_bytes },
        };
        for (gates) |g| {
            if (@import("sys").environment.read(bool, g.env, false) catch false)
                try d.zeroBuf(@ptrFromInt(@intFromPtr(arena.ptr) + off), g.bytes);
            off += g.bytes;
        }
        // Fine-grained: the small index/router buffers inside the QSA and MoE groups.
        const sm_gates = [9]struct { env: [:0]const u8, ptr: *anyopaque, bytes: usize }{
            .{ .env = "XPU_ZERO_SC", .ptr = r.acts[0].qsa_sc, .bytes = r.chunk_cap * 64 * 4 },
            .{ .env = "XPU_ZERO_IDS", .ptr = r.acts[0].qsa_ids, .bytes = 16 * 2052 * 4 },
            .{ .env = "XPU_ZERO_PMHEAD", .ptr = r.acts[0].pm, .bytes = 16 * 8 * 65 * 4 },
            .{ .env = "XPU_ZERO_PMFULL", .ptr = r.acts[0].pm, .bytes = r.chunk_cap * 8 * 65 * 4 },
            .{ .env = "XPU_ZERO_PLFULL", .ptr = r.acts[0].pl, .bytes = r.chunk_cap * 8 * 65 * 4 },
            .{ .env = "XPU_ZERO_POHEAD", .ptr = r.acts[0].po, .bytes = 8 << 20 },
            .{ .env = "XPU_ZERO_NKR", .ptr = r.acts[0].qsa_nkr, .bytes = r.chunk_cap * 8 },
            .{ .env = "XPU_ZERO_QSASM", .ptr = r.acts[0].qsa_sc, .bytes = r.chunk_cap * 64 * 4 + r.chunk_cap * 2052 * 4 + r.chunk_cap * 8 },
            .{ .env = "XPU_ZERO_MOESM", .ptr = r.acts[0].router_l, .bytes = r.chunk_cap * 514 * 4 + r.chunk_cap * 11 * 4 + r.chunk_cap * 10 * 4 + r.chunk_cap * 11 * 4 },
        };
        for (sm_gates) |g| {
            if (@import("sys").environment.read(bool, g.env, false) catch false)
                try d.zeroBuf(g.ptr, g.bytes);
        }
    }
    try stateDigest(r, s, "post-reset");
}

// Prompt Cache Snapshots

pub fn snapBytes(r: *const Runner, at: u32) u64 {
    if (r.host_cache) return host_cache.slabLayout(r.shp, r.tp, r.has_mtp, at);
    const conv_b: u64 = (gdn_taps - 1) * r.shp.gdn_conv * 2;
    const st_b: u64 = r.shp.nv * 128 * 128 * 4;
    const kv_b: u64 = @as(u64, at) * r.shp.nkv * head_dim * 2;
    const ik_b: u64 = @as(u64, at) * index_dim * 2;
    const pl_b: u64 = @as(u64, (at + 3) / 4) * index_dim * 2;
    const attn_total: u64 = r.shp.model.attention() + @as(u64, @intFromBool(r.has_mtp));
    const per_rank = r.shp.model.linear() * (conv_b + st_b) + attn_total * (2 * kv_b + ik_b + pl_b) + (ple_tail_n + 1) * r.shp.model.wide() * 2;
    return per_rank * @as(u64, r.tp) + if (r.df) |df| @as(u64, df.ringBytes()) else 0;
}

pub fn snapSave(r: *Runner, at: u32) !*Snap {
    const s = r.cur;
    if (s.pos != at or s.win_open) return error.SnapshotOutOfStep;
    try r.syncAll();
    const sn = try r.gpa.create(Snap);
    errdefer r.gpa.destroy(sn);
    sn.* = .{ .at = at, .history = s.history };
    if (r.host_cache) {
        try host_cache.saveHost(r, sn, s, at);
        return sn;
    }
    const conv_b = (gdn_taps - 1) * r.shp.gdn_conv * 2;
    const st_b = r.shp.nv * 128 * 128 * 4;
    const kv_b = @as(usize, at) * r.shp.nkv * head_dim * 2;
    const ik_b = @as(usize, at) * index_dim * 2;
    const pl_b = @as(usize, (at + 3) / 4) * index_dim * 2;
    for (0..r.tp) |rk| {
        const d = &r.devs[rk];
        const rs = &s.ranks[rk];
        for (0..r.shp.model.linear()) |li| {
            sn.conv[rk][li] = try d.allocBuf(conv_b);
            sn.state[rk][li] = try d.allocBuf(st_b);
            try d.copy(sn.conv[rk][li], rs.conv[li], conv_b);
            try d.copy(sn.state[rk][li], rs.state[li], st_b);
        }
        for (0..r.shp.model.attention()) |ai| {
            sn.kc[rk][ai] = try d.allocBuf(@max(kv_b, 64));
            sn.vc[rk][ai] = try d.allocBuf(@max(kv_b, 64));
            sn.ikc[rk][ai] = try d.allocBuf(@max(ik_b, 64));
            sn.pooled[rk][ai] = try d.allocBuf(@max(pl_b, 64));
            if (kv_b > 0) try d.copy(sn.kc[rk][ai], rs.kc[ai], kv_b);
            if (kv_b > 0) try d.copy(sn.vc[rk][ai], rs.vc[ai], kv_b);
            if (ik_b > 0) try d.copy(sn.ikc[rk][ai], rs.ikc[ai], ik_b);
            if (pl_b > 0) try d.copy(sn.pooled[rk][ai], rs.pooled[ai], pl_b);
        }
        sn.ple_tail[rk] = try d.allocBuf(ple_tail_n * r.shp.model.wide() * 2);
        try d.copy(sn.ple_tail[rk], rs.ple_tail, ple_tail_n * r.shp.model.wide() * 2);
        sn.last_streams[rk] = try d.allocBuf(r.shp.model.wide() * 2);
        try d.copy(sn.last_streams[rk], rs.last_streams, r.shp.model.wide() * 2);
        if (r.has_mtp) {
            sn.mtp_kc[rk] = try d.allocBuf(@max(kv_b, 64));
            sn.mtp_vc[rk] = try d.allocBuf(@max(kv_b, 64));
            sn.mtp_ikc[rk] = try d.allocBuf(@max(ik_b, 64));
            sn.mtp_pooled[rk] = try d.allocBuf(@max(pl_b, 64));
            if (kv_b > 0) try d.copy(sn.mtp_kc[rk].?, rs.mtp_kc.?, kv_b);
            if (kv_b > 0) try d.copy(sn.mtp_vc[rk].?, rs.mtp_vc.?, kv_b);
            if (ik_b > 0) try d.copy(sn.mtp_ikc[rk].?, rs.mtp_ikc.?, ik_b);
            if (pl_b > 0) try d.copy(sn.mtp_pooled[rk].?, rs.mtp_pooled.?, pl_b);
        }
        r.gpus[rk] = d.g;
    }
    if (r.df) |df| {
        const d0 = &r.devs[0];
        sn.df_ring = try d0.allocBuf(df.ringBytes());
        try d0.copy(sn.df_ring.?, s.df.ring.?, df.ringBytes());
        sn.df_cur = s.df.cur;
        r.gpus[0] = d0.g;
    }
    try r.syncAll();
    return sn;
}

pub fn snapRestore(r: *Runner, sn: *const Snap) !void {
    const s = r.cur;
    try r.syncAll();
    if (sn.host_slab != null) return host_cache.restoreHost(r, sn, s);
    const conv_b = (gdn_taps - 1) * r.shp.gdn_conv * 2;
    const st_b = r.shp.nv * 128 * 128 * 4;
    const kv_b = @as(usize, sn.at) * r.shp.nkv * head_dim * 2;
    const ik_b = @as(usize, sn.at) * index_dim * 2;
    const pl_b = @as(usize, (sn.at + 3) / 4) * index_dim * 2;
    for (0..r.tp) |rk| {
        const d = &r.devs[rk];
        const rs = &s.ranks[rk];
        for (0..r.shp.model.linear()) |li| {
            try d.copy(rs.conv[li], sn.conv[rk][li], conv_b);
            try d.copy(rs.state[rk * 0 + li], sn.state[rk][li], st_b);
        }
        for (0..r.shp.model.attention()) |ai| {
            if (kv_b > 0) try d.copy(rs.kc[ai], sn.kc[rk][ai], kv_b);
            if (kv_b > 0) try d.copy(rs.vc[ai], sn.vc[rk][ai], kv_b);
            if (ik_b > 0) try d.copy(rs.ikc[ai], sn.ikc[rk][ai], ik_b);
            if (pl_b > 0) try d.copy(rs.pooled[ai], sn.pooled[rk][ai], pl_b);
        }
        try d.copy(rs.ple_tail, sn.ple_tail[rk], ple_tail_n * r.shp.model.wide() * 2);
        try d.copy(rs.last_streams, sn.last_streams[rk], r.shp.model.wide() * 2);
        if (r.has_mtp) {
            if (kv_b > 0) try d.copy(rs.mtp_kc.?, sn.mtp_kc[rk].?, kv_b);
            if (kv_b > 0) try d.copy(rs.mtp_vc.?, sn.mtp_vc[rk].?, kv_b);
            if (ik_b > 0) try d.copy(rs.mtp_ikc.?, sn.mtp_ikc[rk].?, ik_b);
            if (pl_b > 0) try d.copy(rs.mtp_pooled.?, sn.mtp_pooled[rk].?, pl_b);
        }
    }
    if (r.df) |df| {
        if (sn.df_ring) |ring| {
            try r.devs[0].copy(s.df.ring.?, ring, df.ringBytes());
            s.df.cur = sn.df_cur;
        } else try df.resetSeq(&r.devs[0], &s.df);
    }
    try r.syncAll();
    s.pos = sn.at;
    s.history = sn.history;
    s.win_open = false;
    s.win_rows = 0;
}

pub fn snapDrop(r: *Runner, sn: *Snap) void {
    if (sn.host_slab) |slab| {
        r.syncAll() catch {};
        std.heap.page_allocator.free(slab);
        sn.host_slab = null;
        r.gpa.destroy(sn);
        return;
    }
    r.syncAll() catch {};
    const conv_b = (gdn_taps - 1) * r.shp.gdn_conv * 2;
    const st_b = r.shp.nv * 128 * 128 * 4;
    const kv_b = @max(@as(usize, sn.at) * r.shp.nkv * head_dim * 2, 64);
    const ik_b = @max(@as(usize, sn.at) * index_dim * 2, 64);
    const pl_b = @max(@as(usize, (sn.at + 3) / 4) * index_dim * 2, 64);
    for (0..r.tp) |rk| {
        const d = &r.devs[rk];
        for (0..r.shp.model.linear()) |li| {
            d.freeBuf(sn.conv[rk][li], conv_b);
            d.freeBuf(sn.state[rk][li], st_b);
        }
        for (0..r.shp.model.attention()) |ai| {
            d.freeBuf(sn.kc[rk][ai], kv_b);
            d.freeBuf(sn.vc[rk][ai], kv_b);
            d.freeBuf(sn.ikc[rk][ai], ik_b);
            d.freeBuf(sn.pooled[rk][ai], pl_b);
        }
        d.freeBuf(sn.ple_tail[rk], ple_tail_n * r.shp.model.wide() * 2);
        d.freeBuf(sn.last_streams[rk], r.shp.model.wide() * 2);
        if (sn.mtp_kc[rk]) |p| d.freeBuf(p, kv_b);
        if (sn.mtp_vc[rk]) |p| d.freeBuf(p, kv_b);
        if (sn.mtp_ikc[rk]) |p| d.freeBuf(p, ik_b);
        if (sn.mtp_pooled[rk]) |p| d.freeBuf(p, pl_b);
        r.gpus[rk] = d.g;
    }
    if (sn.df_ring) |ring| {
        if (r.df) |df| r.devs[0].freeBuf(ring, df.ringBytes());
        r.gpus[0] = r.devs[0].g;
    }
    r.gpa.destroy(sn);
}

/// --drafter: loads the DFlash2 drafter in `dir` onto rank 0 (TP 1, 2 or 4) and allocates `own.df`.
pub fn loadDrafter(r: *Runner, dir: []const u8, tap_mixed: bool, df2_shortlist: bool, df2_tp_topk: bool, async_on: bool) !void {
    if (r.has_mtp) return error.DrafterWithMtp;
    const d0 = &r.devs[0];
    const df = try dflash2.Drafter.load(r.gpa, r.io, r.ngram.pool, d0, dir, r.shp.model.hidden, r.shp.model.layers, vocab, r.chunk_cap, tap_mixed);
    errdefer r.gpa.destroy(df);
    df.shortlist_enabled = df2_shortlist;
    df.tp_topk_enabled = df2_tp_topk;
    df.async_enabled = async_on;
    if (r.tp > 1) try dflash2.tpCheck(vocab, r.tp, df.cfg.block);
    r.gpus[0] = d0.g;
    df.host_id = try allocHostSlice(i32, d0, r.gpus[0..r.tp], dflash2.max_async_slots * dflash2.max_block);
    errdefer d0.g.free(@ptrCast(df.host_id.ptr));
    df.host_p = try allocHostSlice(f32, d0, r.gpus[0..r.tp], dflash2.max_async_slots * dflash2.max_block);
    errdefer d0.g.free(@ptrCast(df.host_p.ptr));
    try df.initSeq(d0, &r.own.df);
    errdefer df.freeSeq(d0, &r.own.df);
    r.gpus[0] = d0.g;
    if (r.tp > 1) {
        for (1..r.tp) |rk| try r.devs[rk].g.makeResident(df.h, dflash2.max_block * dflash2.hidden * 2);
        if (df2_tp_topk) try dflash2.shortlist.initTpTopk(r, df);
        for (0..r.tp) |rk| r.gpus[rk] = r.devs[rk].g;
        for (0..2) |slot_i| try ze.Gpu.sharedEvents(r.gpus[0..r.tp], df.evs[slot_i][0..r.tp]);
        for (0..r.tp) |rk| r.devs[rk].g = r.gpus[rk];
    }
    r.df = df;
}

/// Up to `want` DFlash2 drafts after `anchor` at the bound stream's position `committed` (TP 1, 2 or 4).
pub const dflashPropose = df2_async.propose;
