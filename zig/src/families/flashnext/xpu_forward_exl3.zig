//! The EXL3 weight GEMMs of the Qwen3.8-27B XPU forward (PR 4 wiring contract section 5):
//! one dispatch target for every trellis projection, reached from forward.gemmRows's guard
//! when Proj.exl3 is set. The prompt (wide) path dequantizes the fused slot's parts into
//! their column ranges of the shared fp16 scratch with the rotation and the entry scales
//! baked in (the A1 design — exl3_dequant128_c per part, then ONE exl3_prompt16 over the
//! padded NT: no rot_in/rot_out kernels and no per-part GEMM launches, and A is the raw
//! activations), and the decode path (m <= 16, and the head's rows — always <= 16 and
//! never wide, forward.zig's first/rows) runs the fp16-output trellis GEMVs per part.
//! PROMPT/DECODE ASYMMETRY (the PR 3 open operator decision, still standing for PR 5):
//! the prompt dequant uses the exact integer codebook form and the decode GEMVs the fast
//! fp32 form, so prompt-vs-decode logits differ by up to half an fp16 ulp per weight
//! until the variants match (pr3-prompt-kernel-design.md, Measured/Contract notes).
const std = @import("std");
const dev = @import("xpu_store.zig");
const fwd = @import("xpu_forward.zig");
const load = @import("xpu_load.zig");
const weights = @import("xpu_weights.zig");
const exl3_model = @import("xpu_exl3_model.zig");
const off = dev.off;

/// The fused per-slot launch's part descriptor: the kernel-side PartDesc (exl3_h.cl) with
/// the device pointers as integers, passed by value as a kernel argument. The layout must
/// stay 64 bytes: 4 ints then 6 u64s.
const PartDesc = extern struct {
    n: i32,
    halves: i32,
    ksl: i32,
    pad: i32,
    tr: u64,
    suh: u64,
    svh: u64,
    xt: u64,
    yf: u64,
    y: u64,
};

// ---- XPU_EXL3_TRACE: the fault-localizing trace. dev.launch prints every queued command
// and drains the command list after it (dev.zig), so the last line before a device-lost is
// the command that caused it; the EXL3 launches prepend this line with the args that
// decide their footprint. Unset, the cost is a cached getenv per launch and per copy ----
var trace_on: ?bool = null;
var trace_call: u32 = 0; // gemmRows calls so far: /4 is the layer of a slot call

fn tracing() bool {
    if (trace_on == null) trace_on = std.c.getenv("XPU_EXL3_TRACE") != null;
    return trace_on.?;
}

/// What a fused handle is, from its (K, N) — Proj carries no name (the shapes of
/// qwen27.zig: D 5120, FF 17408, GDN_IN 16640, ATT_IN 14336, VOCAB 248320).
fn slotName(k: u32, n: u32, head: bool) []const u8 {
    if (head) return "head";
    if (k == 5120 and n == 34816) return "gu";
    if (k == 17408 and n == 5120) return "down";
    if (k == 5120 and n == 14336) return "qkv";
    if (k == 5120 and n == 16640) return "mixer_in";
    if (k == 6144 and n == 5120) return "mixer_out";
    return "other";
}

/// One launch's identity, printed before the launch so a faulting command's line is the
/// last one out: the call counter, the slot, the part role, the kernel, the grid and the
/// args that decide its memory footprint (K, the NT pitch, the part's N and column base
/// n0, the fused parts' column total sumn, the row count M, the width), plus the four
/// device pointers it touches. dev.launch's own line and drain follow it.
fn trLaunch(call: u32, slot: []const u8, role: []const u8, part: u32, nparts: u32,
    name: []const u8, gx: u32, gy: u32, K: i32, NT: i32, N: i32, n0: i32, sumn: i32, M: i32, halves: i32,
    p0: *anyopaque, p1: ?*anyopaque, p2: ?*anyopaque, p3: ?*anyopaque) void {
    std.debug.print(
        \\EXL3TR call={d} layer~{d} {s} {s} {d}/{d} {s} gx={d} gy={d} K={d} NT={d} sumn={d} N={d} n0={d} M={d} halves={d} P0={x} P1={x} P2={x} P3={x}
        \\
    , .{ call, @divTrunc(call - 1, 4), slot, role, part, nparts, name, gx, gy, K, NT, sumn, N, n0, M, halves,
        @intFromPtr(p0), ptrBits(p1), ptrBits(p2), ptrBits(p3) });
}

fn ptrBits(p: ?*anyopaque) usize {
    return if (p) |q| @intFromPtr(q) else 0;
}

/// One EXL3 weight GEMM: out fp16 [m, w.n] = h fp16 [m, w.k] · W_effᵀ.
/// wide: per-part exl3_dequant128_c into the wscr column ranges, then ONE exl3_prompt16
///       over the fused NT (the A1 design: rotation baked, no rot_in/rot_out, no
///       per-part GEMM — pr3-prompt-kernel-design.md "Decision: A1"; the brief's
///       "per-part launches are NOT needed" is about the GEMM, not the dequant).
/// !wide: per-part exl3_decode2_h / exl3_decode2_t1_h (fp16 Y) across the part's
///        column range; m <= 16; head with rows > 16 (or the unreachable wide head):
///        error.Exl3HeadRows (contract section 3 — the head keeps its own trellis-decode
///        path, no 2.54 GB slab, and never touches the scratch).
/// The dequant pass runs once per (chunk, projection) — the fused slot's parts share it.
/// The tail mirrors forward.gemmRows's hook (PR 5 fidelity drops in; zero-cost when null).
pub fn gemmRows(d: *dev.Dev, hx: *const exl3_model.Exl3, wscr: ?*anyopaque, h: *anyopaque, ahi: *anyopaque, alo: *anyopaque,
    w: load.Proj, out: *anyopaque, m: u32, wide: bool) !void {
    _ = ahi; // the EXL3 path reads neither plane: no per-group scales exist, the scales and the rotation are baked into the dequant
    _ = alo;
    const K: i32 = @intCast(w.k);
    const NT: i32 = @intCast(hx.nt); // the padded Proj.n: the wscr pitch and the out pitch the consumers already match (a.p, a.r, a.logits)
    const tr = tracing();
    if (tr) trace_call += 1;
    const call = trace_call;
    const slot = slotName(w.k, w.n, hx.head);
    const nparts: u32 = @intCast(hx.parts.len);
    var sumn: i32 = 0; // the fused parts' real columns, against the NT the GEMM walks
    if (tr) {
        for (hx.parts) |p| sumn += @intCast(p.n);
    }
    if (hx.head) {
        // reachable head rows are 1..16 and never wide (forward.zig:433-434 and gemm's m > 16);
        // if it ever arrives, refuse loudly rather than answer wrong (contract section 3).
        if (wide or m > 16) return error.Exl3HeadRows;
        try gemvs(d, hx, h, out, m, K, NT, call, slot, tr, sumn);
    } else if (wide) {
        // the dequant slab exists only on the wide path; the GEMVs stage their own Xt
        const s = wscr orelse return error.Exl3NoScratch;
        for (hx.parts, 0..) |p, pi| { // one dequant pass per (chunk, projection): each part decodes exactly into columns [n0, n0 + p.n) of the slab
            const gx: u32 = @intCast(w.k / 128);
            const gy: u32 = (p.n + 127) / 128;
            if (tr) trLaunch(call, slot, "dequant", @intCast(pi), nparts, "exl3_dequant128_c", gx, gy,
                K, NT, @intCast(p.n), @intCast(p.n0), sumn, @intCast(m), @intCast(p.halves), p.tr, p.suh, p.svh, s);
            try d.launch(d.k.exl3_dequant128_c, .{ .x = gx, .y = gy }, .{
                p.tr,        p.suh,   p.svh,   s,           K,
                @as(i32, @intCast(p.n)), NT, @as(i32, @intCast(p.halves)), @as(i32, @intCast(p.n0)),
            });
        }
        // one fused GEMM over the whole padded NT: A is the raw fp16 activations [m, K],
        // B the [K][NT] slab, C written NT-pitched — the exl3PromptProbe's launches, and
        // no suh/svh here (baked into the dequant, the A1 design).
        const gx: u32 = @intCast((m + 127) / 128);
        const gy: u32 = hx.nt / 128;
        if (tr) trLaunch(call, slot, "gemm", 0, nparts, "exl3_prompt16", gx, gy, K, NT,
            @intCast(hx.nt), 0, sumn, @intCast(m), 0, h, s, out, null);
        try d.launch(d.k.exl3_prompt16, .{ .x = gx, .y = gy },
            .{ h, s, out, @as(i32, @intCast(m)), NT, K });
    } else {
        if (m > 16) return error.Exl3Rows; // the prompt paths pass wide; the GEMVs hold eight rows a launch and sixteen a projection
        try gemvs(d, hx, h, out, m, K, NT, call, slot, tr, sumn);
    }
    if (fwd.gemm_hook) |f| try f(d, h, w, out, m);
}

/// The decode GEMVs' Xt staging is a process-global; a new runner must not reuse the old one's pointer.
pub fn exl3ResetXscr() void {
    xscr = null;
    xscr_elts = 0;
    yscr = null;
    yscr_elts = 0;
}

/// The fp16-output trellis GEMVs across the fused slot's column ranges, with the format's
/// scales and both Hadamards around them: the raw-word GEMVs compute Z[b] = Σ_a Xt[a] ·
/// W_q[a][b], so each part runs exl3_xform_h first (Xt = H_K (X ⊙ suh), per part because
/// suh is per part) and exl3_yscale_h after (Y = svh ⊙ (H_N Z)) — the two rotations and
/// two scale vectors of the host oracle's diag(suh) H_K W_q H_N diag(svh)
/// (core/exl3_format.zig:200-212), which dequant128_c bakes into the slab for the prompt
/// path. The Xt staging is this file's own grow-only device buffer (the GEMVs' input,
/// [16][K] fp16; parts are serial, so one buffer serves the whole slot and the head).
/// The part's rows land at out's columns [n0, n0 + p.n) at the fused row pitch NT — Y
/// travels pre-shifted to the column base and the kernel's NT argument carries the pitch
/// (the frozen exl3_decode2 couples the two through one N argument, which only fits a
/// single-part projection). kslices = 1: the kernels' slice layout (exl3.cl:44-51,115-119,
/// 171-175) writes slice sums to disjoint rows [ks·T, ks·T+T) and only the probe reduces
/// them host-side (Y sized kslices·T·N, qwen27_main.zig:500), so any kslices > 1 would show
/// the consumers partial sums; the single slice covers all of K/16 (its kt_end rule).
/// The head is unaffected: the probe's divisor rule already yields kslices = 1 at
/// N/16 = 15520 ≥ 2048 (contract section 3), the shape this loop launches for it.
fn gemvs(d: *dev.Dev, hx: *const exl3_model.Exl3, h: *anyopaque, out: *anyopaque, m: u32, K: i32, NT: i32,
    call: u32, slot: []const u8, tr: bool, sumn: i32) !void {
    const nparts: u32 = @intCast(hx.parts.len);
    const xt = try xscratch(d, m, K);
    const gxk: u32 = @intCast(@divExact(K, 128)); // the xform's k blocks; K % 128 == 0 (the loader admits it)
    const mi: i32 = @intCast(m);
    if (m == 1 and nparts <= 4) {
        // F4: one launch per slot for xform, GEMV and yscale. The parts' descriptors are
        // the kernels' arguments (PartDesc by value); the grid's z spans the parts and
        // the out-of-range workgroups return, so the fused launches do the same per-part
        // work as the per-part path. Bit-identical output; the bench tokens certify it.
        var ksl_max: u32 = 1;
        var gx_max: u32 = 0;
        var gxn_max: u32 = 0;
        for (hx.parts) |p| {
            const gx: u32 = @intCast(p.n / 16);
            ksl_max = @max(ksl_max, sliceCount(gx));
            gx_max = @max(gx_max, gx);
            gxn_max = @max(gxn_max, @as(u32, @intCast(p.n / 128)));
        }
        const xtf = try xscratch(d, nparts * m, K);
        const yff = try yscratch(d, @as(usize, nparts) * @as(usize, ksl_max) * @as(usize, @intCast(NT)));
        var descs: [4]PartDesc = @splat(@as(PartDesc, .{ .n = 0, .halves = 0, .ksl = 0, .pad = 0, .tr = 0, .suh = 0, .svh = 0, .xt = 0, .yf = 0, .y = 0 }));
        for (hx.parts, 0..) |p, pi| {
            descs[pi] = .{
                .n = @intCast(p.n),
                .halves = @intCast(p.halves),
                .ksl = @intCast(sliceCount(@intCast(p.n / 16))),
                .pad = 0,
                .tr = @intFromPtr(p.tr),
                .suh = @intFromPtr(p.suh),
                .svh = @intFromPtr(p.svh),
                .xt = @intFromPtr(xtf) + @as(usize, pi) * @as(usize, m) * @as(usize, @intCast(K)) * 2,
                .yf = @intFromPtr(yff) + @as(usize, pi) * @as(usize, ksl_max) * @as(usize, @intCast(NT)) * 4,
                .y = @intFromPtr(out) + @as(usize, p.n0) * 2,
            };
        }
        const p0 = hx.parts[0];
        if (tr) trLaunch(call, slot, "xformf", 0, nparts, "exl3_xform_fused", gxk, m, K, NT,
            @intCast(p0.n), @intCast(p0.n0), sumn, mi, @intCast(p0.halves), h, xtf, null, null);
        try d.launch(d.k.exl3_xform_fused, .{ .x = gxk, .y = m, .z = nparts }, .{ h, descs[0], descs[1], descs[2], descs[3], K, mi });
        if (tr) trLaunch(call, slot, "gemv1f", 0, nparts, "exl3_decode2_t1_slice_fused", gx_max, ksl_max, K, NT,
            @intCast(p0.n), @intCast(p0.n0), sumn, 1, @intCast(p0.halves), p0.tr, xtf, yff, null);
        try d.launch(d.k.exl3_decode2_t1_slice_fused, .{ .x = gx_max, .y = ksl_max, .z = nparts }, .{ descs[0], descs[1], descs[2], descs[3], K, NT });
        if (tr) trLaunch(call, slot, "ysumsf", 0, nparts, "exl3_yscale_sum_fused", gxn_max, m, K, NT,
            @intCast(p0.n), @intCast(p0.n0), sumn, mi, @intCast(p0.halves), yff, null, null, null);
        try d.launch(d.k.exl3_yscale_sum_fused, .{ .x = gxn_max, .y = m, .z = nparts }, .{ descs[0], descs[1], descs[2], descs[3], NT, mi });
        return;
    }
    for (hx.parts, 0..) |p, pi| {
        const N: i32 = @intCast(p.n);
        const halves: i32 = @intCast(p.halves); // the part's own width, 2..16 (step 5: odd halves are mul1's half steps)
        const y = off(out, @as(usize, p.n0) * 2);
        const gx: u32 = @intCast(p.n / 16);
        // (a) the part's entry: suh then H_K, into the staging row block the GEMV reads
        if (tr) trLaunch(call, slot, "xform", @intCast(pi), nparts, "exl3_xform_h", gxk, m, K, NT,
            N, @intCast(p.n0), sumn, mi, halves, h, p.suh, xt, null);
        try d.launch(d.k.exl3_xform_h, .{ .x = gxk, .y = m }, .{ h, p.suh, xt, K, mi });
        // (b) the raw trellis words against the transformed row. The small-N parts are
        // latency-bound at one slice (a few hundred workgroups); K-slicing lifts them to
        // the measured plateau (slice probe, 2026-10-30, real byte count: down 42 -> 97
        // GB/s at 16 slices, mixer_out 59 -> 125 at 16, mixer_in 68 -> 126 at 8, gu 55 ->
        // 89 at 8). Slices land in fp32 partial rows and are folded in fixed order by the
        // yscale sum; the rounding point is the single-slice kernel's (fp16 Z before the
        // rotation), so only the fp32 summation association moves.
        var yf: ?*anyopaque = null;
        var ksl: u32 = 1;
        if (m == 1) {
            ksl = sliceCount(gx);
            if (ksl == 1) {
                if (tr) trLaunch(call, slot, "gemv1", @intCast(pi), nparts, "exl3_decode2_t1_h", gx, 1,
                    K, NT, N, @intCast(p.n0), sumn, 1, halves, p.tr, xt, y, null);
                // exl3_h.cl ships compiled at the 256-register GRF (build/xpu.zig): this
                // GEMV's small-N parts (a few hundred one-sub-group workgroups a launch,
                // each walking the whole K serially) are latency-bound on the trellis loads
                // and the bigger register file doubles the compiler's load hoisting — the
                // decode GEMV measured 259.6 → 184.2 ms a token, 37.6 → 52.9 GB/s (the
                // per-slot breakdown and why the wide parts keep it are at the kernel,
                // exl3_h.cl's exl3_decode2_t1_h). Same source either width: bit-identical
                // sums, gate-verified (--bench tokens, the seam at 0/248320, halfstep T-HS-5).
                try d.launch(d.k.exl3_decode2_t1_h, .{ .x = gx, .y = 1 },
                    .{ p.tr, xt, y, K, N, @as(i32, 1), halves, @as(i32, 1), NT });
            } else {
                yf = try yscratch(d, @as(usize, ksl) * @as(usize, @intCast(NT)));
                if (tr) trLaunch(call, slot, "gemv1s", @intCast(pi), nparts, "exl3_decode2_t1_slice_h", gx, ksl,
                    K, NT, N, @intCast(p.n0), sumn, 1, halves, p.tr, xt, yf, null);
                try d.launch(d.k.exl3_decode2_t1_slice_h, .{ .x = gx, .y = ksl },
                    .{ p.tr, xt, yf.?, K, N, @as(i32, 1), halves, @as(i32, @intCast(ksl)), NT });
            }
        } else {
            // rows 2..16: the kernels hold eight rows a launch — the same kernel at row
            // offsets 0 and 8 when m > 8, X advanced by 8 rows of K halves and Y by 8 rows
            // of the pitch NT (the kernel's Y indexing: (ks·T + t)·NT + …, exl3_h.cl:74).
            if (tr) trLaunch(call, slot, "gemv8a", @intCast(pi), nparts, "exl3_decode2_h", gx, 1,
                K, NT, N, @intCast(p.n0), sumn, @intCast(@min(m, 8)), halves, p.tr, xt, y, null);
            try d.launch(d.k.exl3_decode2_h, .{ .x = gx, .y = 1 },
                .{ p.tr, xt, y, K, N, @as(i32, @intCast(@min(m, 8))), halves, @as(i32, 1), NT });
            if (m > 8) {
                const x2 = off(xt, 8 * @as(usize, @intCast(K)) * 2);
                const y2 = off(y, 8 * @as(usize, @intCast(NT)) * 2);
                if (tr) trLaunch(call, slot, "gemv8b", @intCast(pi), nparts, "exl3_decode2_h", gx, 1,
                    K, NT, N, @intCast(p.n0), sumn, @intCast(m - 8), halves, p.tr, x2, y2, null);
                try d.launch(d.k.exl3_decode2_h, .{ .x = gx, .y = 1 }, .{
                    p.tr, x2,   y2,   K, N, @as(i32, @intCast(m - 8)),
                    halves, @as(i32, 1), NT,
                });
            }
        }
        // (c) the part's exit: H_N along its own columns (the admitted parts have N a
        // multiple of 128, so no block straddles), then svh. A sliced GEMV folds its
        // fp32 partials here in fixed slice order; the unsliced path reads Y as before.
        const gxn: u32 = @intCast(p.n / 128);
        if (yf) |yfp| {
            if (tr) trLaunch(call, slot, "ysums", @intCast(pi), nparts, "exl3_yscale_sum_h", gxn, m, K, NT,
                N, @intCast(p.n0), sumn, mi, halves, yfp, p.svh, null, null);
            try d.launch(d.k.exl3_yscale_sum_h, .{ .x = gxn, .y = m }, .{ yfp, y, p.svh, N, NT, mi, @as(i32, @intCast(ksl)) });
        } else {
            if (tr) trLaunch(call, slot, "yscale", @intCast(pi), nparts, "exl3_yscale_h", gxn, m, K, NT,
                N, @intCast(p.n0), sumn, mi, halves, y, p.svh, null, null);
            try d.launch(d.k.exl3_yscale_h, .{ .x = gxn, .y = m }, .{ y, p.svh, N, NT, mi });
        }
    }
}

/// The decode GEMVs' Xt staging, fp16 [rows][K]: grow-only, one buffer for the process (a
/// slot's parts and both row halves share it, and one Runner owns the device at a time).
var xscr: ?*anyopaque = null;
var xscr_elts: usize = 0;

fn xscratch(d: *dev.Dev, rows: u32, K: i32) !*anyopaque {
    const n = @as(usize, rows) * @as(usize, @intCast(K));
    if (n > xscr_elts) {
        if (xscr) |old| {
            try d.sync(); // the async list may still read the old staging buffer
            d.g.free(old);
        }
        xscr = try d.alloc_(n * 2);
        xscr_elts = n;
    }
    return xscr.?;
}

/// Slices per launch at the measured optima (slice probe, 2026-10-30, real byte count):
/// N <= 5120 (down, mixer_out, qkv-sized parts) 16 slices (97/125 GB/s), the
/// 8-32k-column slots (gu, mixer_in) 8 (89/126), and a launch already at 4096+
/// workgroups (the head) stays one. The rule is a fit to the five probed shapes, not a
/// general model; re-measure if a slot's shape changes.
fn sliceCount(gx: u32) u32 {
    if (gx == 0) return 1;
    if (gx <= 320) return 16;
    if (gx < 4096) return 8;
    return 1;
}

/// The slice GEMV's fp32 partial staging, [kslices][NT] floats: grow-only, like xscr.
/// Allocate before freeing: a failed allocation leaves the previous buffer valid. The
/// list is async, so a grow drains the queue before freeing the old buffer.
var yscr: ?*anyopaque = null;
var yscr_elts: usize = 0;

fn yscratch(d: *dev.Dev, elts: usize) !*anyopaque {
    if (elts > yscr_elts) {
        const fresh = try d.alloc_(elts * 4);
        if (yscr) |old| {
            try d.sync(); // the async list may still read the old partial buffer
            d.g.free(old);
        }
        yscr = fresh;
        yscr_elts = elts;
    }
    return yscr.?;
}

/// One EXL3 linear from a named slot on the Dev: the fp16-output GEMV chain per
/// part (xform -> decode2_t1_h slice -> yscale_sum) into the caller's fp16 y at the
/// part's column base. rows <= 16; wider rows return false until the prompt dequant
/// path lands (Phase 2 wide, per the spec).
pub fn linearSlot(d: *dev.Dev, slot: *const weights.Exl3Slot, x: *anyopaque, y: *anyopaque, rows: usize, f32_out: bool) !bool {
    return slotInto(d, slot, x, y, rows, slot.nt, f32_out);
}

/// The slot chain with the caller's output row pitch (the fused GDN projection
/// writes into a gdn_pw-pitched buffer, not the slot's own nt width).
pub fn slotInto(d: *dev.Dev, slot: *const weights.Exl3Slot, x: *anyopaque, y: *anyopaque, rows: usize, pitch: usize, f32_out: bool) !bool {
    if (rows == 0 or d.exl3_kernels == null) return false;
    const kerns = d.exl3_kernels.?;
    var n0: usize = 0;
    for (slot.parts) |p| {
        const xt = p.xt orelse return error.Exl3NoPartStaging;
        const yf = p.yf orelse return error.Exl3NoPartStaging;
        const gx_xform: u32 = @intCast(p.k / 128);
        // The decode kernel consumes exactly one xform row (X[kt*16+row] spans [0,K))
        // and writes one YF row, so the chain is launched per row: xform and yscale
        // are row-parallel but decode is not. The wide (multi-row decode) kernel is
        // Phase 2's optimization; this loop is the correctness path for rows <= 16.
        var r_i: usize = 0;
        while (r_i < rows) : (r_i += 1) {
            const x_row: *anyopaque = @ptrFromInt(@intFromPtr(x) + r_i * p.k * 2);
            const one: i32 = 1;
            try d.launch(kerns.xform, .{ .x = gx_xform, .y = 1 }, .{ x_row, p.suh, xt, @as(i32, @intCast(p.k)), one });
            if (@import("sys").environment.read(bool, "XPU_SLOT_DUMP", false) catch false) {
                if (d.staging.len == 0) {
                    const cap: usize = 8 << 20;
                    d.staging = @as([*]u8, @ptrCast(try d.g.hostAlloc(cap)))[0..cap];
                }
                try d.sync();
                try d.copy(d.staging.ptr, xt, @min(d.staging.len, @as(usize, p.k) * 2));
                try d.sync();
                std.debug.print("SLOT xt0={x:0>16}\n", .{std.hash.XxHash64.hash(0, d.staging[0..@min(d.staging.len, @as(usize, p.k) * 2)])});
            }
            try d.launch(kerns.decode, .{ .x = @intCast(p.n / 16), .y = 1 }, .{ p.tr, xt, yf, @as(i32, @intCast(p.k)), @as(i32, @intCast(p.n)), one, @as(i32, p.halves), @as(i32, 1), @as(i32, @intCast(p.n)) });
            if (@import("sys").environment.read(bool, "XPU_SLOT_DUMP", false) catch false) {
                try d.sync();
                try d.copy(d.staging.ptr, yf, @min(d.staging.len, @as(usize, p.n) * 4));
                try d.sync();
                std.debug.print("SLOT yf0={x:0>16}\n", .{std.hash.XxHash64.hash(0, d.staging[0..@min(d.staging.len, @as(usize, p.n) * 4)])});
            }
            if (f32_out) {
                // The combine tail consumes f32 partials; write this part's columns
                // as floats at the caller's pitch.
                const yf32: *anyopaque = @ptrFromInt(@intFromPtr(y) + (r_i * pitch + n0) * 4);
                try d.launch(kerns.yscale_f32, .{ .x = @intCast(p.n / 128), .y = 1 }, .{ yf, yf32, p.svh, @as(i32, @intCast(p.n)), @as(i32, @intCast(pitch)), one });
            } else {
                const y_base: *anyopaque = @ptrFromInt(@intFromPtr(y) + (r_i * pitch + n0) * 2);
                try d.launch(kerns.yscale, .{ .x = @intCast(p.n / 128), .y = 1 }, .{ yf, y_base, p.svh, @as(i32, @intCast(p.n)), @as(i32, @intCast(pitch)), one, @as(i32, 1) });
            }
        }
        n0 += p.n;
    }
    return true;
}

/// Slot lookup by (k, n): the 35B shape gives every fused slot a unique geometry.
pub fn slotFor(d: *dev.Dev, k: usize, n: usize) ?*const weights.Exl3Slot {
    const slots = &(d.exl3.?);
    const pairs = [_]struct { opt: ?weights.Exl3Slot, idx: u8 }{
        .{ .opt = slots.proj, .idx = 0 },
        .{ .opt = slots.out, .idx = 1 },
        .{ .opt = slots.shared, .idx = 2 },
        .{ .opt = slots.router, .idx = 3 },
        .{ .opt = slots.head, .idx = 4 },
        .{ .opt = slots.attn_hc, .idx = 5 },
        .{ .opt = slots.mlp_hc, .idx = 6 },
    };
    for (pairs) |pr| {
        const s = pr.opt orelse continue;
        var kn: usize = 0;
        var kk: usize = 0;
        for (s.parts) |p| {
            kn += p.n;
            kk = p.k;
        }
        if (kk == k and kn == n) {
            // Return a stable pointer into the dev's slot table, not a copy.
            return switch (pr.idx) {
                0 => if (slots.proj != null) &slots.proj.? else unreachable,
                1 => if (slots.out != null) &slots.out.? else unreachable,
                2 => if (slots.shared != null) &slots.shared.? else unreachable,
                3 => if (slots.router != null) &slots.router.? else unreachable,
                4 => if (slots.head != null) &slots.head.? else unreachable,
                5 => if (slots.attn_hc != null) &slots.attn_hc.? else unreachable,
                6 => if (slots.mlp_hc != null) &slots.mlp_hc.? else unreachable,
                else => unreachable,
            };
        }
    }
    return null;
}

/// The ops-layer entry: resolve the slot by the projection's (k, n) and run it.
/// False means no exl3 slot covers this geometry (caller falls through to q4fast).
pub fn dispatchLinear(d: *dev.Dev, q: anytype, x: *anyopaque, y: *anyopaque, rows: usize, f32_out: bool) !bool {
    if (rows == 0 or d.exl3 == null) return false;
    const slot = slotFor(d, q.k, q.n) orelse return false;
    return linearSlot(d, slot, x, y, rows, f32_out);
}
