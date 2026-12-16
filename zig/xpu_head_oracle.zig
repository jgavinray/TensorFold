//! The head-projection A/B: run the EXL3 chain (xform -> decode2_t1_slice ->
//! yscale_sum) on device for one token against core.exl3_format.dequantize of the
//! same lm_head slice (128 vocab rows, k=2048, halves=12). Any constant-factor
//! error in the yscale exit or the weight form shows up here.
const std = @import("std");
const ze = @import("ze");
const core = @import("core");

const fixture_head = @embedFile("exl3_qwen4_head_slice");
const fixture_outproj = @embedFile("exl3_outproj_slice");
// argv[1] == "outproj" selects the out_proj slice config (k=2048, n=2048,
// halves=10): the rank-0 slice view the TP=2 out slot runs.
const fixture_bytes = if (@import("builtin").os.tag == .linux) blk: {
    break :blk fixture_head; // replaced at runtime by argv selection below
} else fixture_head;
var fixture_selected: []const u8 = fixture_head;

fn header(fbytes: []const u8) struct { halves: u16, k: usize, n: usize, tr_len: usize } {
    const halves: u16 = @intCast(std.mem.readInt(u32, fbytes[0..4], .little));
    const k = std.mem.readInt(u32, fbytes[4..8], .little);
    const n = std.mem.readInt(u32, fbytes[8..12], .little);
    const tr_len = std.mem.readInt(u32, fbytes[12..16], .little);
    return .{ .halves = halves, .k = k, .n = n, .tr_len = tr_len };
}

pub fn main(init: std.process.Init) !void {
    _ = init;
    const use_outproj = if (std.c.getenv("XPU_ORACLE_OUTPROJ")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
    if (use_outproj) fixture_selected = fixture_outproj;
    const fbytes = fixture_selected;
    const hdr = header(fbytes);
    const tr = fbytes[16 .. 16 + hdr.tr_len];
    const suh = fbytes[16 + hdr.tr_len ..][0 .. hdr.k * 2];
    const svh = fbytes[16 + hdr.tr_len + hdr.k * 2 ..][0 .. hdr.n * 2];
    std.debug.print("head slice: halves={d} K={d} N={d}\n", .{ hdr.halves, hdr.k, hdr.n });

    var arena_state = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const tr_u16 = try a.alloc(u16, tr.len / 2);
    @memcpy(std.mem.sliceAsBytes(tr_u16), tr);
    const suh_f16 = try a.alloc(f16, hdr.k);
    const svh_f16 = try a.alloc(f16, hdr.n);
    for (suh_f16, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u16, suh[i * 2 ..][0..2], .little));
    for (svh_f16, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u16, svh[i * 2 ..][0..2], .little));

    // Host reference: dequantize gives W [k][n] (the transposed weight); the chain
    // computes Y[n] = sum_k X[k] * W[k][n] with X = ones -> Y[n] == column sums.
    const want = try a.alloc(f64, hdr.k * hdr.n);
    const scratch = try a.alloc(f64, 2 * hdr.k * hdr.n);
    const w: core.exl3_format.Width = .{ .halves = hdr.halves };
    std.debug.print("deq: tr_u16.len={d} k/16={d} n/16={d} hdr.tr_len={d}\n", .{ tr_u16.len, hdr.k / 16, hdr.n / 16, hdr.tr_len });
    core.exl3_format.dequantize(w, .mul1, std.mem.bytesAsSlice(i16, std.mem.sliceAsBytes(tr_u16)), hdr.k / 16, hdr.n / 16, suh_f16, svh_f16, want, scratch);
    const col_sums = try a.alloc(f64, hdr.n);
    for (0..hdr.n) |col| {
        var s: f64 = 0;
        for (0..hdr.k) |row| s += want[row * hdr.n + col];
        col_sums[col] = s;
    }

    var gpu = try ze.Gpu.open(try @import("device_id").detectDeviceId());
    defer gpu.close();
    const module = try gpu.module(&@import("image").flashnext35_exl3);
    const xform = try gpu.kernel(module, "exl3_xform_h");
    const decode = try gpu.kernel(module, "exl3_decode2_t1_slice_h");
    const yscale = try gpu.kernel(module, "exl3_yscale_sum_h");
    for ([_]ze.H{ xform, decode, yscale }) |k| try ze.check(gpu.api.zeKernelSetGroupSize(k, 16, 1, 1));

    const x_host = try a.alloc(u8, hdr.k * 2);
    for (0..hdr.k) |i| std.mem.writeInt(u16, x_host[i * 2 ..][0..2], 0x3C00, .little); // fp16 1.0
    const yf_host = try a.alloc(u8, hdr.n * 4);
    const y_host = try a.alloc(u8, hdr.n * 2);

    const x_dev: *anyopaque = try gpu.deviceAlloc(x_host.len);
    const xt_dev: *anyopaque = try gpu.deviceAlloc(x_host.len);
    const tr_dev: *anyopaque = try gpu.deviceAlloc(tr.len);
    const suh_dev: *anyopaque = try gpu.deviceAlloc(suh.len);
    const svh_dev: *anyopaque = try gpu.deviceAlloc(svh.len);
    const yf_dev: *anyopaque = try gpu.deviceAlloc(yf_host.len);
    const y_dev: *anyopaque = try gpu.deviceAlloc(y_host.len);
    const staging: [*]u8 = @ptrCast(try gpu.hostAlloc(@max(y_host.len, hdr.n * 4)));
    const list = try gpu.immediate(0, 0);
    const api = gpu.api;

    try ze.check(api.zeCommandListAppendMemoryCopy(list, x_dev, x_host.ptr, x_host.len, null, 0, null));
    try ze.check(api.zeCommandListAppendMemoryCopy(list, tr_dev, tr.ptr, tr.len, null, 0, null));
    try ze.check(api.zeCommandListAppendMemoryCopy(list, suh_dev, suh.ptr, suh.len, null, 0, null));
    try ze.check(api.zeCommandListAppendMemoryCopy(list, svh_dev, svh.ptr, svh.len, null, 0, null));

    try gpu.arg(xform, 0, x_dev);
    try gpu.arg(xform, 1, suh_dev);
    try gpu.arg(xform, 2, xt_dev);
    try gpu.arg(xform, 3, @as(i32, @intCast(hdr.k)));
    try gpu.arg(xform, 4, @as(i32, 1));
    try ze.check(api.zeCommandListAppendLaunchKernel(list, xform, &.{ .x = @intCast(hdr.k / 128), .y = 1 }, null, 0, null));

    try gpu.arg(decode, 0, tr_dev);
    try gpu.arg(decode, 1, xt_dev);
    try gpu.arg(decode, 2, yf_dev);
    try gpu.arg(decode, 3, @as(i32, @intCast(hdr.k)));
    try gpu.arg(decode, 4, @as(i32, @intCast(hdr.n)));
    try gpu.arg(decode, 5, @as(i32, 1)); // T
    try gpu.arg(decode, 6, @as(i32, hdr.halves));
    try gpu.arg(decode, 7, @as(i32, 1)); // kslices
    try gpu.arg(decode, 8, @as(i32, @intCast(hdr.n))); // NT
    try ze.check(api.zeCommandListAppendLaunchKernel(list, decode, &.{ .x = @intCast(hdr.n / 16), .y = 1 }, null, 0, null));

    try gpu.arg(yscale, 0, yf_dev);
    try gpu.arg(yscale, 1, y_dev);
    try gpu.arg(yscale, 2, svh_dev);
    try gpu.arg(yscale, 3, @as(i32, @intCast(hdr.n)));
    try gpu.arg(yscale, 4, @as(i32, @intCast(hdr.n))); // NT
    try gpu.arg(yscale, 5, @as(i32, 1)); // M
    try gpu.arg(yscale, 6, @as(i32, 1)); // KS
    try ze.check(api.zeCommandListAppendLaunchKernel(list, yscale, &.{ .x = @intCast(hdr.n / 128), .y = 1 }, null, 0, null));

    try ze.check(api.zeCommandListAppendMemoryCopy(list, staging, y_dev, y_host.len, null, 0, null));
    try ze.check(api.zeCommandListHostSynchronize(list, std.math.maxInt(u64)));
    @memcpy(y_host, staging[0..y_host.len]);

    var worst: f64 = 0;
    var ratio_sum: f64 = 0;
    var off: usize = 0;
    for (0..hdr.n) |i| {
        const got: f64 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, y_host[i * 2 ..][0..2], .little))));
        const ref = col_sums[i];
        const rel = @abs(got - ref) / @max(1.0, @abs(ref));
        if (ref != 0) ratio_sum += got / ref;
        if (rel > 0.01) off += 1;
        worst = @max(worst, rel);
    }
    std.debug.print("head A/B: {d} columns, {d} off, worst rel {d:.6}, mean got/ref {d:.6}\n", .{ hdr.n, off, worst, ratio_sum / @as(f64, @floatFromInt(hdr.n)) });
    if (off > 0) return error.HeadOracleMismatch;
    // The engine's out slot uses the f32 yscale variant: run it on the SAME yf
    // and compare against the same column sums (the f32 output has no bf16
    // rounding, so the tolerance is tighter).
    const yscale_f32 = try gpu.kernel(module, "exl3_yscale_f32");
    try ze.check(gpu.api.zeKernelSetGroupSize(yscale_f32, 16, 1, 1));
    const yf32_host = try a.alloc(u8, hdr.n * 4);
    const yf32_dev: *anyopaque = try gpu.deviceAlloc(yf32_host.len);
    try gpu.arg(yscale_f32, 0, yf_dev);
    try gpu.arg(yscale_f32, 1, yf32_dev);
    try gpu.arg(yscale_f32, 2, svh_dev);
    try gpu.arg(yscale_f32, 3, @as(i32, @intCast(hdr.n)));
    try gpu.arg(yscale_f32, 4, @as(i32, @intCast(hdr.n))); // NT
    try gpu.arg(yscale_f32, 5, @as(i32, 1)); // M
    try ze.check(api.zeCommandListAppendLaunchKernel(list, yscale_f32, &.{ .x = @intCast(hdr.n / 128), .y = 1 }, null, 0, null));
    try ze.check(api.zeCommandListAppendMemoryCopy(list, staging, yf32_dev, yf32_host.len, null, 0, null));
    try ze.check(api.zeCommandListHostSynchronize(list, std.math.maxInt(u64)));
    @memcpy(yf32_host, staging[0..yf32_host.len]);
    var f32_off: usize = 0;
    var f32_worst: f64 = 0;
    for (0..hdr.n) |i| {
        const got: f64 = @floatCast(@as(f32, @bitCast(std.mem.readInt(u32, yf32_host[i * 4 ..][0..4], .little))));
        const ref = col_sums[i];
        const rel = @abs(got - ref) / @max(1.0, @abs(ref));
        if (ref != 0) {
            if (rel > 0.001) f32_off += 1;
            f32_worst = @max(f32_worst, rel);
        }
    }
    std.debug.print("f32 yscale A/B: {d} off, worst rel {d:.6}\n", .{ f32_off, f32_worst });
    if (f32_off > 0) return error.HeadOracleF32Mismatch;
    std.debug.print("PASS: the head chain matches the host dequantize reference\n", .{});
}
